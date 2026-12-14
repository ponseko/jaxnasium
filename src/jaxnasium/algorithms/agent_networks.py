import logging
from collections.abc import Callable

import equinox as eqx
import jax
from jaxtyping import Array, PRNGKeyArray, PyTree

import jaxnasium as jym
from jaxnasium.algorithms.architectures import SimBa
from jaxnasium.algorithms.core import (
    POLICY_HEAD_WEIGHT_INIT,
    VALUE_HEAD_WEIGHT_INIT,
    PyTreeObsSpaceNetwork,
    PyTreeOutputNetwork,
    QHead,
    default_action_head,
    default_obs_encoder,
    set_weight_bias,
)
from jaxnasium.algorithms.types import Network, OutSizedNetwork

logger = logging.getLogger(__name__)


"""
The base Reinforcement Learning Network classes (actor, V-network, Q-network).
Each of these consist of three components:
    - An observation processor (PyTreeObsSpaceNetwork)
        This accepts a PyTree of observation spaces and builds a network per observation space
        from `obs_network_spec` (default: `default_obs_encoder`).
        The output of each observation processor is concatenated into a single 1d vector.
    - A body (default SimBa) = A shared body network that takes the output of the observation processor and processes it jointly.
    - An output processor (PyTreeOutputNetwork)
        This accepts a PyTree of output spaces and builds a head per output space
        from `output_network_spec` (default: `default_action_head` for actors, `QHead` for Q-networks).
        Returns the output of each head in the same PyTree structure as the action space.
"""


class ActorNetwork(eqx.Module):
    obs_processor: PyTreeObsSpaceNetwork
    body: OutSizedNetwork
    output_layers: PyTreeOutputNetwork

    def __init__(
        self,
        obs_space: PyTree[jym.Space],
        output_space: PyTree[jym.Space],
        *,
        key: PRNGKeyArray,
        body: Callable[..., OutSizedNetwork] = SimBa,
        obs_network_spec: PyTree[Callable[..., Network]] = default_obs_encoder,
        output_network_spec: PyTree[Callable[..., Network]] = default_action_head,
    ):
        obs_key, body_key, output_key, wb_key = jax.random.split(key, 4)

        if isinstance(obs_space, jym.AgentObservation):
            obs_space = obs_space.observation

        self.obs_processor = PyTreeObsSpaceNetwork(
            obs_space, key=obs_key, network_spec=obs_network_spec
        )

        self.body = body(self.obs_processor.out_features, key=body_key)

        self.output_layers = PyTreeOutputNetwork(
            self.body.out_features,
            output_space,
            key=output_key,
            network_spec=output_network_spec,
        )

        body_key, head_key = jax.random.split(wb_key)
        self.obs_processor, self.body, self.output_layers = set_weight_bias(
            body_key, (self.obs_processor, self.body, self.output_layers)
        )
        self.output_layers = set_weight_bias(
            head_key, self.output_layers, weight_init=POLICY_HEAD_WEIGHT_INIT
        )

    def __call__(self, x, *, key: PRNGKeyArray | None = None):
        action_mask = None
        if isinstance(x, jym.AgentObservation):
            action_mask = x.action_mask
            x = x.observation

        keys = (None,) * 3 if key is None else jax.random.split(key, 3)
        x = self.obs_processor(x, key=keys[0])
        x = self.body(x, key=keys[1])
        return self.output_layers(x, action_mask=action_mask, key=keys[2])


class ValueNetwork(eqx.Module):
    obs_processor: PyTreeObsSpaceNetwork
    body: OutSizedNetwork
    output_layers: Network

    def __init__(
        self,
        obs_space: PyTree[jym.Space],
        *,
        key: PRNGKeyArray,
        body: Callable[..., OutSizedNetwork] = SimBa,
        obs_network_spec: PyTree[Callable[..., Network]] = default_obs_encoder,
        output_layer_type: Callable[..., Network] = eqx.Partial(
            eqx.nn.Linear, out_features="scalar"
        ),
    ):
        obs_key, body_key, output_key, wb_key = jax.random.split(key, 4)

        if isinstance(obs_space, jym.AgentObservation):
            obs_space = obs_space.critic_input

        self.obs_processor = PyTreeObsSpaceNetwork(
            obs_space, key=obs_key, network_spec=obs_network_spec
        )

        self.body = body(self.obs_processor.out_features, key=body_key)

        self.output_layers = output_layer_type(
            in_features=self.body.out_features, key=output_key
        )

        body_key, head_key = jax.random.split(wb_key)
        (self.obs_processor, self.body, self.output_layers) = set_weight_bias(
            key=body_key, network=(self.obs_processor, self.body, self.output_layers)
        )
        self.output_layers = set_weight_bias(
            key=head_key, network=self.output_layers, weight_init=VALUE_HEAD_WEIGHT_INIT
        )

    def __call__(self, x, *, key: PRNGKeyArray | None = None):
        if isinstance(x, jym.AgentObservation):
            x = x.critic_input

        keys = (None,) * 3 if key is None else jax.random.split(key, 3)
        x = self.obs_processor(x, key=keys[0])
        x = self.body(x, key=keys[1])
        return self.output_layers(x, key=keys[2])


class QValueNetwork(eqx.Module):
    obs_processor: PyTreeObsSpaceNetwork
    body: OutSizedNetwork
    output_layers: PyTreeOutputNetwork

    include_action_in_input: bool = eqx.field(static=True)

    def __init__(
        self,
        obs_space: PyTree[jym.Space],
        output_space: PyTree[jym.Space],
        *,
        key: PRNGKeyArray,
        body: Callable[..., OutSizedNetwork] = SimBa,
        obs_network_spec: PyTree[Callable[..., Network]] = default_obs_encoder,
        output_network_spec: PyTree[Callable[..., Network]] = QHead,
    ):
        if isinstance(obs_space, jym.AgentObservation):
            obs_space = obs_space.critic_input

        is_continuous = [isinstance(s, jym.Box) for s in jax.tree.leaves(output_space)]
        if any(is_continuous):
            self.include_action_in_input = True
            obs_space = {"_OBSERVATION": obs_space, "_ACTION": output_space}
            obs_network_spec = {
                "_OBSERVATION": obs_network_spec,
                "_ACTION": eqx.nn.Identity,  # no encoder for the action
            }
        else:
            self.include_action_in_input = False

        obs_key, body_key, output_key, wb_key = jax.random.split(key, 4)

        self.obs_processor = PyTreeObsSpaceNetwork(
            obs_space, key=obs_key, network_spec=obs_network_spec
        )

        self.body = body(self.obs_processor.out_features, key=body_key)

        self.output_layers = PyTreeOutputNetwork(
            self.body.out_features,
            output_space,
            key=output_key,
            network_spec=output_network_spec,
        )

        body_key, head_key = jax.random.split(wb_key)
        (self.obs_processor, self.body, self.output_layers) = set_weight_bias(
            key=body_key, network=(self.obs_processor, self.body, self.output_layers)
        )
        self.output_layers = set_weight_bias(
            key=head_key, network=self.output_layers, weight_init=VALUE_HEAD_WEIGHT_INIT
        )

    def __call__(
        self, x, action=None, *, key: PRNGKeyArray | None = None
    ) -> Array | PyTree[Array]:
        action_mask = None
        if isinstance(x, jym.AgentObservation):
            action_mask = x.action_mask
            x = x.critic_input

        if self.include_action_in_input:
            assert action is not None, "Action not provided in continuous Q network."
            x = {"_OBSERVATION": x, "_ACTION": action}

        keys = (None,) * 3 if key is None else jax.random.split(key, 3)
        x = self.obs_processor(x, key=keys[0])
        x = self.body(x, key=keys[1])
        return self.output_layers(x, action_mask=action_mask, key=keys[2])


AdvantageNetwork = QValueNetwork
