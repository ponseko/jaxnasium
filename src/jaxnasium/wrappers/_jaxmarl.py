import warnings
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray

import jaxnasium as jym
from jaxnasium._environment import Observation, TEnvState, TimeStep
from jaxnasium._spaces import Box, MultiDiscrete, Space
from jaxnasium._types import AgentObservation

from ._util import gymnasium_to_jaxnasium_space
from ._wrappers import Wrapper


def _convert_jaxmarl_multidiscrete(space):
    # Somewhat confusingly, jaxmarl opts for `num_categories` instead of `nvec` for MultiDiscrete spaces.
    # Other then that, jaxmarl adheres to gymnasium spaces.
    space_class_name = space.__class__.__name__
    if space_class_name == "MultiDiscrete":
        return MultiDiscrete(nvec=space.num_categories, dtype=space.dtype)
    return space


class JaxMARLWrapper(Wrapper):
    """
    Wrapper for JaxMARL environments to transform them into the Jaxnasium environment interface.

    **Arguments:**

    - `_env`: JaxMARL environment.
    - `centralized_critic`: For CTDE: give every agent a `critic_observation` with the global
        `world_state` (SMAX), or, for environments without a `world state`, all agents' observations
        (flattened and concatenated).
    """

    _env: Any
    _multi_agent: bool = True
    centralized_critic: bool = False

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        obs, state = self._env.reset(key)
        obs = dict(obs)
        world_state = obs.pop("world_state", None)

        try:  # Some environments have an action mask
            action_masks = self._env.get_avail_actions(state)
            discrete = self._discrete_agents()
            obs = {
                k: AgentObservation(v, action_masks[k]) if k in discrete else v
                for k, v in obs.items()
            }
        except Exception:
            pass

        if self.centralized_critic:
            obs = self._add_critic_observation(obs, world_state)
        return obs, state

    def step(
        self, key: PRNGKeyArray, state: Any, action: float
    ) -> tuple[TimeStep, Any]:
        step_key, reset_key = jax.random.split(key)
        obs, state_step, reward, done, info = self._env.step(step_key, state, action)

        # No truncation in JaxMARL (?)
        orig_done = dict(done)
        done = dict(done)
        episode_done = done.pop("__all__")
        terminated = jax.tree.map(lambda d: jnp.logical_or(d, episode_done), done)
        reward = {k: v for k, v in reward.items() if k != "__all__"}
        truncated = jax.tree.map(lambda x: jnp.full_like(x, False), done)
        info = {**info, "JAXMARL_ORIG_DONE": orig_done}

        obs = dict(obs)
        world_state = obs.pop("world_state", None)

        try:  # Some environments have an action mask
            action_masks = self._env.get_avail_actions(state_step)
            discrete = self._discrete_agents()
            obs = {
                k: AgentObservation(v, action_masks[k]) if k in discrete else v
                for k, v in obs.items()
            }
        except Exception:
            pass

        if self.centralized_critic:
            obs = self._add_critic_observation(obs, world_state)

        timestep_step = TimeStep(
            observation=obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        timestep, state = self.auto_reset(reset_key, timestep_step, state_step)
        return timestep, state

    @property
    def observation_space(self) -> dict[str, Space]:
        # Extract the observation space for each agent and return it as a dictionary
        agents = self._env.agents
        # Ensure that the space properties are not tracers:
        with jax.ensure_compile_time_eval():
            try:
                obs_spaces = {a: self._env.observation_space(a) for a in agents}
            except TypeError:
                # space does not accept an agent argument
                # in those cases, JaxMARL uses the same space for all agents
                obs_space = self._env.observation_space()
                obs_spaces = {a: obs_space for a in agents}

        # Only MultiDiscrete is special, rest is gymnasium spaces.
        obs_spaces = jax.tree.map(_convert_jaxmarl_multidiscrete, obs_spaces)
        obs_spaces = gymnasium_to_jaxnasium_space(obs_spaces)

        # infer and adjust obs from the env.reset as some declared spaces
        # do not align with the actual step returned values
        obs, state = jax.eval_shape(self._env.reset, jax.random.PRNGKey(0))
        obs = {k: v for k, v in obs.items() if k != "world_state"}

        def _returned_shape(space, o):
            if isinstance(space, Box) and space.shape != o.shape:
                return Box(-jnp.inf, jnp.inf, o.shape, space.dtype)
            return space

        obs_spaces = jax.tree.map(_returned_shape, obs_spaces, obs)

        try:  # Mirror the action masks that `reset` and `step` add to the observations
            masks = jax.eval_shape(self._env.get_avail_actions, state)
        except Exception:  # no action mask
            return self._add_critic_space(obs_spaces)  # type: ignore[reportGeneralTypeIssues]
        discrete = self._discrete_agents()
        obs_spaces = {
            a: AgentObservation(space, Box(0, 1, masks[a].shape, masks[a].dtype))
            if a in discrete
            else space
            for a, space in obs_spaces.items()  # type: ignore[reportAttributeAccessIssue]
        }
        return self._add_critic_space(obs_spaces)

    def _add_critic_observation(self, obs: dict, world_state: Any) -> dict:
        """
        If `world_state` exists, add this to each agents critic observation.
        Else, add each agents observation (flattened and concatenated) as the critic observation of the others.

        Every agent's `AgentObservation` gets `world_state` as its critic observation; without one,
        all agents' observations, flattened and concatenated."""
        obs = {
            agent: o if isinstance(o, AgentObservation) else AgentObservation(o)
            for agent, o in obs.items()
        }
        if world_state is None:
            warnings.warn(
                "centralized_critic: this environment has no world state; the critic observes all "
                "agents' observations (flattened and concatenated) instead."
            )
            world_state = jym.tree.ravel([o.observation for o in obs.values()])
        return {
            agent: o.replace(critic_observation=world_state) for agent, o in obs.items()
        }

    def _add_critic_space(self, obs_spaces: dict) -> dict:
        """Mirror the critic observations that `reset` and `step` add."""
        if not self.centralized_critic:
            return obs_spaces
        obs, _ = jax.eval_shape(self.reset, jax.random.PRNGKey(0))
        critic = next(iter(obs.values())).critic_observation
        critic_space = Box(-jnp.inf, jnp.inf, critic.shape, critic.dtype)
        return self._add_critic_observation(obs_spaces, critic_space)

    def _discrete_agents(self) -> set:
        """The agents with (multi-)discrete actions. Only these should get masks"""
        return {
            a
            for a, s in self.action_space.items()
            if hasattr(s, "n") or hasattr(s, "nvec")
        }

    @property
    def action_space(self) -> dict[str, Space]:
        # Extract the action space for each agent and return it as a dictionary
        agents = self._env.agents
        with jax.ensure_compile_time_eval():
            try:
                spaces = {a: self._env.action_space(a) for a in agents}
            except TypeError:
                # space does not accept an agent argument
                # in those cases, JaxMARL uses the same space for all agents
                action_space = self._env.action_space()
                spaces = {a: action_space for a in agents}

        # Only MultiDiscrete is special, rest is gymnasium spaces.
        spaces = jax.tree.map(_convert_jaxmarl_multidiscrete, spaces)

        return gymnasium_to_jaxnasium_space(spaces)  # type: ignore[reportGeneralTypeIssues]
