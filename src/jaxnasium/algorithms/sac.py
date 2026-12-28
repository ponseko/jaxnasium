from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import InitVar
from functools import partial
from typing import Any

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

import jaxnasium as jym
from jaxnasium import Environment
from jaxnasium.algorithms import Random, RLAgent, RLAlgorithm
from jaxnasium.algorithms.core import (
    Normalizer,
    QValue,
    TanhNormalHead,
    Transition,
    TransitionBuffer,
    default_action_head,
)

from .agent_networks import ActorNetwork, QValueNetwork

logger = logging.getLogger(__name__)

# Tanh-squashed Gaussian for SAC.
_SAC_ACTION_HEAD = eqx.Partial(default_action_head, continuous=TanhNormalHead)


def _as_categorical(action_dist) -> distrax.Categorical | None:
    """The `Categorical` inside a (possibly `Independent`) distribution, or None."""
    while isinstance(action_dist, distrax.Independent):
        action_dist = action_dist.distribution
    return action_dist if isinstance(action_dist, distrax.Categorical) else None


class SAC(RLAlgorithm["SACAgent"]):
    """Soft Actor-Critic (SAC) algorithm implementation.

    This implementation uses soft target updates, a replay buffer, and a target entropy scale with optional annealing.
    """

    learning_rate_actor_start: float = 3e-3  # also for Alpha
    learning_rate_actor_end: float | None = eqx.field(static=True, default=None)
    learning_rate_critics_start: float = 3e-4
    learning_rate_critics_end: float | None = eqx.field(static=True, default=None)

    target_entropy: float | None = eqx.field(static=True, default=None)
    """ Total target entropy override; by default derived per action component. """
    target_entropy_scale_start: float = 1.0
    target_entropy_scale_end: float | None = eqx.field(static=True, default=0.1)
    init_alpha: float = 0.2
    learn_alpha: bool = eqx.field(static=True, default=True)

    gamma: float = 0.99
    max_grad_norm: float = 10.0
    optimizer_fn: Callable[..., optax.GradientTransformation] = eqx.field(
        static=True, default=partial(optax.adam, eps=1e-5)
    )  # Optax optimizer, called as `optimizer_fn(learning_rate=schedule)` after gradient clipping
    rollout_length: int = eqx.field(static=True, default=16)
    utd_ratio: float = eqx.field(static=True, default=1 / 8)  # updates per env step
    policy_delay: int = eqx.field(static=True, default=16)
    """ Critic updates per actor (and alpha) update. """
    replay_buffer_size: int = eqx.field(static=True, default=50_000)
    warmup_steps: int = eqx.field(static=True, default=10_000)  # normalizer & buffer
    tau: float = 0.005
    total_timesteps: int = eqx.field(static=True, default=int(5e5))
    num_envs: int = eqx.field(static=True, default=8)
    batch_size: int = eqx.field(static=True, default=512)

    normalize_observations: bool = eqx.field(static=True, default=True)
    normalize_rewards: bool = eqx.field(static=True, default=False)
    actor_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    critic_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    agent_type: type[SACAgent] | PyTree[type[SACAgent]] = eqx.field(
        static=True, kw_only=True, default_factory=lambda: SACAgent
    )

    # Deprecated
    update_every: InitVar[int | None] = None
    critics_num_updates: InitVar[int | None] = None
    actor_num_updates: InitVar[int | None] = None

    @property
    def target_entropy_scale_schedule(self):
        start, end = self.target_entropy_scale_start, self.target_entropy_scale_end
        end = start if end is None else end
        steps = self.num_iterations * self.num_actor_updates
        return optax.linear_schedule(start, end, steps)

    @property
    def actor_optimizer(self):  # also for alpha
        start, end = self.learning_rate_actor_start, self.learning_rate_actor_end
        end = start if end is None else end
        steps = self.num_iterations * self.num_actor_updates
        learning_rate = optax.linear_schedule(start, end, steps)
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            self.optimizer_fn(learning_rate=learning_rate),
        )

    @property
    def critics_optimizer(self):
        start, end = self.learning_rate_critics_start, self.learning_rate_critics_end
        end = start if end is None else end
        steps = self.num_iterations * self.num_critic_updates
        learning_rate = optax.linear_schedule(start, end, steps)
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            self.optimizer_fn(learning_rate=learning_rate),
        )

    @property
    def num_iterations(self):
        return int(self.total_timesteps // self.rollout_length // self.num_envs)

    @property
    def num_critic_updates(self):
        """Critic updates per training iteration."""
        return max(1, round(self.utd_ratio * self.rollout_length * self.num_envs))

    @property
    def num_actor_updates(self):
        """Actor (and alpha) updates per training iteration."""
        return max(1, self.num_critic_updates // self.policy_delay)

    @eqx.filter_jit
    def train(
        self, key: PRNGKeyArray, env: Environment, agent: SACAgent | None = None
    ) -> tuple[SACAgent, PyTree[Float[Array, " num_iterations"]]]:
        env = self.__check_env__(env, vectorized=True)
        init_key, rollout_key = jax.random.split(key)

        if agent is None:
            agent = self.init_agent(init_key, env)

        warmup_length = max(2, max(self.warmup_steps, self.batch_size) // self.num_envs)
        warmup = Random(num_envs=self.num_envs, num_steps=warmup_length)
        warmup_state, dummy_trajectory = warmup.collect_rollout(env, rollout_key)
        dummy_trajectory = dummy_trajectory.without_log_info()
        buffer = TransitionBuffer(
            max_size=self.replay_buffer_size,
            sample_batch_size=self.batch_size,
            data_sample=dummy_trajectory,
        )
        buffer = buffer.insert(dummy_trajectory)  # Add minimum data to the buffer

        # Update the normalizer with the warmup data.
        agent = agent.replace(normalizer=agent.normalizer.update(dummy_trajectory))

        def train_step(runner_state, iter):
            runner_state, metrics = self.train_iteration(runner_state, iter, env=env)
            self.run_callbacks(key, runner_state, metrics, iter)
            return runner_state, self.reduce_metrics_fn(metrics)

        runner_state = (agent, buffer, *warmup_state)
        runner_state, metrics = jym.filter_scan(
            train_step, runner_state, jnp.arange(self.num_iterations)
        )
        updated_agent = runner_state[0]
        return updated_agent, metrics

    def train_iteration(self, runner_state, train_iter, *, env: Environment):
        """
        Performs a single training iteration (A single `Collect data + Update` run).

        Typically, the method is wrapped in a partial `train_fn = partial(train_iteration, env=env)`,
        and scanned over until the total number of timesteps is reached.
        """
        agent: SACAgent = runner_state[0]
        buffer: TransitionBuffer = runner_state[1]
        rollout_state = runner_state[2:]

        # Do rollout of single trajactory
        (env_state, last_obs, rng), trajectory_batch = self.collect_rollout(
            agent, env, rollout_state
        )
        metric = trajectory_batch.info or {}
        trajectory_batch = trajectory_batch.without_log_info()

        buffer = buffer.insert(trajectory_batch)
        agent = agent.replace(normalizer=agent.normalizer.update(trajectory_batch))

        # Update
        key, rng = jax.random.split(rng)
        agent = self._update_agent(key, agent, buffer)
        runner_state = (agent, buffer, env_state, last_obs, rng)
        return runner_state, metric

    def collect_rollout(self, agent: SACAgent, env: Environment, rollout_state):
        def env_step(rollout_state, _):
            env_state, last_obs, rng = rollout_state
            rng, sample_key, step_key = jax.random.split(rng, 3)

            # select an action
            sample_key = jax.random.split(sample_key, self.num_envs)
            action = jax.vmap(agent.get_action)(sample_key, last_obs)

            # take a step in the environment
            step_key = jax.random.split(step_key, self.num_envs)
            (obsv, reward, terminated, truncated, info), env_state = env.step(
                step_key, env_state, action
            )

            # Build a single transition. Jax.lax.scan will build the batch returning rollout_length transitions.
            transition = Transition(
                observation=last_obs,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
            )

            rollout_state = (env_state, obsv, rng)
            return rollout_state, transition

        return jax.lax.scan(env_step, rollout_state, None, self.rollout_length)

    def _update_agent(self, key, agent: SACAgent, buffer: TransitionBuffer) -> SACAgent:
        def sample_batch(key):
            return buffer.sample(key, with_next_obs=True).normalize(agent.normalizer)

        def critics_step(agent, key):
            s_key, u_key = jax.random.split(key)
            return agent.update_critics_params(u_key, sample_batch(s_key)), None

        def actor_alpha_step(agent, key):
            s_key, u_key = jax.random.split(key)
            return agent.update_actor_and_alpha(u_key, sample_batch(s_key)), None

        def update_step(agent, key):  # policy_delay critic updates + one actor update
            num_critic_steps = self.num_critic_updates // self.num_actor_updates
            keys = jax.random.split(key, num_critic_steps + 1)
            agent, _ = jym.filter_scan(critics_step, agent, keys[:num_critic_steps])
            agent, _ = actor_alpha_step(agent, keys[-1])
            return agent, None

        update_keys = jax.random.split(key, self.num_actor_updates)
        agent, _ = jym.filter_scan(update_step, agent, update_keys)
        return agent


class SACAgent(RLAgent):
    trainer: SAC

    actor: ActorNetwork
    critics: QValueNetwork
    critics_target: QValueNetwork
    log_alpha: Array
    actor_optimizer_state: optax.OptState  # also for alpha
    critics_optimizer_state: optax.OptState
    normalizer: Normalizer

    def __init__(self, key, env: Environment, trainer: SAC):
        self.trainer = trainer
        actor_key, critics_key = jax.random.split(key, 2)

        actor_kwargs = {"output_network_spec": _SAC_ACTION_HEAD, **trainer.actor_kwargs}
        self.actor = ActorNetwork(
            env.observation_space,
            env.action_space,
            key=actor_key,
            **actor_kwargs,
        )
        ensamble_critics_keys = jax.random.split(critics_key, 2)  # 2 critics
        self.critics = eqx.filter_vmap(
            lambda key: QValueNetwork(
                env.observation_space,
                env.action_space,
                key=key,
                **trainer.critic_kwargs,
            )
        )(ensamble_critics_keys)

        self.critics_target = self.critics
        self.log_alpha = jnp.log(trainer.init_alpha)

        self.actor_optimizer_state = trainer.actor_optimizer.init(
            eqx.filter((self.actor, self.log_alpha), eqx.is_inexact_array)
        )
        self.critics_optimizer_state = trainer.critics_optimizer.init(
            eqx.filter(self.critics, eqx.is_inexact_array)
        )

        self.normalizer = Normalizer(
            obs_space=env.observation_space,
            normalize_obs=trainer.normalize_observations,
            normalize_rew=trainer.normalize_rewards,
            gamma=trainer.gamma,
            rew_shape=(trainer.num_envs,),
        )

    def get_action(
        self, key: PRNGKeyArray, observation, deterministic: bool = False
    ) -> Array:
        observation = self.normalizer.normalize_obs(observation)
        action_dist = self.actor(observation)
        if deterministic:
            return action_dist.mode()
        return action_dist.sample(seed=key)

    def _ensemble_q(self, critics: QValueNetwork, obs, action) -> PyTree[Array]:
        """Q-values of every critic in the ensemble (axis 0), for a single sample."""
        return eqx.filter_vmap(lambda critic: critic(obs, action))(critics)

    def _soft_value(
        self, actor: ActorNetwork, critics: QValueNetwork, obs, key: PRNGKeyArray
    ) -> tuple[Array, Array]:
        """`V(s) = E_a~π[Q(s, a) - α log π(a|s)]` for a single sample."""
        action_dist = actor(obs)
        action, log_prob = jym.tree.map_distribution(
            lambda d, k: d.sample_and_log_prob(seed=k), action_dist, key=key
        )
        _q = self._ensemble_q(critics, obs, action)
        # min-trick (clipped double-Q) for continuous actions, but regular ensamble mean for discrete:
        q = jax.tree.map(lambda q: q.min(axis=0) if q.ndim == 1 else q.mean(axis=0), _q)
        expected_q = QValue(q).expect(action_dist)

        def _expected_log_prob(action_dist, log_prob):
            if (dist := _as_categorical(action_dist)) is not None:
                return (dist.probs * jax.nn.log_softmax(dist.logits)).sum()
            return log_prob  # continuous

        log_prob = jym.tree.map_distribution(_expected_log_prob, action_dist, log_prob)
        log_prob = jym.tree.sum(log_prob)
        return expected_q - jnp.exp(self.log_alpha) * log_prob, log_prob

    def update_actor_and_alpha(self, key, batch: Transition):
        trainer = self.trainer
        keys = jax.random.split(key, batch.reward.shape[0])
        target_entropy = self._target_entropy(batch[0].observation)

        @eqx.filter_grad
        def __sac_actor_and_alpha_loss(params: tuple[ActorNetwork, Array]):
            actor, log_alpha = params
            _soft_value = eqx.Partial(self._soft_value, actor, self.critics)
            value, log_prob = jax.vmap(_soft_value)(batch.observation, keys)
            actor_loss = -jnp.mean(value)
            if not trainer.learn_alpha:
                return actor_loss
            entropy_gap = jax.lax.stop_gradient(log_prob + target_entropy)
            return actor_loss - jnp.mean(jnp.exp(log_alpha) * entropy_gap)

        params = (self.actor, self.log_alpha)
        grads = __sac_actor_and_alpha_loss(params)
        updates, optimizer_state = trainer.actor_optimizer.update(
            grads, self.actor_optimizer_state, eqx.filter(params, eqx.is_inexact_array)
        )
        actor, log_alpha = eqx.apply_updates(params, updates)
        return self.replace(
            actor=actor, log_alpha=log_alpha, actor_optimizer_state=optimizer_state
        )

    def update_critics_params(self, key, batch: Transition):
        @eqx.filter_grad
        def __sac_qnet_loss(critic: QValueNetwork):
            q = QValue(jax.vmap(critic)(batch.observation, batch.action))
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, batch.action)
            return jnp.mean(optax.losses.squared_error(q_taken, q_target))

        trainer = self.trainer

        keys = jax.random.split(key, batch.reward.shape[0])
        soft_value = eqx.Partial(self._soft_value, self.actor, self.critics_target)
        next_value, _ = jax.vmap(soft_value)(batch.next_observation, keys)
        q_target = batch.reward + (1.0 - batch.terminated) * trainer.gamma * next_value
        grads = eqx.filter_vmap(__sac_qnet_loss)(self.critics)
        updates, optimizer_state = trainer.critics_optimizer.update(
            grads,
            self.critics_optimizer_state,
            eqx.filter(self.critics, eqx.is_inexact_array),
        )
        new_critics = eqx.apply_updates(self.critics, updates)

        # update target
        new_critics_target = jym.filter_polyak_update(
            new_critics, self.critics_target, trainer.tau
        )
        return self.replace(
            critics=new_critics,
            critics_target=new_critics_target,
            critics_optimizer_state=optimizer_state,
        )

    def _target_entropy(self, obs) -> Array:
        """Total (annealed) target entropy. trainer.target_entropy is an override,
        else we use a default here"""

        def default(action_dist) -> float:
            if (cat := _as_categorical(action_dist)) is not None:
                n = cat.logits.shape[-1]  # type: ignore
                return float(0.89 * np.log(n) * np.prod(cat.batch_shape))
            # else continuous
            return -float(max(1, np.prod(action_dist.event_shape)))

        targets = self.trainer.target_entropy
        if targets is None:  # from shapes only (no forward pass)
            targets = eqx.filter_eval_shape(
                lambda obs: jym.tree.map_distribution(default, self.actor(obs)), obs
            )
        # Anneal the target entropy down, per component:
        # `(1 - scale)`
        # (positive for discrete, negative for continuous).
        count = jym.tree.get_first(self.actor_optimizer_state, "count")
        scale = self.trainer.target_entropy_scale_schedule(count)
        return jym.tree.sum(jax.tree.map(lambda t: t - (1 - scale) * abs(t), targets))
