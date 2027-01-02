from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

import jaxnasium as jym
from jaxnasium import Environment
from jaxnasium.algorithms import Random, RLAgent, RLAlgorithm
from jaxnasium.algorithms.core import (
    Normalizer,
    QValue,
    TanhDeterministicHead,
    Transition,
    TransitionBuffer,
    default_action_head,
)

from .agent_networks import ActorNetwork, QValueNetwork

logger = logging.getLogger(__name__)

_TD3_ACTION_HEAD = eqx.Partial(default_action_head, continuous=TanhDeterministicHead)


def _add_noise(key, action, action_space, noise, noise_clip=jnp.inf):
    """Gaussian noise, clipped"""

    def add_noise(a, space: jym.Box, k):
        low, high = jnp.asarray(space.low), jnp.asarray(space.high)
        eps = jnp.clip(noise * jax.random.normal(k, a.shape), -noise_clip, noise_clip)
        return jnp.clip(a + eps * (high - low) / 2.0, low, high)

    keys = jym.tree.split_key_like(key, action)
    return jax.tree.map(add_noise, action, action_space, keys)


def _first_critic(critics):
    """Q1 of the critic ensemble (stacked along axis 0)."""
    return jax.tree.map(lambda x: x[0] if eqx.is_array(x) else x, critics)


class TD3(RLAlgorithm["TD3Agent"]):
    """Twin Delayed DDPG (TD3) algorithm implementation."""

    learning_rate_actor_start: float = 3e-4
    learning_rate_actor_end: float | None = eqx.field(static=True, default=None)
    learning_rate_critics_start: float = 3e-4
    learning_rate_critics_end: float | None = eqx.field(static=True, default=None)
    target_noise: float = 0.2  # target policy smoothing, DDPG has 0.0
    target_noise_clip: float = 0.5
    exploration_noise_start: float = 0.1
    exploration_noise_end: float | None = eqx.field(static=True, default=None)
    exploration_fraction: float = eqx.field(static=True, default=0.1)
    """ Fraction of `total_timesteps` over which the noise anneals from start to end. """
    gamma: float = 0.99
    max_grad_norm: float = 10.0
    optimizer_fn: Callable[..., optax.GradientTransformation] = eqx.field(
        static=True, default=partial(optax.adam, eps=1e-5)
    )  # Optax optimizer, called as `optimizer_fn(learning_rate=schedule)` after gradient clipping
    rollout_length: int = eqx.field(static=True, default=16)
    utd_ratio: float = eqx.field(static=True, default=1 / 8)  # updates per env step
    policy_delay: int = eqx.field(static=True, default=2)  # critic upd per actor upd
    replay_buffer_size: int = eqx.field(static=True, default=50_000)
    batch_size: int = eqx.field(static=True, default=256)
    warmup_steps: int = eqx.field(static=True, default=10_000)  # normalizer & buffer
    tau: float = 0.005

    total_timesteps: int = eqx.field(static=True, default=int(1e6))
    num_envs: int = eqx.field(static=True, default=8)

    normalize_observations: bool = eqx.field(static=True, default=True)
    normalize_rewards: bool = eqx.field(static=True, default=False)

    actor_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    critic_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    agent_type: type[TD3Agent] | PyTree[type[TD3Agent]] = eqx.field(
        static=True, kw_only=True, default_factory=lambda: TD3Agent
    )

    @property
    def exploration_noise_schedule(self):
        """Annealed over `exploration_fraction` of the gradient-step budget."""
        start, end = self.exploration_noise_start, self.exploration_noise_end
        end = start if end is None else end
        total_training_updates = self.num_iterations * self.num_critic_updates
        steps = max(1, int(self.exploration_fraction * total_training_updates))
        return optax.linear_schedule(start, end, steps)

    @property
    def actor_optimizer(self):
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
        """Actor updates per training iteration."""
        return max(1, self.num_critic_updates // self.policy_delay)

    @eqx.filter_jit
    def train(
        self, key: PRNGKeyArray, env: Environment, agent: TD3Agent | None = None
    ) -> tuple[TD3Agent, PyTree[Float[Array, " num_iterations"]]]:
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
        agent: TD3Agent = runner_state[0]
        buffer: TransitionBuffer = runner_state[1]
        rollout_state = runner_state[2:]

        # Do rollout of single trajactory
        (env_state, last_obs, rng), trajectory_batch = self.collect_rollout(
            agent, env, rollout_state
        )
        metric = trajectory_batch.info or {}
        trajectory_batch = trajectory_batch.without_log_info()

        # Add new data to buffer & Sample update batch from the buffer
        buffer = buffer.insert(trajectory_batch)
        agent = agent.replace(normalizer=agent.normalizer.update(trajectory_batch))

        rng, update_key = jax.random.split(rng)
        agent = self._update_agent(update_key, agent, buffer)

        runner_state = (agent, buffer, env_state, last_obs, rng)
        return runner_state, metric

    def collect_rollout(self, agent: TD3Agent, env: Environment, rollout_state):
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

            # Build a single transition. jax.lax.scan builds a batch of transitions.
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

    def _update_agent(self, key, agent: TD3Agent, buffer: TransitionBuffer) -> TD3Agent:
        def sample_batch(key):
            return buffer.sample(key, with_next_obs=True).normalize(agent.normalizer)

        def critics_step(agent, key):
            s_key, u_key = jax.random.split(key)
            return agent.update_critics_params(u_key, sample_batch(s_key)), None

        def update_step(agent, key):  # policy_delay critic updates + one actor update
            num_critic_steps = self.num_critic_updates // self.num_actor_updates
            keys = jax.random.split(key, num_critic_steps + 1)
            agent, _ = jym.filter_scan(critics_step, agent, keys[:num_critic_steps])
            agent, _ = agent.update_actor_params(sample_batch(keys[-1])), None
            return agent, None

        update_keys = jax.random.split(key, self.num_actor_updates)
        agent, _ = jym.filter_scan(update_step, agent, update_keys)
        return agent


class TD3Agent(RLAgent):
    trainer: TD3

    actor: ActorNetwork
    actor_target: ActorNetwork
    critics: QValueNetwork
    critics_target: QValueNetwork
    actor_optimizer_state: optax.OptState
    critics_optimizer_state: optax.OptState
    normalizer: Normalizer
    action_space: PyTree[jym.Box] = eqx.field(static=True)

    def __init__(self, key, env: Environment, trainer: TD3):
        self.trainer = trainer
        self.action_space = env.action_space
        actor_key, critic_key = jax.random.split(key)

        actor_kwargs = {
            "output_network_spec": _TD3_ACTION_HEAD,
            **trainer.actor_kwargs,
        }
        self.actor = ActorNetwork(
            env.observation_space,
            env.action_space,
            key=actor_key,
            **actor_kwargs,
        )
        critics_keys = jax.random.split(critic_key, 2)  # 2 critics
        self.critics = eqx.filter_vmap(
            lambda key: QValueNetwork(
                env.observation_space,
                env.action_space,
                key=key,
                **trainer.critic_kwargs,
            )
        )(critics_keys)
        self.actor_target = self.actor
        self.critics_target = self.critics

        self.actor_optimizer_state = trainer.actor_optimizer.init(
            eqx.filter(self.actor, eqx.is_inexact_array)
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
        self, key: PRNGKeyArray, observation: PyTree, deterministic: bool = False
    ):
        noise = 0.0
        if not deterministic:
            update_count = jym.tree.get_first(self.critics_optimizer_state, "count")
            noise = self.trainer.exploration_noise_schedule(update_count)
        observation = self.normalizer.normalize_obs(observation)
        action = self.actor(observation).mode()
        return _add_noise(key, action, self.action_space, noise)

    def get_value(self, observation: PyTree):
        observation = self.normalizer.normalize_obs(observation)
        action = self.actor(observation).mode()
        critic = _first_critic(self.critics)
        return QValue(critic(observation, action)).gather(action)

    def update_critics_params(self, key, batch: Transition):
        @eqx.filter_grad
        def __critic_loss(critic: QValueNetwork):
            q = QValue(jax.vmap(critic)(batch.observation, batch.action))
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, batch.action)
            q_loss = optax.losses.squared_error(q_taken, target)
            return jnp.mean(q_loss)

        def __target_q(critic: QValueNetwork):
            q = QValue(jax.vmap(critic)(batch.next_observation, next_action))
            return jax.vmap(lambda q, a: q.gather(a))(q, next_action)

        trainer = self.trainer

        next_action = jax.vmap(self.actor_target)(batch.next_observation).mode()
        next_action = _add_noise(
            key,
            next_action,
            self.action_space,
            trainer.target_noise,
            trainer.target_noise_clip,
        )
        q_next = eqx.filter_vmap(__target_q)(self.critics_target).min(axis=0)
        target = batch.reward + (1 - batch.terminated) * trainer.gamma * q_next

        grads = eqx.filter_vmap(__critic_loss)(self.critics)
        updates, optimizer_state = trainer.critics_optimizer.update(
            grads,
            self.critics_optimizer_state,
            eqx.filter(self.critics, eqx.is_inexact_array),
        )
        new_critics = eqx.apply_updates(self.critics, updates)

        # update target critics
        new_critics_target = jym.filter_polyak_update(
            new_critics, self.critics_target, trainer.tau
        )
        return self.replace(
            critics=new_critics,
            critics_target=new_critics_target,
            critics_optimizer_state=optimizer_state,
        )

    def update_actor_params(self, batch: Transition):
        @eqx.filter_grad
        def __actor_loss(actor: ActorNetwork):
            action = jax.vmap(actor)(batch.observation).mode()
            critic = _first_critic(self.critics)  # Q1 only, as in TD3
            q = QValue(jax.vmap(critic)(batch.observation, action))
            # nothing is gathered in Box spaces(no-op), but composites are combined in gather():
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, action)
            return -jnp.mean(q_taken)

        trainer = self.trainer

        grads = __actor_loss(self.actor)
        updates, optimizer_state = trainer.actor_optimizer.update(
            grads,
            self.actor_optimizer_state,
            eqx.filter(self.actor, eqx.is_inexact_array),
        )
        new_actor = eqx.apply_updates(self.actor, updates)

        # update target actor
        new_actor_target = jym.filter_polyak_update(
            new_actor, self.actor_target, trainer.tau
        )
        return self.replace(
            actor=new_actor,
            actor_target=new_actor_target,
            actor_optimizer_state=optimizer_state,
        )
