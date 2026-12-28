from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import InitVar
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
    EpsilonGreedy,
    Normalizer,
    QValue,
    Transition,
    TransitionBuffer,
)

from .agent_networks import QValueNetwork

logger = logging.getLogger(__name__)


class DQN(RLAlgorithm["DQNAgent"]):
    """Deep Q-Network (DQN) algorithm implementation.

    This implementation uses target networks with soft updates (polyak averaging),
    a replay buffer and epsilon-greedy exploration with optional annealing.
    """

    learning_rate_start: float = 2.5e-4
    learning_rate_end: float | None = eqx.field(static=True, default=None)
    epsilon_start: float = 1.0
    epsilon_end: float | None = eqx.field(static=True, default=0.05)
    exploration_fraction: float = eqx.field(static=True, default=0.1)
    """ Fraction of `total_timesteps` over which epsilon anneals from start to end. """
    gamma: float = 0.99
    max_grad_norm: float = 10.0
    optimizer_fn: Callable[..., optax.GradientTransformation] = eqx.field(
        static=True, default=partial(optax.adam, eps=1e-5)
    )  # Optax optimizer, called as `optimizer_fn(learning_rate=schedule)` after gradient clipping
    rollout_length: int = eqx.field(static=True, default=32)
    utd_ratio: float = eqx.field(static=True, default=0.03125)  # updates per env step
    replay_buffer_size: int = eqx.field(static=True, default=50_000)
    batch_size: int = eqx.field(static=True, default=256)
    warmup_steps: int = eqx.field(static=True, default=5_000)
    tau: float = 0.05

    total_timesteps: int = eqx.field(static=True, default=int(1e6))
    num_envs: int = eqx.field(static=True, default=8)

    normalize_observations: bool = eqx.field(static=True, default=True)
    normalize_rewards: bool = eqx.field(static=True, default=False)

    critic_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    agent_type: type[DQNAgent] | PyTree[type[DQNAgent]] = eqx.field(
        static=True, kw_only=True, default_factory=lambda: DQNAgent
    )

    # Deprecated
    update_every: InitVar[int | None] = None
    num_updates: InitVar[int | None] = None

    @property
    def epsilon_schedule(self):
        """Annealed over `exploration_fraction` of the gradient-step budget."""
        end = self.epsilon_start if self.epsilon_end is None else self.epsilon_end
        total_training_updates = self.num_iterations * self.num_critic_updates
        steps = max(1, int(self.exploration_fraction * total_training_updates))
        return optax.linear_schedule(self.epsilon_start, end, steps)

    @property
    def optimizer(self):
        start, end = self.learning_rate_start, self.learning_rate_end
        end = start if end is None else end
        total_training_updates = self.num_iterations * self.num_critic_updates
        learning_rate = optax.linear_schedule(start, end, total_training_updates)
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            self.optimizer_fn(learning_rate=learning_rate),
        )

    @property
    def num_iterations(self):
        return int(self.total_timesteps // self.rollout_length // self.num_envs)

    @property
    def num_critic_updates(self):
        """Gradient updates per training iteration."""
        return max(1, round(self.utd_ratio * self.rollout_length * self.num_envs))

    @eqx.filter_jit
    def train(
        self, key: PRNGKeyArray, env: Environment, agent: DQNAgent | None = None
    ) -> tuple[DQNAgent, PyTree[Float[Array, " num_iterations"]]]:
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
        agent: DQNAgent = runner_state[0]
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

    def collect_rollout(self, agent: DQNAgent, env: Environment, rollout_state):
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

    def _update_agent(
        self, key: PRNGKeyArray, agent: DQNAgent, buffer: TransitionBuffer
    ) -> DQNAgent:
        """gradient steps, each on its own freshly sampled batch."""

        def update_step(agent, key):
            batch = buffer.sample(key, with_next_obs=True).normalize(agent.normalizer)
            return agent.update_params(batch), None

        keys = jax.random.split(key, self.num_critic_updates)
        agent, _ = jym.filter_scan(update_step, agent, keys)
        return agent


class DQNAgent(RLAgent):
    trainer: DQN

    critic: QValueNetwork
    critic_target: QValueNetwork
    optimizer_state: optax.OptState
    normalizer: Normalizer

    def __init__(self, key, env: Environment, trainer: DQN):
        self.trainer = trainer
        self.critic = QValueNetwork(
            env.observation_space,
            env.action_space,
            key=key,
            **trainer.critic_kwargs,
        )
        self.critic_target = self.critic

        self.optimizer_state = trainer.optimizer.init(
            eqx.filter(self.critic, eqx.is_inexact_array)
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
        epsilon = 0.0
        if not deterministic:
            update_count = jym.tree.get_first(self.optimizer_state, "count")
            epsilon = self.trainer.epsilon_schedule(update_count)
        observation = self.normalizer.normalize_obs(observation)
        q_values = self.critic(observation)
        action_mask = getattr(observation, "action_mask", None)
        action_dist = EpsilonGreedy(q_values, epsilon=epsilon, action_mask=action_mask)
        return action_dist.sample(seed=key)

    def get_value(self, observation: PyTree):
        observation = self.normalizer.normalize_obs(observation)
        return self.critic(observation)

    def update_params(self, batch: Transition):
        @eqx.filter_grad
        def __dqn_loss(params: QValueNetwork, train_batch: Transition):
            q = QValue(jax.vmap(params)(train_batch.observation))
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, train_batch.action)
            q_loss = optax.losses.squared_error(q_taken, target)
            return jnp.mean(q_loss)

        trainer = self.trainer

        # Compute target
        q_target_output = QValue(jax.vmap(self.critic_target)(batch.next_observation))
        q_target_output = jax.vmap(lambda q: q.max())(q_target_output)
        target = batch.reward + (1 - batch.terminated) * trainer.gamma * q_target_output

        grads = __dqn_loss(self.critic, batch)
        updates, optimizer_state = trainer.optimizer.update(
            grads, self.optimizer_state, eqx.filter(self.critic, eqx.is_inexact_array)
        )
        new_critic = eqx.apply_updates(self.critic, updates)

        # update target
        new_critic_target = jym.filter_polyak_update(
            new_critic, self.critic_target, trainer.tau
        )

        return self.replace(
            critic=new_critic,
            critic_target=new_critic_target,
            optimizer_state=optimizer_state,
        )
