from __future__ import annotations

import logging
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
    MultiAgentWrapper,
    Normalizer,
    QValue,
    Schedule,
    Transition,
    TransitionBuffer,
)

from . import _pgx_replay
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
    update_every: int = eqx.field(static=True, default=256)
    num_updates: int = eqx.field(static=True, default=8)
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

    @property
    def epsilon_schedule(self) -> Schedule:
        """Annealed over `exploration_fraction` of the gradient-step budget."""
        return Schedule(
            self.epsilon_start,
            self.epsilon_end,
            max(1, int(self.exploration_fraction * self.num_training_updates)),
        )

    @property
    def optimizer(self):
        learning_rate = Schedule(
            self.learning_rate_start, self.learning_rate_end, self.num_training_updates
        )
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            optax.adam(learning_rate=learning_rate, eps=1e-4),
        )

    @property
    def num_iterations(self):
        return int(self.total_timesteps // self.rollout_length // self.num_envs)

    @property
    def rollout_length(self):
        if self.update_every < self.num_envs:
            raise ValueError(
                f"`update_every` ({self.update_every}) must be >= `num_envs` ({self.num_envs})"
            )
        return int(self.update_every // self.num_envs)

    @property
    def num_training_updates(self):
        return self.num_iterations * self.num_updates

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
        buffer_type = TransitionBuffer
        if dummy_trajectory.info and "pgx_acting_player" in dummy_trajectory.info:
            buffer_type = partial(_pgx_replay.DecisionBuffer, last_obs=warmup_state[1])
        agent, dummy_trajectory = self._prepare_replay(agent, dummy_trajectory)
        buffer = buffer_type(
            max_size=self.replay_buffer_size,
            sample_batch_size=self.batch_size,
            data_sample=dummy_trajectory,
        )
        buffer = buffer.insert(dummy_trajectory)  # Add minimum data to the buffer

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
        agent, trajectory_batch = self._prepare_replay(agent, trajectory_batch, buffer)

        # Add new data to buffer & Sample update batch from the buffer
        buffer = buffer.insert(trajectory_batch)

        rng, update_key = jax.random.split(rng)
        if isinstance(buffer, _pgx_replay.DecisionBuffer):
            buffer = eqx.tree_at(lambda b: b.last_obs, buffer, last_obs)
        agent = self._update_agent(update_key, agent, buffer)

        runner_state = (agent, buffer, env_state, last_obs, rng)
        return runner_state, metric

    def collect_rollout(self, agent: DQNAgent, env: Environment, rollout_state):
        if isinstance(agent, MultiAgentWrapper) and jym.is_wrapped(env, "PgxWrapper"):
            # An idle player may have skipped updates while others kept learning.
            epsilon = tuple(
                a.trainer.epsilon_schedule(
                    jym.tree.get_first(a.optimizer_state, "count")
                )
                for a in agent.agents
            )
        else:
            epsilon = self.epsilon_schedule(
                jym.tree.get_first(agent.optimizer_state, "count")
            )
        get_action = partial(agent.get_action, epsilon=epsilon)

        def env_step(rollout_state, _):
            env_state, last_obs, rng = rollout_state
            rng, sample_key, step_key = jax.random.split(rng, 3)

            # select an action
            sample_key = jax.random.split(sample_key, self.num_envs)
            action = jax.vmap(get_action)(sample_key, last_obs)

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

    def _prepare_replay(self, agent, rollout: Transition, buffer=None):
        batch = rollout.without_log_info()
        if not rollout.info or "pgx_acting_player" not in rollout.info:
            return agent.update_normalizer(batch), batch

        acting = rollout.info["pgx_acting_player"]
        masks = tuple(
            _pgx_replay.ObservationMask(acting == i) for i in range(len(batch.reward))
        )
        agent = agent.update_normalizer(batch.replace(extra=masks))
        return agent, _pgx_replay.decisions(rollout, agent.trainer.gamma, buffer)

    def _update_agent(
        self, key: PRNGKeyArray, agent: DQNAgent, buffer: TransitionBuffer
    ) -> DQNAgent:
        """`num_updates` gradient steps, each on its own freshly sampled batch."""

        def update_step(agent, key):
            batch = buffer.sample(key, with_next_obs=True).normalize(agent.normalizer)
            return agent.update_params(batch), None

        keys = jax.random.split(key, self.num_updates)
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
        self,
        key: PRNGKeyArray,
        observation: PyTree,
        deterministic: bool = False,
        epsilon: float = 0.0,
    ):
        if deterministic:
            assert epsilon == 0.0, "Non-zero epsilon for deterministic action"
        observation = self.normalizer.normalize_obs(observation)
        q_values = self.critic(observation)
        action_mask = getattr(observation, "action_mask", None)
        action_dist = EpsilonGreedy(q_values, epsilon=epsilon, action_mask=action_mask)
        return action_dist.sample(seed=key)

    def get_value(self, observation: PyTree):
        observation = self.normalizer.normalize_obs(observation)
        return self.critic(observation)

    def update_normalizer(self, batch: Transition):
        if isinstance(batch.extra, _pgx_replay.ObservationMask):
            obs_mask = batch.extra.acted
            # Only the player who acted saw this observation. All players can
            # receive a reward, even on a turn when they did not act.
            normalizer = _pgx_replay.apply_if_any(
                obs_mask,
                self.normalizer,
                lambda: self.normalizer.update_obs(batch.observation, mask=obs_mask),
            )
            return self.replace(
                normalizer=normalizer.update_reward(
                    batch.reward, batch.terminated | batch.truncated
                )
            )
        return self.replace(normalizer=self.normalizer.update(batch))

    def update_params(self, batch: Transition):
        if isinstance(batch.extra, _pgx_replay.Turn):
            # Zero gradients alone would still advance Adam and the target network.
            discount = self.trainer.gamma**batch.extra.steps
            return _pgx_replay.apply_if_any(
                batch.extra.ready, self, lambda: self._update_params(batch, discount)
            )
        return self._update_params(batch, self.trainer.gamma)

    def _update_params(self, batch: Transition, discount):
        @eqx.filter_grad
        def __dqn_loss(params: QValueNetwork, train_batch: Transition):
            q = QValue(jax.vmap(params)(train_batch.observation))
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, train_batch.action)
            q_loss = optax.losses.squared_error(q_taken, target)
            if isinstance(train_batch.extra, _pgx_replay.Turn):
                ready = train_batch.extra.ready
                return jnp.sum(q_loss, where=ready) / jnp.maximum(ready.sum(), 1)
            return jnp.mean(q_loss)

        trainer = self.trainer

        # Compute target
        q_target_output = QValue(jax.vmap(self.critic_target)(batch.next_observation))
        q_target_output = jax.vmap(lambda q: q.max())(q_target_output)
        target = batch.reward + (1 - batch.terminated) * discount * q_target_output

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
