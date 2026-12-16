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
    Normalizer,
    QValue,
    Schedule,
    TanhDeterministicHead,
    Transition,
    TransitionBuffer,
    default_action_head,
)

from .agent_networks import ActorNetwork, QValueNetwork

logger = logging.getLogger(__name__)

_DDPG_ACTION_HEAD = eqx.Partial(default_action_head, continuous=TanhDeterministicHead)


class DDPG(RLAlgorithm["DDPGAgent"]):
    learning_rate_actor_start: float = 3e-4
    learning_rate_actor_end: float | None = eqx.field(static=True, default=None)
    learning_rate_critic_start: float = 3e-4
    learning_rate_critic_end: float | None = eqx.field(static=True, default=None)
    exploration_noise_start: float = 0.1
    exploration_noise_end: float | None = eqx.field(static=True, default=None)
    exploration_fraction: float = eqx.field(static=True, default=0.1)
    """ Fraction of `total_timesteps` over which the noise anneals from start to end. """
    gamma: float = 0.99
    max_grad_norm: float = 10.0
    update_every: int = eqx.field(static=True, default=128)
    num_updates: int = eqx.field(static=True, default=8)
    replay_buffer_size: int = eqx.field(static=True, default=50_000)
    batch_size: int = eqx.field(static=True, default=256)
    warmup_steps: int = eqx.field(static=True, default=10_000)
    tau: float = 0.005

    total_timesteps: int = eqx.field(static=True, default=int(1e6))
    num_envs: int = eqx.field(static=True, default=8)

    normalize_observations: bool = eqx.field(static=True, default=True)
    normalize_rewards: bool = eqx.field(static=True, default=False)

    actor_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    critic_kwargs: dict[str, Any] = eqx.field(static=True, default_factory=dict)
    agent_type: type[DDPGAgent] | PyTree[type[DDPGAgent]] = eqx.field(
        static=True, kw_only=True, default_factory=lambda: DDPGAgent
    )

    @property
    def exploration_noise_schedule(self) -> Schedule:
        """Annealed over `exploration_fraction` of the gradient-step budget."""
        return Schedule(
            self.exploration_noise_start,
            self.exploration_noise_end,
            max(1, int(self.exploration_fraction * self.num_training_updates)),
        )

    @property
    def actor_optimizer(self):
        learning_rate = Schedule(
            self.learning_rate_actor_start,
            self.learning_rate_actor_end,
            self.num_training_updates,
        )
        return optax.chain(
            optax.clip_by_global_norm(self.max_grad_norm),
            optax.adam(learning_rate=learning_rate, eps=1e-4),
        )

    @property
    def critic_optimizer(self):
        learning_rate = Schedule(
            self.learning_rate_critic_start,
            self.learning_rate_critic_end,
            self.num_training_updates,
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
        self, key: PRNGKeyArray, env: Environment, agent: DDPGAgent | None = None
    ) -> tuple[DDPGAgent, PyTree[Float[Array, " num_iterations"]]]:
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
        agent = agent.update_normalizer(dummy_trajectory)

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
        agent: DDPGAgent = runner_state[0]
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
        agent = agent.update_normalizer(trajectory_batch)

        rng, update_key = jax.random.split(rng)
        agent = self._update_agent(update_key, agent, buffer)

        runner_state = (agent, buffer, env_state, last_obs, rng)
        return runner_state, metric

    def collect_rollout(self, agent: DDPGAgent, env: Environment, rollout_state):
        update_count = jym.tree.get_first(agent.critic_optimizer_state, "count")
        get_action = partial(
            agent.get_action, noise=self.exploration_noise_schedule(update_count)
        )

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

    def _update_agent(
        self, key: PRNGKeyArray, agent: DDPGAgent, buffer: TransitionBuffer
    ) -> DDPGAgent:
        """`num_updates` critic + actor steps, each on its own freshly sampled batch."""

        def scan_fn(carry, _):
            agent, rng = carry
            rng, sample_key = jax.random.split(rng)
            minibatch = buffer.sample(sample_key, with_next_obs=True)
            minibatch = minibatch.normalize(agent.normalizer)
            agent = agent.update_critic_params(minibatch)
            agent = agent.update_actor_params(minibatch)
            return (agent, rng), None

        (updated_agent, _), _ = jym.filter_scan(
            scan_fn, (agent, key), None, length=self.num_updates
        )
        return updated_agent


class DDPGAgent(RLAgent):
    trainer: DDPG

    actor: ActorNetwork
    actor_target: ActorNetwork
    critic: QValueNetwork
    critic_target: QValueNetwork
    actor_optimizer_state: optax.OptState
    critic_optimizer_state: optax.OptState
    normalizer: Normalizer
    action_space: PyTree[jym.Box] = eqx.field(static=True)

    def __init__(self, key, env: Environment, trainer: DDPG):
        self.trainer = trainer
        self.action_space = env.action_space
        actor_key, critic_key = jax.random.split(key)

        actor_kwargs = {
            "output_network_spec": _DDPG_ACTION_HEAD,
            **trainer.actor_kwargs,
        }
        self.actor = ActorNetwork(
            env.observation_space,
            env.action_space,
            key=actor_key,
            **actor_kwargs,
        )
        self.critic = QValueNetwork(
            env.observation_space,
            env.action_space,
            key=critic_key,
            **trainer.critic_kwargs,
        )
        self.actor_target = self.actor
        self.critic_target = self.critic

        self.actor_optimizer_state = trainer.actor_optimizer.init(
            eqx.filter(self.actor, eqx.is_inexact_array)
        )
        self.critic_optimizer_state = trainer.critic_optimizer.init(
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
        noise: float = 0.0,
    ):
        if deterministic:
            assert noise == 0.0, "Non-zero noise for deterministic action"
        observation = self.normalizer.normalize_obs(observation)
        action = self.actor(observation).mode()

        def add_noise(a, space: jym.Box, k):
            low, high = jnp.asarray(space.low), jnp.asarray(space.high)
            scale = noise * (high - low) / 2.0
            return jnp.clip(a + scale * jax.random.normal(k, a.shape), low, high)

        keys = jym.tree.split_key_like(key, action)
        return jax.tree.map(add_noise, action, self.action_space, keys)

    def get_value(self, observation: PyTree):
        observation = self.normalizer.normalize_obs(observation)
        action = self.actor(observation).mode()
        return QValue(self.critic(observation, action)).gather(action)

    def update_normalizer(self, batch: Transition):
        return self.replace(normalizer=self.normalizer.update(batch))

    def update_critic_params(self, batch: Transition):
        @eqx.filter_grad
        def __critic_loss(params: QValueNetwork):
            q = QValue(jax.vmap(params)(batch.observation, batch.action))
            q_taken = jax.vmap(lambda q, a: q.gather(a))(q, batch.action)
            q_loss = optax.losses.squared_error(q_taken, target)
            return jnp.mean(q_loss)

        trainer = self.trainer

        # Compute target: Q'(s', mu'(s'))
        next_action = jax.vmap(self.actor_target)(batch.next_observation).mode()
        q_next = QValue(
            jax.vmap(self.critic_target)(batch.next_observation, next_action)
        )
        q_next = jax.vmap(lambda q, a: q.gather(a))(q_next, next_action)
        target = batch.reward + (1 - batch.terminated) * trainer.gamma * q_next

        grads = __critic_loss(self.critic)
        updates, optimizer_state = trainer.critic_optimizer.update(
            grads,
            self.critic_optimizer_state,
            eqx.filter(self.critic, eqx.is_inexact_array),
        )
        new_critic = eqx.apply_updates(self.critic, updates)

        # update target critic
        new_critic_target = jym.filter_polyak_update(
            new_critic, self.critic_target, trainer.tau
        )
        return self.replace(
            critic=new_critic,
            critic_target=new_critic_target,
            critic_optimizer_state=optimizer_state,
        )

    def update_actor_params(self, batch: Transition):
        @eqx.filter_grad
        def __actor_loss(actor: ActorNetwork):
            action = jax.vmap(actor)(batch.observation).mode()
            q = QValue(jax.vmap(self.critic)(batch.observation, action))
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
