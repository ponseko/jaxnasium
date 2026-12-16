from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

import jaxnasium as jym
from jaxnasium import Environment

from ._algorithm import RLAgent, RLAlgorithm
from .core import Transition


def _sample(space, mask, key):
    if mask is None or isinstance(space, jym.Box):  # masks are ignored for Box
        return space.sample(key)
    mask = mask | ~mask.any(axis=-1, keepdims=True)  # all masked = any action
    logits = jnp.where(mask, 0.0, -jnp.inf)
    return jax.random.categorical(key, logits, axis=-1).astype(space.dtype)


class RandomAgent(RLAgent):
    """Takes uniformly random (valid) actions."""

    trainer: Any
    action_space: Any

    def __init__(self, key, env, trainer):
        self.trainer = trainer
        self.action_space = env.action_space

    def get_action(self, key, observation, deterministic=False):
        spaces, structure = jax.tree.flatten(self.action_space)
        mask = getattr(observation, "action_mask", None)
        masks = [None] * len(spaces) if mask is None else structure.flatten_up_to(mask)
        keys = jax.random.split(key, len(spaces))
        return jax.tree.unflatten(
            structure, [_sample(s, m, k) for s, m, k in zip(spaces, masks, keys)]
        )


class Random(RLAlgorithm[RandomAgent]):
    """Random agents (respects action masks).

    Does not train: (`train` simply returns a `RandomAgent`)."""

    num_envs: int = eqx.field(static=True, default=512)
    """ Environments in `collect_rollout`, and evaluation episodes run at once. """
    num_steps: int = eqx.field(static=True, default=128)
    """ Steps per environment in `collect_rollout`. """
    agent_type: type[RandomAgent] = eqx.field(
        static=True, kw_only=True, default=RandomAgent
    )

    def train(self, key, env, agent=None):
        if agent is None:
            agent = self.init_agent(key, env)
        return agent, {}

    def collect_rollout(self, env: Environment, rollout_state_or_key):
        """Collects `num_steps` steps of the given `env` with random actions.

        `rollout_state_or_key` is `(env_state, obs, rng)`, or a PRNG key to start from a reset.
        """
        rollout_state = rollout_state_or_key

        if not isinstance(rollout_state, tuple):  # a key: reset first
            reset_key, rng = jax.random.split(rollout_state)
            obs, env_state = env.reset(jax.random.split(reset_key, self.num_envs))
            rollout_state = (env_state, obs, rng)

        agent = self.init_agent(rollout_state[2], env)  # `RandomAgent` ignores the key

        def env_step(rollout_state, _):
            env_state, last_obs, rng = rollout_state
            rng, sample_key, step_key = jax.random.split(rng, 3)
            action = jax.vmap(agent.get_action)(
                jax.random.split(sample_key, self.num_envs), last_obs
            )
            (obsv, reward, terminated, truncated, info), env_state = env.step(
                jax.random.split(step_key, self.num_envs), env_state, action
            )
            transition = Transition(
                observation=last_obs,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
            )
            return (env_state, obsv, rng), transition

        return jax.lax.scan(env_step, rollout_state, None, self.num_steps)
