import logging
import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from functools import partial, reduce
from typing import Any, Generic, Literal, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray, PyTree, Real

import jaxnasium as jym
from jaxnasium._environment import (
    ORIGINAL_OBSERVATION_KEY,
    Environment,
    Observation,
    TEnvState,
    TimeStep,
)
from jaxnasium._spaces import Box, Discrete, MultiDiscrete, Space
from jaxnasium._types import AgentObservation

from ._util import partition_obs_and_masks

logger = logging.getLogger(__name__)


class Wrapper(Environment):
    """Base class for all wrappers."""

    _env: Environment

    def __check_init__(self):
        logger.info(f"Wrapping environment with {self.__class__.__name__}")

    def reset_env(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        return self._env.reset_env(key)

    def step_env(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[Real[Array, "..."]]
    ) -> tuple[TimeStep, TEnvState]:
        return self._env.step_env(key, state, action)

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, Any]:
        return self._env.reset(key)

    def step(
        self, key: PRNGKeyArray, state: Any, action: PyTree[Real[Array, "..."]]
    ) -> tuple[TimeStep, Any]:
        return self._env.step(key, state, action)

    @property
    def action_space(self) -> Space | PyTree[Space]:
        return self._env.action_space

    @property
    def observation_space(self) -> Space | PyTree[Space]:
        return self._env.observation_space

    @property
    def multi_agent(self) -> bool:
        return getattr(self, "_multi_agent", getattr(self._env, "multi_agent", False))

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def state_type(self):
        raise TypeError(
            "Cannot access `state_type` of a wrapper; access it on the wrapped environment instead."
        )


def is_wrapped(wrapped_env: Environment, wrapper_class: type | str) -> bool:
    """
    Check if the environment is wrapped with a specific wrapper class.
    """
    current_env = wrapped_env
    while isinstance(current_env, Wrapper):
        if isinstance(
            wrapper_class, str
        ):  # Handle string class names, incl. base classes
            if any(c.__name__ == wrapper_class for c in type(current_env).__mro__):
                return True
        else:  # Handle class type inputs
            if isinstance(current_env, wrapper_class):
                return True
        current_env = current_env._env
    return False


def remove_wrapper(wrapped_env: Environment, wrapper_class: type) -> Environment:
    """Remove every `wrapper_class` from the environment, keeping the rest of the stack."""

    def rebuild(env: Environment) -> Environment:
        if not isinstance(env, Wrapper):
            return env
        if isinstance(env, wrapper_class):
            return rebuild(env._env)  # drop this one, keep looking further in
        inner = env._env
        replacement = rebuild(inner)
        if replacement is inner:
            return env
        return eqx.tree_at(
            lambda e: e._env, env, replacement, is_leaf=lambda x: x is inner
        )

    return rebuild(wrapped_env)


def unwrap_to(wrapped_env: Environment, wrapper_class: type) -> Environment:
    """The environment inside the outermost `wrapper_class`, dropping everything around it."""
    current_env = wrapped_env
    while isinstance(current_env, Wrapper):
        if isinstance(current_env, wrapper_class):
            return current_env._env
        current_env = current_env._env
    return wrapped_env


def insert_wrapper(
    wrapped_env: Environment,
    new_wrapper: Callable[[Environment], Environment],
    *,
    inner_wrapper: type,
) -> Environment:
    """Insert a wrapper into a stack of wrappers at the position of a given inner wrapper."""

    def rewrap(env: Environment) -> Environment:
        if not isinstance(env, Wrapper):
            return env
        inner = env._env
        replacement = (
            new_wrapper(inner) if isinstance(env, inner_wrapper) else rewrap(inner)
        )
        if replacement is inner:
            return env
        return eqx.tree_at(
            lambda e: e._env, env, replacement, is_leaf=lambda x: x is inner
        )

    return rewrap(wrapped_env)


class VecEnvWrapper(Wrapper):
    """
    Wrapper to vectorize environments.
    Simply calls `jax.vmap` on the `reset` and `step` methods of the environment.
    The number of environmnents is determined by the leading axis of the
    inputs to the `reset` and `step` methods, as if you would call `jax.vmap` directly.

    We use a wrapper instead of `jax.vmap` in each algorithm directly to control where
    the vectorization happens. This allows other wrappers to act on the vectorized
    environment, e.g. `NormalizeVecObsWrapper` and `NormalizeVecRewardWrapper`.
    """

    def __check_init__(self):
        if is_wrapped(self._env, "GymnasiumWrapper"):
            n = getattr(self._env, "_internal_num_envs", None)
            if n is not None:
                raise ValueError(
                    f"GymnasiumWrapper is already vectorized (num_envs={n}): "
                    "do not wrap it in a VecEnvWrapper."
                )
            raise ValueError(
                "GymnasiumWrapper cannot be vectorized with a VecEnvWrapper "
                "(its step callback is not vmappable). Vectorize on the "
                "Gymnasium side with a gymnasium.vector.VectorEnv."
            )

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, Any]:
        obs, state = jax.vmap(self._env.reset)(key)
        return obs, state

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[Real[Array, "..."]]
    ) -> tuple[TimeStep, TEnvState]:
        timestep, state = jax.vmap(self._env.step)(key, state, action)
        return timestep, state


def _check_not_vectorized(env: Environment, wrapper_name: str) -> None:
    """Guard for wrappers that operate on unbatched (single-environment) leaves."""
    vectorized_gymnasium = is_wrapped(env, "GymnasiumWrapper") and (
        getattr(env, "_internal_num_envs", None) is not None
    )
    if is_wrapped(env, VecEnvWrapper) or vectorized_gymnasium:
        raise ValueError(
            f"{wrapper_name} must be applied before vectorization (`VecEnvWrapper`)."
        )


class LogEnvState(eqx.Module, Generic[TEnvState]):
    env_state: TEnvState
    episode_returns: float | Array
    episode_lengths: int | Array
    returned_episode_returns: float | Array
    returned_episode_lengths: int | Array
    timestep: Int[Array, " "]


class LogWrapper(Wrapper):
    """
    Log the episode returns and lengths. Modeled after the LogWrapper in
    [PureJaxRL](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py#L73).

    This wrapper inserts episode returns and lengths into the `info` dictionary of the
    `TimeStep` object. The `returned_episode_returns` and `returned_episode_lengths`
    are the returns and lengths of the last completed episode.

    After collecting a trajectory of `n` steps and collecting all the info dicts,
    the episode returns may be collected via:
    ```python
    return_values = jax.tree.map(
        lambda x: x[data["returned_episode"]], data["returned_episode_returns"]
    )
    ```

    **Arguments:**

    - `_env`: Environment to wrap.
    """

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, LogEnvState]:
        obs, env_state = self._env.reset(key)

        # Infer the reward shape from the environment step function:
        reward_template = jax.eval_shape(
            lambda s: self._env.step(key, s, self._env.sample_action(key))[0].reward,
            env_state,
        )

        # Keep returns as float (in case they are returned as bool/int); to not break the scan
        initial_returns = jax.tree.map(
            lambda r: jnp.zeros(r.shape, jnp.promote_types(r.dtype, jnp.float32)),
            reward_template,
        )
        initial_lengths = jym.tree.zeros_like(reward_template, dtype=jnp.int32)
        state = LogEnvState(
            env_state=env_state,
            episode_returns=initial_returns,
            episode_lengths=initial_lengths,
            returned_episode_returns=initial_returns,
            returned_episode_lengths=initial_lengths,
            timestep=jnp.asarray(0),
        )

        return obs, state

    def step(
        self, key: PRNGKeyArray, state: LogEnvState, action: PyTree[int | float | Array]
    ) -> tuple[TimeStep, LogEnvState]:
        timestep, env_state = self._env.step(key, state.env_state, action)

        terminated, truncated = timestep.terminated, timestep.truncated
        assert jax.tree.structure(terminated) == jax.tree.structure(truncated)

        done = jax.tree.map(jnp.logical_or, terminated, truncated)
        done = reduce(jnp.logical_and, jax.tree.leaves(done))

        new_episode_return = jym.tree.add(state.episode_returns, timestep.reward)
        new_episode_length = jym.tree.add(state.episode_lengths, 1)

        state = LogEnvState(
            env_state=env_state,
            episode_returns=jym.tree.mul(new_episode_return, (1 - done)),  # done reset
            episode_lengths=jym.tree.mul(new_episode_length, (1 - done)),  # done reset
            # If done, set new episode return (/length); else, keep old episode return (/length)
            returned_episode_returns=jym.tree.add(
                jym.tree.mul(state.returned_episode_returns, (1 - done)),
                jym.tree.mul(new_episode_return, done),
            ),
            returned_episode_lengths=jym.tree.add(
                jym.tree.mul(state.returned_episode_lengths, (1 - done)),
                jym.tree.mul(new_episode_length, done),
            ),
            timestep=state.timestep + 1,
        )
        info = {
            **timestep.info,
            "returned_episode_returns": state.returned_episode_returns,
            "returned_episode_lengths": state.returned_episode_lengths,
            "timestep": jnp.full(jnp.shape(done), state.timestep),
            "returned_episode": done,
        }
        return timestep._replace(info=info), state

    def _flat_reward(self, rewards: float | PyTree[float]):
        return jnp.array(jax.tree.leaves(rewards)).squeeze()


class NormalizeVecObsState(eqx.Module, Generic[TEnvState]):
    env_state: TEnvState
    mean: Float[Array, "..."]
    var: Float[Array, "..."]
    count: Float[Array, "..."]


class NormalizeVecObsWrapper(Wrapper):
    """
    Normalize the observations of the environment via running mean and variance.
    This wrapper acts on vectorized environments and in turn should be wrapped within
    a `VecEnvWrapper`.

    **Arguments:**

    - `_env`: Environment to wrap.
    """

    def __check_init__(self):
        if not is_wrapped(self._env, VecEnvWrapper):
            raise ValueError(
                "NormalizeVecObsWrapper must be wrapped around a `VecEnvWrapper`.\n"
                " Please wrap the environment with `VecEnvWrapper` first."
            )

    def update_state_and_get_obs(self, obs, state: NormalizeVecObsState):
        batch_mean = jax.tree.map(lambda o: jnp.mean(o, axis=0), obs)
        batch_var = jax.tree.map(lambda o: jnp.var(o, axis=0), obs)
        batch_count = jax.tree.leaves(obs)[0].shape[0]

        delta = jax.tree.map(lambda m, b: b - m, state.mean, batch_mean)
        tot_count = state.count + batch_count
        new_mean = jax.tree.map(
            lambda m, d: m + d * batch_count / tot_count,
            state.mean,
            delta,
        )

        m_a = jax.tree.map(lambda v: v * state.count, state.var)
        m_b = jax.tree.map(lambda v: v * batch_count, batch_var)
        M2 = jax.tree.map(
            lambda a, b, d: (
                a + b + jnp.square(d) * state.count * batch_count / tot_count
            ),
            m_a,
            m_b,
            delta,
        )
        new_var = jax.tree.map(lambda m: m / tot_count, M2)
        new_count = tot_count
        new_state = NormalizeVecObsState(
            env_state=state.env_state, mean=new_mean, var=new_var, count=new_count
        )

        normalized_obs = jax.tree.map(
            lambda o, m, v: (o - m) / jnp.sqrt(v + 1e-8), obs, new_mean, new_var
        )
        return normalized_obs, new_state

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, NormalizeVecObsState]:
        obs, env_state = self._env.reset(key)
        obs, masks = partition_obs_and_masks(obs, self._env.multi_agent)
        obs_template = jax.tree.map(lambda o: o[0], obs)
        state = NormalizeVecObsState(
            env_state=env_state,
            mean=jax.tree.map(jnp.zeros_like, obs_template),
            var=jax.tree.map(jnp.ones_like, obs_template),
            count=jnp.asarray(1e-4),
        )
        normalized_obs, state = self.update_state_and_get_obs(obs, state)
        normalized_obs = eqx.combine(normalized_obs, masks)
        return normalized_obs, state

    def step(
        self,
        key: PRNGKeyArray,
        state: NormalizeVecObsState,
        action: PyTree[int | float | Array],
    ) -> tuple[TimeStep, NormalizeVecObsState]:
        timestep, env_state = self._env.step(key, state.env_state, action)
        obs = timestep.observation
        obs, masks = partition_obs_and_masks(obs, self._env.multi_agent)
        state = replace(state, env_state=env_state)
        normalized_obs, state = self.update_state_and_get_obs(obs, state)
        normalized_obs = eqx.combine(normalized_obs, masks)
        return timestep._replace(observation=normalized_obs), state


class NormalizeVecRewState(eqx.Module, Generic[TEnvState]):
    env_state: TEnvState
    mean: Float[Array, "..."]
    var: Float[Array, "..."]
    count: Float[Array, "..."]
    return_val: Float[Array, "..."]


class NormalizeVecRewardWrapper(Wrapper):
    """
    Normalize the rewards of the environment via running mean and variance.
    This wrapper acts on vectorized environments and in turn should be wrapped within
    a `VecEnvWrapper`.

    **Arguments:**

    - `_env`: Environment to wrap.
    - `gamma`: Discount factor for the rewards.
    """

    gamma: float = 0.99

    def __check_init__(self):
        if not is_wrapped(self._env, VecEnvWrapper):
            raise ValueError(
                "NormalizeVecRewardWrapper must be wrapped around a `VecEnvWrapper`.\n"
                " Please wrap the environment with `VecEnvWrapper` first."
            )

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, NormalizeVecRewState]:
        obs, env_state = self._env.reset(key)
        batch_count = jax.tree.leaves(obs)[0].shape[0]
        num_agents = self._env.agent_structure.num_leaves
        state = NormalizeVecRewState(
            env_state=env_state,
            mean=jnp.zeros((num_agents,)),
            var=jnp.ones((num_agents,)),
            count=jnp.asarray(1e-4),
            return_val=jnp.zeros((num_agents, batch_count)),
        )

        return obs, state

    def step(
        self,
        key: PRNGKeyArray,
        state: NormalizeVecRewState,
        action: PyTree[int | float | Array],
    ) -> tuple[TimeStep, NormalizeVecRewState]:
        (obs, reward, terminated, truncated, info), env_state = self._env.step(
            key, state.env_state, action
        )

        # Stack rewards to (num_agents, batch_count) -- reconstruct PyTree later
        reward_leaves, reward_structure = jax.tree.flatten(reward)
        reward_arr = jnp.stack(reward_leaves)
        done = jnp.stack(
            jax.tree.leaves(jax.tree.map(jnp.logical_or, terminated, truncated))
        )
        return_val = state.return_val * self.gamma * (1 - done) + reward_arr

        batch_mean = jnp.mean(return_val, axis=-1)
        batch_var = jnp.var(return_val, axis=-1)
        batch_count = jax.tree.leaves(obs)[0].shape[0]

        delta = batch_mean - state.mean
        tot_count = state.count + batch_count

        new_mean = state.mean + delta * batch_count / tot_count
        m_a = state.var * state.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        state = NormalizeVecRewState(
            env_state=env_state,
            mean=new_mean,
            var=new_var,
            count=new_count,
            return_val=return_val,
        )

        reward_arr = reward_arr / jnp.sqrt(state.var[:, None] + 1e-8)
        reward = jax.tree.unflatten(reward_structure, reward_arr)

        return TimeStep(obs, reward, terminated, truncated, info), state


def _is_space(x: Any) -> bool:
    return isinstance(x, Space)


class TransformObservationWrapper(Wrapper):
    """Transform observations with a function.

    `func` (and `observation_space_fn`) is applied to each observation leaf.
    terminal observations (in info) are also transformed, and action masks are untouched.

    **Arguments:**

    - `env`: Environment to wrap.
    - `func`: Function applied to every observation leaf, or a pytree of functions with the
        same structure as the observation (one function per leaf).
    - `observation_space_fn`: Function giving the new space of every observation leaf, or a
        pytree of them (same structure). If None, the observation space is kept, so pass it
        whenever `func` would change the observation space shape or dtype.
    """

    func: Callable | PyTree[Callable]
    observation_space_fn: Callable | PyTree[Callable] | None = None

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        obs, env_state = self._env.reset(key)
        return self.observation(obs), env_state

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[int | float | Array]
    ) -> tuple[TimeStep, TEnvState]:
        timestep, env_state = self._env.step(key, state, action)
        info = timestep.info
        if ORIGINAL_OBSERVATION_KEY in info:
            terminal = self.observation(info[ORIGINAL_OBSERVATION_KEY])
            info = {**info, ORIGINAL_OBSERVATION_KEY: terminal}
        obs = self.observation(timestep.observation)
        return timestep._replace(observation=obs, info=info), env_state

    def observation(self, observation: Observation) -> Observation:
        return self._map_leaves(self.func, observation)

    @property
    def observation_space(self) -> Space | PyTree[Space]:
        space = self._env.observation_space
        if self.observation_space_fn is None:
            return space
        return self._map_leaves(self.observation_space_fn, space)

    def _map_leaves(self, fns: Callable | PyTree[Callable], tree: PyTree) -> PyTree:
        """`fns` (one function, or one per leaf) on every observation leaf of `tree`, which
        is an observation or an observation space."""
        tree, masks = partition_obs_and_masks(tree, self._env.multi_agent)
        if callable(fns):
            tree = jax.tree.map(fns, tree, is_leaf=_is_space)
        else:
            tree = jax.tree.map(lambda fn, x: fn(x), fns, tree, is_leaf=_is_space)
        return eqx.combine(tree, masks)


def _flatten(x: Array) -> Array:
    """Flattens or leaves unchaged if a scalar"""
    return jnp.reshape(x, -1) if jnp.ndim(x) > 0 else x


def _flatten_space(space: Space) -> Space:
    if not hasattr(space, "shape") or space.shape == ():
        return space
    _space = deepcopy(space)
    flat_space_shape = int(np.prod(np.array(space.shape)))
    try:
        _space.shape = (flat_space_shape,)
    except AttributeError:  # Gymnasium envs have no setter on shape
        _space._shape = (flat_space_shape,)  # type: ignore

    # Also flatten the .low and .high attributes if they exist
    if hasattr(_space, "low") and hasattr(_space, "high"):
        _space.low = np.reshape(_space.low, (-1,))  # type: ignore
        _space.high = np.reshape(_space.high, (-1,))  # type: ignore

    if hasattr(_space, "nvec"):
        _space.nvec = np.reshape(_space.nvec, (-1,))  # type: ignore

    return _space


class FlattenObservationWrapper(TransformObservationWrapper):
    """Flatten the observations of the environment.
    Flattens each observation leaf to a vector, keeping the PyTree structure of the observation.

    **Arguments:**

    - `env`: Environment to wrap.
    """

    def __init__(self, env: Environment):
        super().__init__(env, _flatten, _flatten_space)

    def __check_init__(self):
        _check_not_vectorized(self._env, self.__class__.__name__)


class TransformRewardWrapper(Wrapper):
    """
    Transform the rewards of the environment using a given function.

    **Arguments:**

    - `_env`: Environment to wrap.
    - `transform_fn`: Function to transform the rewards.
    """

    transform_fn: Callable

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[int | float | Array]
    ) -> tuple[TimeStep, TEnvState]:
        timestep, env_state = self._env.step(key, state, action)
        transformed_reward = jax.tree.map(self.transform_fn, timestep.reward)
        return timestep._replace(reward=transformed_reward), env_state


class ScaleRewardWrapper(TransformRewardWrapper):
    """
    Scale the rewards of the environment by a given factor.

    **Arguments:**

    - `_env`: Environment to wrap.
    - `scale`: Factor to scale the rewards by.
    """

    scale: float

    def __init__(self, env: Environment, scale: float = 1.0):
        self._env = env
        self.scale = scale
        self.transform_fn = lambda r: r * scale


class TransformActionWrapper(Wrapper):
    """
    **Arguments:**

    - `env`: Environment to wrap.
    - `func`: Function applied to every action leaf, or a pytree of functions with the
        same structure as the action (one function per leaf).
    - `action_space_fn`: Function giving the new space of every action leaf of the
        wrapped environment, or a pytree of them (same structure). If None, the action
        space is kept, so pass it whenever `func` expects a different action space.
    """

    func: Callable | PyTree[Callable]
    action_space_fn: Callable | PyTree[Callable] | None = None

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[int | float | Array]
    ) -> tuple[TimeStep, TEnvState]:
        return self._env.step(key, state, self._map_leaves(self.func, action))

    @property
    def action_space(self) -> Space | PyTree[Space]:
        space = self._env.action_space
        if self.action_space_fn is None:
            return space
        return self._map_leaves(self.action_space_fn, space)

    @property
    def original_action_space(self) -> Space | PyTree[Space]:
        """The action space of the wrapped environment."""
        return self._env.action_space

    @staticmethod
    def _map_leaves(fns: Callable | PyTree[Callable], tree: PyTree) -> PyTree:
        if callable(fns):
            return jax.tree.map(fns, tree)
        return jax.tree.map(lambda fn, x: fn(x), fns, tree)


class ClipActionWrapper(TransformActionWrapper):
    """Clip continuous (`Box`) actions to the bounds of the action space.
    Other actions are a simply no-op.

    **Arguments:**

    - `env`: Environment to wrap.
    """

    def __init__(self, env: Environment):
        def clip_fn(space):
            if isinstance(space, Box):
                return lambda a: jnp.clip(a, space.low, space.high)
            return lambda a: a

        super().__init__(env, func=jax.tree.map(clip_fn, env.action_space))


class DiscreteActionWrapper(TransformActionWrapper):
    """
    Wrapper to convert continuous actions to discrete actions.

    **Arguments:**

    - `env`: Environment to wrap.
    - `num_actions`: Number of discrete actions to convert to.
    """

    num_actions: int = eqx.field(kw_only=True)  # kw only is ignored

    def __init__(self, env: Environment, num_actions: int):
        def to_continuous(space):
            if not isinstance(space, Box):
                raise TypeError(f"Expected Box actions, got {space}.")
            low = np.broadcast_to(space.low, space.shape)
            high = np.broadcast_to(space.high, space.shape)
            return lambda a: low + (a / (num_actions - 1)) * (high - low)

        def to_discrete(space):
            if space.shape in ((), (1,)):
                return Discrete(num_actions)
            if len(space.shape) == 1:
                return MultiDiscrete(nvec=np.full(space.shape[0], num_actions))
            raise ValueError(
                f"Action space of shape {space.shape} is not supported for DiscreteActionWrapper."
                "Please raise an issue on GitHub if you need this feature."
            )

        super().__init__(
            env, jax.tree.map(to_continuous, env.action_space), to_discrete
        )
        self.num_actions = num_actions

    def __check_init__(self):
        _check_not_vectorized(self._env, self.__class__.__name__)


class MetaParamsWrapper(Wrapper):
    """Adds params as to the `step` and `reset` signature similar to Gymnax"""

    def reset(self, key, params: dict):  # pyright: ignore[reportIncompatibleMethodOverride]
        env = self._env
        for k, value in params.items():
            if not hasattr(self._env, k):
                raise ValueError(
                    f"Trying to set {k}, but {k} not found in {type(self._env).__name__}."
                )
            env = eqx.tree_at(lambda env, _k=k: getattr(env, _k), env, value)
        return env.reset(key)

    def step(self, key, state, action, params: dict):  # pyright: ignore[reportIncompatibleMethodOverride]
        env = self._env
        for k, value in params.items():
            if not hasattr(self._env, k):
                raise ValueError(
                    f"Trying to set {k}, but {k} not found in {type(self._env).__name__}."
                )
            env = eqx.tree_at(lambda env, _k=k: getattr(env, _k), env, value)
        return env.step(key, state, action)


@overload
def _actions_per_dimension(space: Space, error: Literal[True]) -> list[int]: ...


@overload
def _actions_per_dimension(space: Space, error: Literal[False]) -> list[int] | None: ...


def _actions_per_dimension(space: Space, error: bool = True) -> list[int] | None:
    """Number of actions along each dimension of a (multi-)discrete space, else `None`.

    `Discrete(n)` has the single dimension `[n]`; `MultiDiscrete(nvec)` has one per entry of `nvec` [n, n, n].

    Raises an error if `error` is `True` and the space is not (multi-)discrete.
    """
    if hasattr(space, "n"):  # Discrete
        return [int(space.n)]  # type: ignore
    if hasattr(space, "nvec"):  # MultiDiscrete
        return [int(n) for n in np.atleast_1d(space.nvec)]  # type: ignore
    if error:
        raise ValueError(f"Space {space} is not (multi-)discrete.")
    return None


def _to_single_discrete_space(spaces):
    """Combines a PyTree of (multi-)discrete spaces to a single discrete space."""

    spaces = jax.tree.leaves(spaces)
    n_values = [math.prod(_actions_per_dimension(s, error=True)) for s in spaces]
    return Discrete(math.prod(n_values))


def _from_single_discrete_space(target_action_space: PyTree[Space], action: int):
    """Converts a single discrete action to a (multi-)discrete action space."""

    original_actions = []
    spaces, space_structure = jax.tree.flatten(target_action_space)
    for space in spaces:
        actions = []
        for n in _actions_per_dimension(space, error=True):
            actions.append(action % n)
            action = action // n
        # a `Discrete` leaf is a scalar; a `MultiDiscrete` stays as array
        original_actions.append(actions[0] if space.shape == () else jnp.array(actions))

    return jax.tree.unflatten(space_structure, original_actions)


def _to_single_discrete_mask(target_action_space: PyTree[Space], mask: PyTree[Array]):
    """Flattens `mask` to the single discrete action space"""
    n = _to_single_discrete_space(target_action_space).n
    actions = _from_single_discrete_space(target_action_space, jnp.arange(n))  # type: ignore

    def is_valid(space, leaf_mask, leaf_actions):
        nvec = _actions_per_dimension(space, error=True)
        leaf_mask = jnp.asarray(leaf_mask, dtype=bool)
        leaf_actions = jnp.atleast_2d(leaf_actions)  # (len(nvec), n)
        if leaf_mask.shape == tuple(nvec):
            return leaf_mask[tuple(leaf_actions)]
        if leaf_mask.shape == (len(nvec), max(nvec)):
            return jnp.take_along_axis(leaf_mask, leaf_actions, axis=1).all(axis=0)
        # JAX indexing would silently clip instead
        raise ValueError(f"Mask shape {leaf_mask.shape} does not fit {space}.")

    valid = jax.tree.map(is_valid, target_action_space, mask, actions)
    return jnp.stack(jax.tree.leaves(valid)).all(axis=0)


class FlattenActionSpaceWrapper(Wrapper):
    """Wrapper to convert (PyTrees of) (multi-)discrete action spaces to a single
    discrete action space. This grows the action space (significantly for large action spaces),
    but allows to use algorithms that only support discrete action spaces.

    First flattens each MultiDiscrete action space to a single discrete action space,
    then combines possibly remaining discrete action spaces to a single discrete action space.

    Action masks are flattened to match. A mask may cover every combination of actions
    (shape `nvec`, as in Jumanji), which also allows masking actions that depend on each
    other, or have one row per dimension.

    **Arguments:**

    - `_env`: Environment to wrap.
    """

    def __check_init__(self):
        _check_not_vectorized(self._env, self.__class__.__name__)
        n = max(space.n for space in jax.tree.leaves(self.action_space))  # per agent
        logger.info(f"Flattened action space {self._env.action_space} to {n} actions.")
        if n > 100_000:
            logger.warning(
                f"Flattened action space has {n} actions: the policy output and "
                "action mask grow with it, which may be too slow or not fit in memory."
            )

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        obs, env_state = self._env.reset(key)
        obs = self._flatten_masks(obs, _to_single_discrete_mask)
        return obs, env_state

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: int
    ) -> tuple[TimeStep, TEnvState]:
        # Converts the single discrete action back to the original PyTree of (multi-)discrete actions
        # (unless the action space did not change)
        if self.multi_agent:
            action = jym.tree.map_one_level(
                lambda sp, a: _from_single_discrete_space(sp, a),
                self.original_action_space,
                action,
            )
        elif not hasattr(self.original_action_space, "n"):
            action = _from_single_discrete_space(self.original_action_space, action)

        timestep, state = self._env.step(key, state, action)
        info = timestep.info
        if ORIGINAL_OBSERVATION_KEY in info:
            terminal = self._flatten_masks(
                info[ORIGINAL_OBSERVATION_KEY], _to_single_discrete_mask
            )
            info = {**info, ORIGINAL_OBSERVATION_KEY: terminal}
        obs = self._flatten_masks(timestep.observation, _to_single_discrete_mask)
        return timestep._replace(observation=obs, info=info), state

    def _flatten_masks(self, observation: PyTree, mask_fn):
        """Applies `mask_fn(action_space, mask)` to each agent's action mask."""

        def flatten(action_space, obs):
            if not isinstance(obs, AgentObservation) or obs.action_mask is None:
                return obs
            return obs.replace(action_mask=mask_fn(action_space, obs.action_mask))

        if self.multi_agent:
            return jym.tree.map_one_level(
                flatten, self.original_action_space, observation
            )
        return flatten(self.original_action_space, observation)

    @property
    def observation_space(self) -> Space | PyTree[Space]:
        def mask_space(action_space, _):
            n = _to_single_discrete_space(action_space).n
            return Box(False, True, (n,), bool)

        return self._flatten_masks(self._env.observation_space, mask_space)

    @property
    def action_space(self) -> Discrete:
        if self.multi_agent:
            return jym.tree.map_one_level(
                _to_single_discrete_space, self._env.action_space
            )

        return _to_single_discrete_space(self._env.action_space)

    @property
    def original_action_space(self) -> Space:
        """Return the original action space of the environment."""
        return self._env.action_space


def _stackable_groups(space_tree: PyTree[Space]) -> list[list[int]]:
    """We group action spaces into groups of homogeneous spaces, such that these
    can be stacked into a single `MultiDiscrete` space and ungrouped into
    the original space later.

    We cannot just flatten and unflatten, because we want to
    flatten -> group homogeneous -> stack in MultiDiscrete.
    So we need to keep track of the original indices of the groupings.
    """
    groups: list[list[int]] = []
    by_num_actions: dict[int, list[int]] = {}
    for index, space in enumerate(jax.tree.leaves(space_tree)):
        dimensions = _actions_per_dimension(space, error=False)
        if dimensions is None or len(set(dimensions)) != 1:  # cont or heterogeneous
            groups.append([index])
            continue
        group = by_num_actions.setdefault(dimensions[0], [])
        if not group:
            groups.append(group)  # first member
        group.append(index)
    return groups


def _stacks_anything(space_tree: PyTree[Space]) -> bool:
    """Checks if there are any groups in the action space that can be stacked.
    Else, we typically just ignore operations."""
    return any(len(group) > 1 for group in _stackable_groups(space_tree))


def _stack_action_space(space_tree: PyTree[Space]) -> PyTree[Space]:
    """Merge each group of `space_tree`'s leaves into a single `MultiDiscrete`."""
    spaces = jax.tree.leaves(space_tree)

    stacked = []
    for group in _stackable_groups(space_tree):
        members = [spaces[index] for index in group]
        if len(group) == 1:
            stacked.append(members[0])
            continue
        # lay every member's dimensions end to end in one `nvec`
        nvec = [n for s in members for n in _actions_per_dimension(s, error=True)]
        stacked.append(MultiDiscrete(nvec=np.array(nvec), dtype=members[0].dtype))

    return stacked[0] if len(stacked) == 1 else list(stacked)


def _stack_action_masks(space_tree: PyTree[Space], mask_tree: PyTree) -> PyTree[Array]:
    masks = jax.tree.leaves(mask_tree)

    stacked = []
    for group in _stackable_groups(space_tree):
        members = [masks[index] for index in group]
        if len(group) == 1:
            stacked.append(members[0])
            continue
        rows = [jnp.reshape(m, (-1, m.shape[-1])) for m in members]
        stacked.append(jnp.concatenate(rows, axis=0))

    return stacked[0] if len(stacked) == 1 else list(stacked)


def _stack_mask_spaces(space_tree: PyTree[Space], _=None) -> PyTree[Box]:
    """The action-mask *spaces* mirroring the stacked action space."""

    def mask_space(space):
        dimensions = _actions_per_dimension(space, error=False)
        # continuous will now also get a mask; but algorithms should just ignore it
        shape = (*space.shape, dimensions[0]) if dimensions else space.shape
        return Box(
            low=np.zeros(shape, dtype=bool),
            high=np.ones(shape, dtype=bool),
            shape=shape,
            dtype=bool,
        )

    return jax.tree.map(mask_space, _stack_action_space(space_tree))


def _unstack_action(space_tree: PyTree[Space], action) -> PyTree[Array]:
    """Split a stacked action back into the the original environment's action pytree."""
    spaces, structure = jax.tree.flatten(space_tree)
    groups = _stackable_groups(space_tree)
    # a single group was returned bare rather than in a list, so re-wrap it
    per_group = list(action) if len(groups) > 1 else [action]

    actions: list[Any] = [None] * len(spaces)
    for group, group_action in zip(groups, per_group):
        if len(group) == 1:
            actions[group[0]] = group_action
            continue
        offset = 0
        for index in group:
            space = spaces[index]
            if space.shape == ():  # Discrete
                chunk = group_action[..., offset]
                offset += 1
            else:  # MultiDiscrete
                size = space.shape[0]
                chunk = group_action[..., offset : offset + size]
                offset += size
            actions[index] = chunk.astype(space.dtype)

    return jax.tree.unflatten(structure, actions)


class StackActionSpaceWrapper(Wrapper):
    """Wrapper to stack homogeneous discrete action spaces into a single `MultiDiscrete`.

    As an example:
    ```python
    (Discrete(20), Discrete(20), Discrete(20))  # -> MultiDiscrete([20, 20, 20])
    (Discrete(10), Discrete(10), Discrete(10), Discrete(5)) -> [MultiDiscrete([10, 10, 10]), Discrete(5)]
    ```

    This may be useful because Jaxnasium algorithms will vmap homogenous MultiDiscrete spaces, while
    homogeneous Discrete spaces in a pytree are simply jax.tree.mapped over. Combining them into
    a single MultiDiscrete may then allow for more performance during runtime and compilation.
    Noteably, the environment could also define their action space as a single MultiDiscrete,
    but this wrapper allows for a more flexible definition of the action space, while preserving
    performance benefits.

    Continuous spaces are not stacked, and are passed through as a no-op.
    NOTE: continuous could be stacked as well, it is currently just not implemented.

    **Arguments:**

    - `_env`: Environment to wrap.
    """

    def _per_agent(self, fn: Callable, *trees):
        if self.multi_agent:
            return jym.tree.map_one_level(fn, *trees)
        return fn(*trees)

    def _replace_masks(self, observation, action_space, *, new_mask_fn: Callable):
        """Apply `new_mask(action_space, mask)` to every mask (where present)"""

        if not isinstance(observation, AgentObservation):
            return observation
        if observation.action_mask is None:
            return observation
        if not _stacks_anything(action_space):
            return observation
        return observation.replace(
            action_mask=new_mask_fn(action_space, observation.action_mask)
        )

    def __check_init__(self):
        _check_not_vectorized(self._env, self.__class__.__name__)
        stacks = self._per_agent(_stacks_anything, self._env.action_space)
        if not any(jax.tree.leaves(stacks)):
            logger.warning(
                f"{self.__class__.__name__} left the action space unchanged "
                f"({self._env.action_space}): no two of its leaves are discrete "
                "over the same number of actions. The wrapper is a no-op."
            )

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, Any]:
        obs, env_state = self._env.reset(key)
        replace_mask_fn = partial(self._replace_masks, new_mask_fn=_stack_action_masks)
        obs = self._per_agent(replace_mask_fn, obs, self._env.action_space)
        return obs, env_state

    def step(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[Real[Array, "..."]]
    ) -> tuple[TimeStep, TEnvState]:
        def restore(action_space, agent_action):
            if not _stacks_anything(action_space):
                return agent_action  # unchanged space -> unchanged action
            return _unstack_action(action_space, agent_action)

        action = self._per_agent(restore, self.original_action_space, action)
        timestep, env_state = self._env.step(key, state, action)
        replace_mask_fn = partial(self._replace_masks, new_mask_fn=_stack_action_masks)
        observation = self._per_agent(
            replace_mask_fn, timestep.observation, self._env.action_space
        )
        return timestep._replace(observation=observation), env_state

    @property
    def action_space(self) -> Space | PyTree[Space]:
        def stack(action_space):
            if not _stacks_anything(action_space):
                return action_space  # No changes
            return _stack_action_space(action_space)

        return self._per_agent(stack, self._env.action_space)

    @property
    def observation_space(self) -> Space | PyTree[Space]:
        # Have to adjust the mask if present for every agent:
        replace_mask_fn = partial(self._replace_masks, new_mask_fn=_stack_mask_spaces)
        return self._per_agent(
            replace_mask_fn, self._env.observation_space, self._env.action_space
        )

    @property
    def original_action_space(self) -> Space | PyTree[Space]:
        """Return the original action space of the environment."""
        return self._env.action_space


class FrameStackState(eqx.Module, Generic[TEnvState]):
    env_state: TEnvState
    frames: PyTree[Array]  # per observation leaf: (num_frames, *shape), oldest first

    @classmethod
    def full_like(
        cls, env_state: TEnvState, obs: PyTree[Array], num_frames: int
    ) -> "FrameStackState[TEnvState]":
        """A stack with every frame set to `obs`, used at the start of an episode."""
        frames = jax.tree.map(
            lambda x: jnp.repeat(jnp.asarray(x)[None], num_frames, axis=0), obs
        )
        return cls(env_state, frames)

    def push(
        self, env_state: TEnvState, obs: PyTree[Array]
    ) -> "FrameStackState[TEnvState]":
        """The stack with its oldest frame dropped and `obs` appended."""
        frames = jax.tree.map(
            lambda stack, x: jnp.concatenate([stack[1:], jnp.asarray(x)[None]]),
            self.frames,
            obs,
        )
        return FrameStackState(env_state, frames)


def _stack_space(space: Space, num_frames: int) -> Space:
    """The obs_space of `num_frames` stacked observations from `space`."""
    k = num_frames
    if isinstance(space, Box):

        def stack_bound(bound):
            if np.ndim(bound) == 0:  # a scalar bound already covers every frame
                return bound
            return np.broadcast_to(bound, (k, *space.shape)).copy()

        return Box(
            low=stack_bound(space.low),
            high=stack_bound(space.high),
            shape=(k, *space.shape),
            dtype=space.dtype,
        )
    if isinstance(space, Discrete):
        return MultiDiscrete(nvec=np.full(k, space.n), dtype=space.dtype)
    if isinstance(space, MultiDiscrete):
        nvec = np.broadcast_to(np.asarray(space.nvec), (k, *space.shape)).copy()
        stacked = MultiDiscrete(nvec=nvec, dtype=space.dtype)
        stacked.shape = (k, *space.shape)  # MultiDiscrete infers a 1D shape
        return stacked
    raise NotImplementedError(
        f"FrameStackWrapper cannot stack observation space {type(space).__name__}"
    )


class FrameStackWrapper(Wrapper):
    """Stack the last `num_frames` observations along a new leading axis, like
    `gymnasium.wrappers.FrameStackObservation`.

    Each observation leaf of shape `shape` becomes `(num_frames, *shape)`, ordered from
    oldest to newest, so `obs[-1]` is always the current frame. At the start of an
    episode the stack is filled by repeating the first frame. Action masks are not
    stacked, as they only apply to the current step.

    The wrapped environment resets itself, so episode boundaries are detected from
    `terminated`/`truncated` and the stack is refilled there. The terminal observation
    in `info` is stacked as well, so bootstrapping on truncation sees the full stack.

    Apply this before vectorization (`VecEnvWrapper`); the algorithms add that themselves.
    For the frames as channels instead, use `FrameStackConcatWrapper`.

    **Arguments:**

    - `_env`: Environment to wrap.
    - `num_frames`: Number of frames to stack. Default is 4.
    """

    num_frames: int = eqx.field(static=True, default=4)

    def __check_init__(self):
        if self.num_frames < 1:
            raise ValueError(f"num_frames must be at least 1, got {self.num_frames}")
        _check_not_vectorized(self._env, self.__class__.__name__)

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, FrameStackState]:
        obs, env_state = self._env.reset(key)
        obs, masks = partition_obs_and_masks(obs, self._env.multi_agent)
        state = FrameStackState.full_like(env_state, obs, self.num_frames)
        return eqx.combine(state.frames, masks), state

    def step(
        self,
        key: PRNGKeyArray,
        state: FrameStackState,
        action: PyTree[int | float | Array],
    ) -> tuple[TimeStep, FrameStackState]:
        timestep, env_state = self._env.step(key, state.env_state, action)
        multi_agent = self._env.multi_agent

        # We need to "recatch" the done here so that we can (if done) return a stack
        # of the first obs again, rather than pushing a new obs on the stack.
        done = jax.tree.map(jnp.logical_or, timestep.terminated, timestep.truncated)
        done = reduce(jnp.logical_and, jax.tree.leaves(done))
        obs, masks = partition_obs_and_masks(timestep.observation, multi_agent)
        frames = jax.lax.cond(
            done,
            lambda: FrameStackState.full_like(env_state, obs, self.num_frames).frames,
            lambda: state.push(env_state, obs).frames,
        )
        new_state = FrameStackState(env_state, frames)

        # The terminal observation completes the previous stack.
        info = timestep.info
        if ORIGINAL_OBSERVATION_KEY in info:
            terminal, terminal_masks = partition_obs_and_masks(
                info[ORIGINAL_OBSERVATION_KEY], multi_agent
            )
            terminal = state.push(env_state, terminal).frames
            info = {
                **info,
                ORIGINAL_OBSERVATION_KEY: eqx.combine(terminal, terminal_masks),
            }

        timestep = timestep._replace(
            observation=eqx.combine(new_state.frames, masks), info=info
        )
        return timestep, new_state

    @property
    def observation_space(self) -> Space | PyTree[Space]:
        space, masks = partition_obs_and_masks(
            self._env.observation_space, self._env.multi_agent
        )
        stacked = jax.tree.map(
            lambda s: _stack_space(s, self.num_frames), space, is_leaf=_is_space
        )
        return eqx.combine(stacked, masks)


def _concat_frames(x):
    if x.ndim <= 1:
        return x
    axes = (*range(1, x.ndim - 1), 0, x.ndim - 1)
    return x.transpose(axes).reshape(*x.shape[1:-1], -1)


def _concat_frames_space(space: Space) -> Space:
    if isinstance(space, Box):
        low, high = (
            _concat_frames(np.broadcast_to(b, space.shape))
            for b in (space.low, space.high)
        )
        return Box(low=low, high=high, shape=low.shape, dtype=space.dtype)
    nvec = _concat_frames(
        np.asarray(space.nvec)  # type: ignore
    )  # stacked Discrete/MultiDiscrete -> MultiDiscrete
    concatenated = MultiDiscrete(nvec=nvec, dtype=space.dtype)
    concatenated.shape = nvec.shape
    return concatenated


class FrameStackConcatWrapper(TransformObservationWrapper):
    """`FrameStackWrapper`, with the frames concatenated along the last axis of each
    observation: a leaf of shape `shape` becomes `(*shape[:-1], num_frames * shape[-1])`,
    oldest frame first.

    E.g. an image `(H, W, C)` becomes `(H, W, num_frames * C)` (the frames as channels).
    Scalar observations become `(num_frames,)`, as with `FrameStackWrapper`.

    **Arguments:**

    - `env`: Environment to wrap.
    - `num_frames`: Number of frames to stack. Default is 4.
    """

    def __init__(self, env: Environment, num_frames: int = 4):
        self._env = FrameStackWrapper(env, num_frames=num_frames)
        self.func = _concat_frames
        self.observation_space_fn = _concat_frames_space
