import functools
import typing
from abc import abstractmethod
from typing import Any, Generic, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree, PyTreeDef, Real
from typing_extensions import TypeVar

from ._spaces import Space
from ._types import TimeStep

ORIGINAL_OBSERVATION_KEY = "_TERMINAL_OBSERVATION"

Observation: TypeAlias = PyTree[Any]
TEnvState = TypeVar("TEnvState", default=Any)


@functools.cache
def _bound_to(cls: type, param: typing.TypeVar) -> Any:
    """What `param` is bound to in `cls`: a type, a TypeVar of `cls` itself if still unbound,
    or `None` if `cls` does not derive from the class declaring `param`.

    In short: the type that cls, directly or through its parent classes, passes for the type parameter param.
    """
    for base in cls.__dict__.get("__orig_bases__", cls.__bases__):
        origin = typing.get_origin(base) or base
        if origin is Generic:
            if param in typing.get_args(base):
                return param  # `cls` declares `param`
        elif isinstance(origin, type) and (t := _bound_to(origin, param)) is not None:
            params = getattr(origin, "__parameters__", ())
            return dict(zip(params, typing.get_args(base))).get(t, t)
    return None


class EnvState(eqx.Module):
    """A simple container for the state of an environment.
    Defined as an Equinox Module (a PyTree registered dataclass) with a helper method for replacing fields.

    It is not required to use this class for the state of an environment."""

    def _replace(self, **updates):
        keys, values = zip(*updates.items())
        return eqx.tree_at(
            lambda module: [module.__dict__[key] for key in keys], self, values
        )


class Environment(eqx.Module, Generic[TEnvState]):
    """
    Base environment class for JAX-compatible environments. Create your environment by subclassing this.

    `step` and `reset` should typically not be overridden, as they merely handle the
    auto-reset logic. Instead, the environment-specific logic should be implemented in the
    `step_env` and `reset_env` methods.

    """

    @property
    def state_type(self) -> type[TEnvState]:
        """Optional property for accessing the class of the environment state, if set through the type parameter of this environment.
        That is, the environment (or one of its parent classes) declares its state type via `class Env(Environment[MyState])`,
        or through the default of a TypeVar. If this is not the case, this raises a `TypeError`.

        Generally not required, but possibly usefull when an environment needs and extensible state.
        """
        # grab the class of the TEnvState of this environment:
        state_type = _bound_to(type(self), TEnvState)

        if isinstance(state_type, typing.TypeVar):  # Unbound: use default or its bound
            # `has_default` is absent for `typing.TypeVar` before 3.13
            has_default = getattr(state_type, "has_default", None)
            if has_default is not None and has_default():
                state_type = state_type.__default__
            else:
                state_type = state_type.__bound__
        if state_type is Any or not isinstance(state_type, type):
            raise TypeError(
                f"Attempted to acces `state_type`, but {type(self).__name__} does not bind a"
                " concrete state type (resolved to {state_type!r})."
                " (Declare it via `class MyEnv(jym.Environment[MyState])`."
            )
        return state_type

    def step(
        self,
        key: PRNGKeyArray,
        state: TEnvState,
        action: PyTree[Real[Array, "..."]],
    ) -> tuple[TimeStep, TEnvState]:
        """
        Steps the environment forward with the given action and performs auto-reset when necessary.
        Additionally, this function inserts the original observation (before auto-resetting) in
        the info dictionary to bootstrap correctly on truncated episodes (`info={"_TERMINAL_OBSERVATION": obs, ...}`)

        This function should typically not be overridden. Instead, the environment-specific logic
        should be implemented in the `step_env` method.

        Returns a TimeStep object (observation, reward, terminated, truncated, info) and the new state.

        **Arguments:**

        - `key`: JAX PRNG key.
        - `state`: Current state of the environment.
        - `action`: Action to take in the environment.
        """

        step_key, reset_key = jax.random.split(key)
        timestep_step, state_step = self.step_env(step_key, state, action)
        timestep, state = self.auto_reset(reset_key, timestep_step, state_step)
        return timestep, state

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        """
        Resets the environment to an initial state and returns the initial observation.
        Environment-specific logic is defined in the `reset_env` method. Typically, this function
        should not be overridden.

        Returns the initial observation and the initial state of the environment.

        **Arguments:**

        - `key`: JAX PRNG key.
        """
        obs, state = self.reset_env(key)
        return obs, state

    @abstractmethod
    def step_env(
        self, key: PRNGKeyArray, state: TEnvState, action: PyTree[Real[Array, "..."]]
    ) -> tuple[TimeStep, TEnvState]:
        """
        Defines the environment-specific step logic. I.e. here the state of the environment is updated
        according to the transition function.

        Returns a [`TimeStep`](#timestep) object (observation, reward, terminated, truncated, info) and the new state.

        **Arguments:**

        - `key`: JAX PRNG key.
        - `state`: Current state of the environment.
        - `action`: Action to take in the environment.
        """

    @abstractmethod
    def reset_env(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        """
        Defines the environment-specific reset logic.

        Returns the initial observation and the initial state of the environment.

        **Arguments:**

        - `key`: JAX PRNG key.
        """

    @property
    @abstractmethod
    def action_space(self) -> Space | PyTree[Space]:
        """
        Defines the space of valid actions for the environment.
        For multi-agent environments, this should be a PyTree of spaces.
        See [`jaxnasium.spaces`](Spaces.md) for more information on how to define (composite) action spaces.
        """

    @property
    @abstractmethod
    def observation_space(self) -> Space | PyTree[Space]:
        """
        Defines the space of possible observations from the environment.
        For multi-agent environments, this should be a PyTree of spaces.
        See [`jaxnasium.spaces`](Spaces.md) for more information on how to define (composite) observation spaces.
        """

    def auto_reset(
        self, key: PRNGKeyArray, timestep_step: TimeStep, state_step: TEnvState
    ) -> tuple[TimeStep, TEnvState]:
        """
        Auto-resets the environment when the episode is terminated or truncated.

        Given a step timestep and state, this function will auto-reset the environment
        and return the new timestep and state when the episode is terminated or truncated.
        Inserts the original observation in info to bootstrap correctly on truncated episodes.

        **Arguments:**

        - `key`: JAX PRNG key.
        - `timestep_step`: The timestep returned by the `step_env` method.
        - `state_step`: The state returned by the `step_env` method.

        **Returns:**
        A tuple of the new timestep and state with the state and observation reset to a new
        initial state and observation when the episode is terminated or truncated.
        The original observation is inserted in info to bootstrap correctly on truncated episodes.
        """

        obs_step, reward, terminated, truncated, info = timestep_step

        assert jax.tree.structure(terminated) == jax.tree.structure(truncated)
        done = jax.tree.map(jnp.logical_or, terminated, truncated)
        done = jnp.all(jnp.array(jax.tree.leaves(done)))  # jax.tree.all does not work
        obs_reset, state_reset = self.reset(key)

        # Replace state and obs based on done
        state = jax.tree.map(
            lambda x, y: jax.lax.select(done, x, y), state_reset, state_step
        )
        obs = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), obs_reset, obs_step)

        info = {**info, ORIGINAL_OBSERVATION_KEY: obs_step}

        return TimeStep(obs, reward, terminated, truncated, info), state

    def sample_action(self, key: PRNGKeyArray) -> PyTree[Real[Array, "..."]]:
        """
        Convenience method to sample a random action from the environment's action space.
        While one could use `self.action_space.sample(key)`, this method additionally works on composite action spaces.
        """
        structure = jax.tree.structure(self.action_space)
        keys = jax.random.split(key, structure.num_leaves)
        keys = jax.tree.unflatten(structure, keys)
        return jax.tree.map(lambda space, k: space.sample(k), self.action_space, keys)

    def sample_observation(self, key: PRNGKeyArray) -> Observation:
        """
        Convenience method to sample a random observation from the environment's observation space.
        While one could use `self.observation_space.sample(key)`, this method additionally works
        on composite observation spaces.
        """
        structure = jax.tree.structure(self.observation_space)
        keys = jax.random.split(key, structure.num_leaves)
        keys = jax.tree.unflatten(structure, keys)
        return jax.tree.map(
            lambda space, k: space.sample(k), self.observation_space, keys
        )

    @property
    def multi_agent(self) -> bool:
        """Indicates if the environment is a multi-agent environment.

        Infers this via the `_multi_agent` property. If not set, assumes single-agent.
        """
        if hasattr(self, "_multi_agent"):
            return self._multi_agent  # type: ignore
        return False

    @property
    def agent_structure(self) -> PyTreeDef:  # pyright: ignore[reportInvalidTypeForm]
        """
        Returns the structure of the agent space. In single-agent environments this is
        simply a PyTreeDef(*).
        However, for multi-agent environments this is a PyTreeDef((*, x num_agents)).
        """
        if not self.multi_agent:
            return jax.tree.structure(0)
        _, agent_structure = eqx.tree_flatten_one_level(self.action_space)
        return agent_structure
