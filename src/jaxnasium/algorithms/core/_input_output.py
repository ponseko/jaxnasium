import logging
import math
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Self

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray, PyTree

import jaxnasium as jym

from ..architectures import AdaptiveCNN, Identity
from ..types import (
    ContinuousSpaceLike,
    DiscreteSpaceLike,
    Network,
    SpaceLike,
)
from ._distributions import TanhNormal, make_independent

logger = logging.getLogger(__name__)


def _is_space_discrete(space: SpaceLike) -> bool:
    return hasattr(space, "n") or hasattr(space, "nvec")


def _is_space_continuous(space: SpaceLike) -> bool:
    return hasattr(space, "low") and hasattr(space, "high")


def _is_callable_module(x: Any) -> bool:
    """Check if x is a callable eqx.Module."""
    return isinstance(x, eqx.Module) and callable(x)


def _is_distribution(x: Any) -> bool:
    return isinstance(x, distrax.Distribution)


def _is_distribution_tree(x: Any) -> bool:
    """Return True if `x` is a non-empty composite PyTree of `distrax.Distribution`s."""
    if _is_distribution(x):
        return False
    leaves = jax.tree.leaves(x, is_leaf=_is_distribution)
    return bool(leaves) and all(_is_distribution(d) for d in leaves)


def _is_spec_leaf(x: Any) -> bool:
    return x is None or callable(x)


def _apply_action_mask(logits: Array, action_mask: Array) -> Array:
    """Mask out invalid actions by setting their logits/values to -1e9.

    NOTE: This requires a (multi-)discrete output space.
    NOTE: The mask is assumed to be a PyTree of the same structure as the
        output space.
    """
    try:
        BIG_NEGATIVE = -1e9
        return jax.tree.map(
            lambda a, mask: jnp.where(jnp.asarray(mask, bool), a, BIG_NEGATIVE),
            logits,
            action_mask,
        )
    except Exception as e:
        raise ValueError(
            f"Failed to apply action mask: {e}. "
            f"logits={jax.tree.map(jnp.shape, logits)}, "
            f"action_mask={jax.tree.map(jnp.shape, action_mask)}."
        ) from e


def _obs_space_to_input_shape(space: SpaceLike) -> int | tuple[int, ...]:
    """`int` for 0D/1D spaces, else the full shape."""
    if space.shape == ():
        return 1
    if len(space.shape) == 1:
        return int(space.shape[0])
    return space.shape


def _discrete_space_to_output_shape(space: DiscreteSpaceLike) -> tuple[int, ...]:
    """Return `(*space.shape, n)` for a homogeneous discrete space."""
    num_outputs = getattr(space, "n", getattr(space, "nvec", None))
    if num_outputs is None:
        raise ValueError(f"Unsupported discrete output space: {space}")
    num_outputs = np.atleast_1d(num_outputs).tolist()
    if len(set(num_outputs)) != 1:
        raise ValueError(
            "Only homogeneous multi-dimensional discrete spaces are supported in a single head "
            f"(got nvec={num_outputs}). Use a composite dict of Discrete spaces, "
            "`jym.FlattenActionSpaceWrapper`, or pass your own head via `spec`."
        )
    return (*space.shape, num_outputs[0])


def default_obs_encoder(
    in_shape: int | tuple[int, ...],
    *,
    key: PRNGKeyArray,
    architecture_1d: Callable[..., Network] = Identity,
    architecture_2d: Callable[..., Network] = AdaptiveCNN,
) -> Network:
    """Default observation encoder:
    `int` (0D/1D) -> `architecture_1d`, `(H, W, C)` -> `architecture_2d`."""
    if isinstance(in_shape, int):
        return architecture_1d(in_shape, key=key)
    if len(in_shape) == 3:
        return architecture_2d(in_shape, key=key)
    raise ValueError(
        f"The default encoder needs 1D or (H, W, C) observations, got {in_shape}. "
        "Add a channel axis, use `FlattenObservationWrapper`, or pass your own encoder."
    )


class PyTreeObsSpaceNetwork(eqx.Module):
    """Builds a separate observation network for each observation space and encodes it into a 1D feature vector.

    During a forward call this network simply returns a jax.tree.map over all observation spaces
    and concatenates the outputs of all observation networks as a single 1d vector.

    **Arguments:**
    - `obs_space`: The observation space(s) to build networks for.
    - `key`: A PRNG key for reproducibility.
    - `network_spec`: can be a single architecture/function `(in_shape, *, key) -> Network`
        (e.g. `default_obs_encoder`, `MLP`, `MLP.with_params(...)`) or a pytree
        matching/prefixing `obs_space` (e.g. `{"img": CNN, "vec": MLP, "other": MyCustomNetwork}`).
    """

    networks: PyTree[Network]
    out_features: int = eqx.field(static=True)

    def __init__(
        self,
        obs_space: PyTree[SpaceLike],
        *,
        key: PRNGKeyArray,
        network_spec: PyTree[Callable[..., Network]] = default_obs_encoder,
    ):
        specs = jax.tree.broadcast(network_spec, obs_space, is_leaf=_is_spec_leaf)
        keys = jym.tree.split_key_like(key, obs_space)
        self.networks = jax.tree.map(
            lambda sp, fn, k: fn(_obs_space_to_input_shape(sp), key=k),
            obs_space,
            specs,
            keys,
        )

        dummy_obs = jax.tree.map(lambda o: jnp.zeros(o.shape), obs_space)
        self.out_features = eqx.filter_eval_shape(self, dummy_obs).shape[0]

    def __call__(self, x, *, key: PRNGKeyArray | None = None) -> Array:
        x = jax.tree.map(lambda v: jnp.asarray(v, dtype=jnp.float32), x)
        keys = jym.tree.split_key_like(key, self.networks, is_leaf=_is_callable_module)
        outputs = jax.tree.map(
            lambda net, v, k: net(v, key=k),
            self.networks,
            x,
            keys,
            is_leaf=_is_callable_module,
        )
        return jym.tree.ravel(outputs)  # flatten to 1D vector

    @classmethod
    def with_params(
        cls,
        *,
        network_spec: PyTree[Callable[..., Network]] = default_obs_encoder,
    ) -> Callable[..., Self]:
        return eqx.Partial(cls, network_spec=network_spec)


class CategoricalHead(eqx.Module):
    """Latent to an independent `distrax.Categorical` over a Discrete or homogeneous MultiDiscrete space."""

    layer: Network
    output_space: DiscreteSpaceLike = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        output_space: DiscreteSpaceLike,
        *,
        key: PRNGKeyArray,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ):
        self.output_space = output_space
        num_logits = math.prod(_discrete_space_to_output_shape(output_space))
        self.layer = layer_type(in_features, num_logits, key=key)

    def __call__(self, x, action_mask=None, *, key: PRNGKeyArray | None = None):
        logits_shape = _discrete_space_to_output_shape(self.output_space)
        logits = self.layer(x, key=key).reshape(logits_shape)  # reshape MultiDiscrete
        if action_mask is not None:
            logits = _apply_action_mask(logits, action_mask)
        return make_independent(
            distrax.Categorical(logits=logits, dtype=self.output_space.dtype)
        )

    @classmethod
    def with_params(
        cls,
        *,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ) -> Callable[..., Self]:
        return eqx.Partial(cls, layer_type=layer_type)


class _ConstantLogStd(eqx.Module):
    """State-independent free `log_std` parameter."""

    log_std: Array

    def __call__(self, x=None, *, key: PRNGKeyArray | None = None) -> Array:
        return self.log_std


class _GaussianHead(eqx.Module):
    """Base for Gaussian-family policy heads over a `Box` space.

    **Arguments:**
    - `in_features`: The number of input features to the layer.
    - `output_space`: The output space to build the layer for.
    - `key`: A PRNG key.
    - `state_dependent_std`: Whether to use a state-dependent `log_std` head or a free parameter.
        If True, `log_std` comes from a layer and is bounded to
        `[log_std_min, log_std_max]` with tanh (as usual for SAC). If False, it is a free,
        state-independent parameter starting at `log_std_init` (as usual for PPO).
    - `log_std_min`, `log_std_max`: Bounds of the state-dependent `log_std` only.
    - `log_std_init`: The initial value for the free `log_std` parameter (only used when state_dependent_std is disabled).
    - `layer_type`: The layer type to use for the `mean` and `log_std` heads.
    """

    mean: Network
    log_std: Network
    output_space: ContinuousSpaceLike = eqx.field(static=True)
    log_std_min: float = eqx.field(static=True)
    log_std_max: float = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        output_space: ContinuousSpaceLike,
        *,
        key: PRNGKeyArray,
        state_dependent_std: bool = True,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        log_std_init: float = 0.0,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ):
        self.output_space = output_space
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        num_dims = math.prod(output_space.shape)
        mean_key, log_std_key = jax.random.split(key)
        self.mean = layer_type(in_features, num_dims, key=mean_key)
        if state_dependent_std:
            self.log_std = layer_type(in_features, num_dims, key=log_std_key)
        else:
            self.log_std = _ConstantLogStd(jnp.full(output_space.shape, log_std_init))

    @abstractmethod
    def _distribution(self, mean: Array, std: Array) -> distrax.Distribution: ...

    def __call__(self, x, action_mask=None, *, key: PRNGKeyArray | None = None):
        if action_mask is not None:
            logger.debug("Action mask provided for continuous space, ignoring.")
        mean_key, log_std_key = (None,) * 2 if key is None else jax.random.split(key, 2)
        mean = self.mean(x, key=mean_key).reshape(self.output_space.shape)
        log_std = self.log_std(x, key=log_std_key).reshape(self.output_space.shape)
        if not isinstance(self.log_std, _ConstantLogStd):
            log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
                jnp.tanh(log_std) + 1.0
            )  # tanh squash to [log_std_min, log_std_max]
        return self._distribution(mean, jnp.exp(log_std))


class NormalHead(_GaussianHead):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("state_dependent_std", False)
        super().__init__(*args, **kwargs)

    def _distribution(self, mean: Array, std: Array) -> distrax.Distribution:
        # Essentially a distrax.MultivariateNormalDiag, but via `distrax.Independent(Normal)`
        # so that `Box` shape (scalar, (n,), (n, m), ...) becomes the event shape without reshaping
        # and consistently with other heads
        return make_independent(distrax.Normal(mean, std))

    @classmethod
    def with_params(
        cls,
        *,
        state_dependent_std: bool = False,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        log_std_init: float = 0.0,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ) -> Callable[..., Self]:
        return eqx.Partial(
            cls,
            state_dependent_std=state_dependent_std,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            log_std_init=log_std_init,
            layer_type=layer_type,
        )


class TanhNormalHead(_GaussianHead):
    def __init__(self, in_features: int, output_space: ContinuousSpaceLike, **kwargs):
        low, high = output_space.low, output_space.high
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            raise ValueError(f"{type(self).__name__} requires a bounded Box space.")
        super().__init__(in_features, output_space, **kwargs)

    def _distribution(self, mean: Array, std: Array) -> distrax.Distribution:
        low, high = self.output_space.low, self.output_space.high
        dist = TanhNormal(mean, std, shift=(high + low) / 2.0, scale=(high - low) / 2.0)
        return make_independent(dist)

    @classmethod
    def with_params(
        cls,
        *,
        state_dependent_std: bool = True,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        log_std_init: float = 0.0,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ) -> Callable[..., Self]:
        return eqx.Partial(
            cls,
            state_dependent_std=state_dependent_std,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            log_std_init=log_std_init,
            layer_type=layer_type,
        )


class TanhDeterministicHead(TanhNormalHead):
    """`TanhNormalHead`'s mode as a `distrax.Deterministic` (e.g. for DDPG/TD3); the std is unused."""

    def __init__(self, *args, **kwargs):
        kwargs["state_dependent_std"] = False  # the std is unused
        super().__init__(*args, **kwargs)

    def _distribution(self, mean: Array, std: Array) -> distrax.Distribution:
        mode = super()._distribution(mean, std).mode()
        return make_independent(distrax.Deterministic(mode))


class QHead(eqx.Module):
    """Latent -> raw values (no distribution)

    - discrete: one value per action, i.e. `Q(s, .)`:`(*space.shape, n)`
    - continuous: a single scalar `Q(s, a)`, which requires the action as input."""

    layer: Network
    out_shape: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        output_space: SpaceLike,
        *,
        key: PRNGKeyArray,
        layer_type: Callable[..., Network] = eqx.nn.Linear,
    ):
        if _is_space_discrete(output_space):
            self.out_shape = _discrete_space_to_output_shape(output_space)  # type: ignore[arg-type]
        elif _is_space_continuous(output_space):
            self.out_shape = ()  # scalar Q(s, a)
        else:
            raise ValueError(f"Unsupported output space: {output_space}")
        self.layer = layer_type(in_features, math.prod(self.out_shape), key=key)

    def __call__(self, x, action_mask=None, *, key: PRNGKeyArray | None = None):
        out = self.layer(x, key=key).reshape(self.out_shape)
        if action_mask is not None and self.out_shape != ():
            out = _apply_action_mask(out, action_mask)
        return out

    @classmethod
    def with_params(
        cls, *, layer_type: Callable[..., Network] = eqx.nn.Linear
    ) -> Callable[..., Self]:
        return eqx.Partial(cls, layer_type=layer_type)


def default_action_head(
    in_features: int,
    space: SpaceLike,
    *,
    key: PRNGKeyArray,
    discrete: Callable[..., Network] = CategoricalHead,
    continuous: Callable[..., Network] = NormalHead,
) -> Network:
    """Default policy head: Discrete -> `discrete`, Box -> `continuous`."""
    if _is_space_discrete(space):
        return discrete(in_features, space, key=key)
    if _is_space_continuous(space):
        return continuous(in_features, space, key=key)
    raise ValueError(f"Unsupported output space: {space}")


class PyTreeOutputNetwork(eqx.Module):
    """Output network producing an output head per output-space leaf.

    During a forward call this maps over all output spaces. When every head of a composite
    spaces returns a distribution, the tree of distributions is wrapped in a `distrax.Joint`.
    As such, actions of different leaves are assumed to be independent.

    `network_spec` can be a single head/function `(in_features, space, *, key) -> Network`
    (e.g. `default_action_head`, `QHead`, `TanhNormalHead.with_params(...)`) or a
    pytree matching/prefixing `output_space`.
    """

    heads: PyTree[Network]

    def __init__(
        self,
        in_features: int,
        output_space: PyTree[SpaceLike],
        *,
        key: PRNGKeyArray,
        network_spec: PyTree[Callable[..., Network]] = default_action_head,
    ):
        specs = jax.tree.broadcast(network_spec, output_space, is_leaf=_is_spec_leaf)
        keys = jym.tree.split_key_like(key, output_space)
        self.heads = jax.tree.map(
            lambda sp, fn, k: fn(in_features, sp, key=k), output_space, specs, keys
        )

    def __call__(self, x, action_mask=None, *, key: PRNGKeyArray | None = None):
        if action_mask is None:
            action_mask = jax.tree.map(
                lambda _: None, self.heads, is_leaf=_is_callable_module
            )
        keys = jym.tree.split_key_like(key, self.heads, is_leaf=_is_callable_module)
        out = jax.tree.map(
            lambda head, mask, k: head(x, action_mask=mask, key=k),
            self.heads,
            action_mask,
            keys,
            is_leaf=_is_callable_module,
        )

        if _is_distribution_tree(out):
            return distrax.Joint(out)
        return out

    @classmethod
    def with_params(
        cls, *, network_spec: PyTree[Callable[..., Network]] = default_action_head
    ) -> Callable[..., Self]:
        return eqx.Partial(cls, network_spec=network_spec)
