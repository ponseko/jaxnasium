from typing import Literal

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from jaxnasium.tree._tree import tree_batch_mean, tree_batch_sum


class QValue(eqx.Module):
    """Q-values of a (composite) action space: one value `Q(s, a)` per joint action,
    combined from the components by `reduction` (`"mean"`, `"sum"`, or `None` (dont reduce)).
    Essentially the value-based counterpart of `distrax.Joint`.

    `gather(a)`, `max()` and `expect(π)` collapse the action axis in these ways:
    (i) at a given action,  ii) under greedy policy, iii) under a given (stochastic) policy, and return the reduced value.
    `argmax()` returns the joint action (a pytree like the action space). Since components
    are independent, the joint argmax is the per-component argmax (`max() == gather(argmax())`).

    `max` and `argmax` take an optional action `mask` for the cases when the network
    does not already mask the Q-values.

    Methods act on a single sample; `vmap` them for a batch:
        e.g. `jax.vmap(QValue.max)(QValue(batched_values))`.
    """

    values: PyTree[Array]
    reduction: Literal["mean", "sum"] | None = eqx.field(static=True, default="mean")

    def __check_init__(self):
        if self.reduction not in ("mean", "sum", None):
            raise ValueError(
                f"Expected reduction in ('mean', 'sum', None), got {self.reduction!r}."
            )

    def gather(self, actions: PyTree[Array]) -> PyTree[Array]:
        """`Q(s, a)`: per component the Q-value of `actions`, combined via `self.reduction`."""

        def leaf(q, a):
            if jnp.ndim(q) == 0:  # Box: already Q(s, a) for the input action
                return q
            return jnp.take_along_axis(q, jnp.expand_dims(a, -1), axis=-1).squeeze(-1)

        return self._combine(jax.tree.map(leaf, self.values, actions))

    def max(self, *, mask: PyTree[Array] | None = None) -> PyTree[Array]:
        """`max_a Q(s, a)`: per component the best action's Q-value, combined via `self.reduction`."""
        return self._combine(self._reduce_action_axis(lambda q: q.max(-1), mask))

    def argmax(self, *, mask: PyTree[Array] | None = None) -> PyTree[Array]:
        """`argmax_a Q(s, a)`: the best (joint) action, per component."""
        return self._reduce_action_axis(lambda q: q.argmax(-1), mask)

    def expect(self, action_dist: distrax.Distribution) -> PyTree[Array]:
        """per component the Q-values weighted by the probabilities of
        `action_dist`, and combined via combined via `self.reduction`.
        Continuous (`Box`) components are already `Q(s, a)` and pass through as a no-op.
        """
        dists = action_dist
        if isinstance(action_dist, distrax.Joint):
            dists = action_dist.distributions

        def leaf(q, dist):
            if jnp.ndim(q) == 0:  # Box: already Q(s, a) for the sampled action
                return q
            dist = getattr(dist, "distribution", dist)  # Independent (MultiDiscrete)
            # Else is Categorial:
            return (dist.probs * q).sum(-1)

        return self._combine(jax.tree.map(leaf, self.values, dists))

    def _combine(self, values: PyTree[Array]) -> PyTree[Array]:
        if self.reduction is None:
            return values
        reduce = tree_batch_sum if self.reduction == "sum" else tree_batch_mean
        return reduce(values, batch_axes=())

    def _reduce_action_axis(self, fn, mask: PyTree[Array] | None) -> PyTree[Array]:
        values = self.values
        if any(jnp.ndim(q) == 0 for q in jax.tree.leaves(values)):
            raise ValueError(
                "A `Box` component has no action axis, so we cannot max or argmax."
            )
        if mask is not None:
            values = jax.tree.map(_apply_mask, values, mask)
        return jax.tree.map(fn, values)


def _apply_mask(q: Array, mask: Array) -> Array:
    # When all actions masked (e.g. terminal state):
    # ignore the mask, so `(1 - done) * max_q` isn't NaN.
    mask = jnp.where(mask.any(-1, keepdims=True), mask, True)
    return jnp.where(mask, q, -jnp.inf)
