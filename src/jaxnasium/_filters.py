from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
from jaxtyping import PyTree


def filter_scan(
    f: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    xs: Any = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int | bool = 1,
    *,
    filter_spec: PyTree[Callable[[Any], bool]] = eqx.is_array,
) -> tuple[Any, Any]:
    """`jax.lax.scan` but filtered as Equinox does not ship it out of the box:
        https://github.com/patrick-kidger/equinox/issues/709

    Array leaves are scanned as usual. Other leaves of `init` and `xs` (functions, Python
    scalars, ...) are static and passed through unchanged (partition+combine). Those in the
    carry may not be changed by `f`.

    `filter_spec` (as in `eqx.partition`, also a pytree prefix of `init`) chooses which
    leaves of the carry are scanned. E.g. `eqx.is_array_like` also scans Python scalars,
    as `jax.lax.scan` does.
    """
    init_dynamic, init_static = eqx.partition(init, filter_spec)
    xs_dynamic, xs_static = eqx.partition(xs, eqx.is_array)
    ys_static = None

    def body(carry_dynamic, x_dynamic):
        nonlocal ys_static
        carry, y = f(
            eqx.combine(carry_dynamic, init_static), eqx.combine(x_dynamic, xs_static)
        )
        carry_dynamic, carry_static = eqx.partition(carry, filter_spec)
        if not eqx.tree_equal(carry_static, init_static):
            raise ValueError(
                "`filter_scan` requires the non-array leaves of the carry to stay the "
                "same, but `f` changed them. If `init` holds a Python scalar that `f` "
                "updates, pass it as an array (e.g. `jnp.asarray(0)`) or set "
                "`filter_spec` (e.g. `eqx.is_array_like`)."
            )
        y_dynamic, ys_static = eqx.partition(y, eqx.is_array_like)
        return carry_dynamic, y_dynamic

    carry_dynamic, ys_dynamic = jax.lax.scan(
        body, init_dynamic, xs_dynamic, length=length, reverse=reverse, unroll=unroll
    )
    return eqx.combine(carry_dynamic, init_static), eqx.combine(ys_dynamic, ys_static)


def filter_polyak_update(online: PyTree, target: PyTree, tau: float) -> PyTree:
    """Polyak (soft target) update `tau * online + (1 - tau) * target`.
    Same as `optax.incremental_update`, but accepts pytrees with leaves that are not inexact
    arrays through Equinox filtering.
    """
    online_arrays, static = eqx.partition(online, eqx.is_inexact_array)
    target_arrays = eqx.filter(target, eqx.is_inexact_array)
    averaged = jax.tree.map(
        lambda t, o: (1 - tau) * t + tau * o, target_arrays, online_arrays
    )
    return eqx.combine(averaged, static)
