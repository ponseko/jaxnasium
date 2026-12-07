import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import jaxnasium as jym


def test_filter_polyak_update_tau_weights_online():
    """`tau * online + (1 - tau) * target`, as `optax.incremental_update`."""
    online, target = {"w": jnp.array(1.0)}, {"w": jnp.array(0.0)}
    assert jym.filter_polyak_update(online, target, 0.25)["w"] == pytest.approx(0.25)
    assert jym.filter_polyak_update(online, target, 0.0)["w"] == 0.0
    assert jym.filter_polyak_update(online, target, 1.0)["w"] == 1.0


def test_filter_polyak_update_passes_through_non_inexact_leaves():
    """Functions (e.g. an activation) and integer arrays are taken from `online`."""
    # (MLP has its activation function as a leaf)
    online = eqx.nn.MLP(2, 2, 4, 1, key=jax.random.PRNGKey(0))
    target = eqx.nn.MLP(2, 2, 4, 1, key=jax.random.PRNGKey(1))
    out = jym.filter_polyak_update(
        (online, jnp.array(3)), (target, jnp.array(7)), tau=0.5
    )
    assert out[0].activation is online.activation
    assert out[1] == 3
    expected = (online.layers[0].weight + target.layers[0].weight) / 2
    assert jnp.allclose(out[0].layers[0].weight, expected)


def test_filter_scan_passes_through_non_array_leaves():
    """Arrays are scanned as in `jax.lax.scan`; other leaves of the carry and `xs` (here
    functions and a Python float) are static and passed through unchanged. In `ys`, Python
    scalars are stacked as in `jax.lax.scan` and functions are returned once."""

    def f(carry, x):
        activation, count, scale = carry
        assert isinstance(scale, float)  # static, as in `eqx.filter_jit`, not traced
        value, transform = x
        return (activation, count + 1, scale), (
            scale * activation(transform(value)),
            transform,
            scale,
        )

    init = (jax.nn.relu, jnp.asarray(0), 2.0)
    xs = (jnp.array([-1.0, 2.0]), jnp.negative)
    (activation, count, scale), (ys, transform, scales) = jym.filter_scan(f, init, xs)
    assert activation is jax.nn.relu and transform is jnp.negative
    assert count == 2 and scale == 2.0
    assert jnp.array_equal(ys, jnp.array([2.0, 0.0]))
    assert jnp.array_equal(scales, jnp.array([2.0, 2.0]))


def test_filter_scan_raises_when_non_array_carry_changes():
    with pytest.raises(ValueError, match="non-array leaves of the carry"):
        jym.filter_scan(lambda carry, _: (jnp.tanh, None), jax.nn.relu, length=2)


def test_filter_scan_filter_spec_scans_python_scalars():
    """With `filter_spec=eqx.is_array_like` Python scalars in the carry are scanned"""

    def f(carry, _):
        activation, count = carry
        return (activation, count + 1), None

    init = (jax.nn.relu, 0)
    with pytest.raises(ValueError, match="non-array leaves of the carry"):
        jym.filter_scan(f, init, length=3)
    spec = (eqx.is_array, eqx.is_array_like)
    (activation, count), _ = jym.filter_scan(f, init, length=3, filter_spec=spec)
    assert activation is jax.nn.relu and count == 3
