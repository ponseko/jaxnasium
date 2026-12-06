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
