import distrax
import jax
import jax.numpy as jnp
import pytest

import jaxnasium as jym
from jaxnasium.algorithms.core import EpsilonGreedy, QValue
from jaxnasium.algorithms.core._input_output import _apply_action_mask

# Discrete(3), MultiDiscrete([2, 2]) and a Box: 4 scalar components per joint action
DISCRETE = {
    "move": jnp.array([1.0, 4.0, 2.0]),
    "grid": jnp.array([[0.0, 6.0], [8.0, 2.0]]),
}
MIXED = {**DISCRETE, "steer": jnp.array(5.0)}
MASK = {
    "move": jnp.array([True, False, True]),
    "grid": jnp.array([[True, False], [False, True]]),
}


def test_gather_and_reductions():
    actions = {"move": jnp.array(0), "grid": jnp.array([1, 0]), "steer": jnp.ones(3)}
    assert jnp.isclose(QValue(MIXED).gather(actions), (1.0 + 6.0 + 8.0 + 5.0) / 4)
    assert jnp.isclose(
        QValue(MIXED, reduction="sum").gather(actions), 1.0 + 6.0 + 8.0 + 5.0
    )
    unreduced = QValue(MIXED, reduction=None).gather(actions)
    expected = {
        "move": jnp.array(1.0),
        "grid": jnp.array([6.0, 8.0]),
        "steer": jnp.array(5.0),
    }
    assert jax.tree.all(jax.tree.map(jnp.array_equal, unreduced, expected))


def test_max_and_argmax():
    q = QValue(DISCRETE)
    best = q.argmax()
    assert int(best["move"]) == 1 and jnp.array_equal(best["grid"], jnp.array([1, 0]))
    assert jnp.isclose(q.max(), (4.0 + 6.0 + 8.0) / 3)
    with pytest.raises(ValueError, match="no action axis"):
        QValue(MIXED).max()


def test_masking():
    q = QValue(DISCRETE)
    best = q.argmax(mask=MASK)
    assert int(best["move"]) == 2 and jnp.array_equal(best["grid"], jnp.array([0, 1]))
    # All actions masked (e.g. terminal state): the mask is ignored, so `0 * max_q` isn't NaN
    no_valid = jax.tree.map(jnp.zeros_like, MASK)
    assert jnp.isclose(q.max(mask=no_valid), q.max())


def test_head_masking_independent_of_magnitude():
    # Heads set masked actions to a fixed -1e9 (not `q - 1e9`), so a large masked Q still loses
    q = jnp.array([1.0, 1e10, 2.0])
    masked = _apply_action_mask(q, jnp.array([True, False, True]))
    assert int(QValue(masked).argmax()) == 2


def test_max_equals_gather_argmax():
    for reduction in ("mean", "sum", None):
        q = QValue(DISCRETE, reduction=reduction)
        for mask in (None, MASK):
            max_q, best_q = q.max(mask=mask), q.gather(q.argmax(mask=mask))
            assert jax.tree.all(jax.tree.map(jnp.allclose, max_q, best_q))


def test_expect():
    policy = distrax.Joint(
        {
            "move": distrax.Categorical(probs=jnp.array([0.2, 0.5, 0.3])),
            "grid": distrax.Independent(
                distrax.Categorical(probs=jnp.array([[0.5, 0.5], [1.0, 0.0]])), 1
            ),
            "steer": distrax.Normal(0.0, 1.0),  # Box: Q(s, a) passes through
        }
    )
    # move: 0.2*1 + 0.5*4 + 0.3*2; grid: 0.5*0 + 0.5*6 and 1.0*8; steer: 5
    assert jnp.isclose(QValue(MIXED).expect(policy), (2.8 + 3.0 + 8.0 + 5.0) / 4)

    # Under the greedy policy, `expect` is `max`
    q = QValue(DISCRETE)
    best = q.argmax()
    greedy = distrax.Joint(
        {
            "move": distrax.Categorical(probs=jax.nn.one_hot(best["move"], 3)),
            "grid": distrax.Independent(
                distrax.Categorical(probs=jax.nn.one_hot(best["grid"], 2)), 1
            ),
        }
    )
    assert jnp.isclose(q.expect(greedy), q.max())


def test_batched_via_vmap():
    raw = jnp.array([[1.0, 5.0, 3.0], [9.0, 2.0, 4.0]])
    # Created directly or via vmap: same pytree; methods are vmapped
    for q in (QValue(raw), jax.vmap(QValue)(raw)):
        assert jnp.array_equal(jax.vmap(QValue.max)(q), jnp.array([5.0, 9.0]))
        gathered = jax.vmap(QValue.gather)(q, jnp.array([2, 1]))
        assert jnp.array_equal(gathered, jnp.array([3.0, 2.0]))


def test_epsilon_greedy_and_map_distribution_accept_qvalue():
    q = QValue(DISCRETE)
    sample = EpsilonGreedy(q, epsilon=0.0).sample(seed=jax.random.PRNGKey(0))
    assert int(sample["move"]) == 1 and jnp.array_equal(
        sample["grid"], jnp.array([1, 0])
    )

    joint = distrax.Joint(
        {
            "move": distrax.Categorical(logits=jnp.zeros(3)),
            "grid": distrax.Independent(
                distrax.Categorical(logits=jnp.zeros((2, 2))), 1
            ),
        }
    )
    mapped = jym.tree.map_distribution(lambda d, v: v.shape[-1], joint, q)
    assert mapped == {"move": 3, "grid": 2}
