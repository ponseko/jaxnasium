import jax
import jax.numpy as jnp
import numpy as np
from _proxy_test_envs import AnyInputOutputEnv, _float_box

import jaxnasium as jym
from jaxnasium import AgentObservation, Discrete, MultiDiscrete
from jaxnasium.algorithms import Random

KEY = jax.random.PRNGKey(0)


def _agent(action_space):
    env = AnyInputOutputEnv(lambda: _float_box((3,)), lambda: action_space)
    return Random().init_agent(KEY, env)


def _sample(agent, observation, n=256):
    keys = jax.random.split(KEY, n)
    return jax.vmap(agent.get_action, in_axes=(0, None))(keys, observation)


def test_actions_cover_composite_space():
    space = {
        "box": _float_box((2,)),
        "discrete": Discrete(4),
        "multi": MultiDiscrete(np.array([3, 3])),
    }
    actions = _sample(_agent(space), jnp.zeros(3))
    assert jnp.all((actions["box"] >= -1.0) & (actions["box"] <= 1.0))
    assert set(np.unique(actions["discrete"]).tolist()) == {0, 1, 2, 3}
    assert actions["multi"].shape == (256, 2)
    assert set(np.unique(actions["multi"]).tolist()) == {0, 1, 2}


def test_masking():
    mask = jnp.array([False, True, False, True])
    obs = AgentObservation(observation=jnp.zeros(3), action_mask=mask)
    actions = _sample(_agent(Discrete(4)), obs)
    assert set(np.unique(actions).tolist()) == {1, 3}

    # One mask row per dimension; a fully masked row falls back to any action
    mask = jnp.array([[True, False, False], [False, False, False]])
    obs = AgentObservation(observation=jnp.zeros(3), action_mask=mask)
    actions = _sample(_agent(MultiDiscrete(np.array([3, 3]))), obs)
    assert jnp.all(actions[:, 0] == 0)
    assert set(np.unique(actions[:, 1]).tolist()) == {0, 1, 2}


def test_rollout_train_and_evaluate():
    env = jym.make("CartPole-v1")
    agent, metrics = Random().train(KEY, env)
    assert metrics == {}

    trainer, venv = Random(num_envs=3, num_steps=5), jym.VecEnvWrapper(env)
    rollout_state, batch = trainer.collect_rollout(venv, KEY)  # a key: resets first
    assert batch.reward.shape == (5, 3)

    _, batch = trainer.collect_rollout(venv, rollout_state)  # continues
    assert jnp.array_equal(batch.observation[0], rollout_state[1])

    returns = agent.evaluate(KEY, env, num_eval_episodes=4)
    assert returns.shape == (4,)
