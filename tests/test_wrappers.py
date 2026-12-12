import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _proxy_test_envs import (
    DISCRETE_ACTION_ENV_NAMES,
    REPRESENTATIVE_ENVS,
    make_proxy_env,
    obs_box_vector,
    obs_dict_flat,
    obs_dict_vector_and_image,
    obs_discrete_scalar,
    observation_arrays,
)
from jaxtyping import PRNGKeyArray

import jaxnasium as jym
from jaxnasium import Box, Discrete, Environment, MultiDiscrete

NUM_ENVS = 4
SEED = jax.random.PRNGKey(0)


def _make_base_env() -> Environment:
    return jym.make("CartPole-v1", wrappers=[])


def _make_norm_env() -> Environment:
    """Different environment because CartPole only outputs 1.0 rewards.
    Might as well use this for all tests here, but oh well."""
    return jym.make("Acrobot-v1", wrappers=[])


def _run_single_reset_step(env: Environment, seed: PRNGKeyArray = SEED):
    reset_key, step_key, action_key = jax.random.split(seed, 3)
    obs, state = env.reset(reset_key)
    action = env.sample_action(action_key)
    timestep, state = env.step(step_key, state, action)
    return obs, state, timestep


def _run_vec_reset_step(
    env: Environment, num_envs: int = NUM_ENVS, seed: PRNGKeyArray = SEED
):
    reset_key, step_key, action_key = jax.random.split(seed, 3)
    keys = jax.random.split(reset_key, num_envs)
    obs, state = env.reset(keys)
    actions = jax.vmap(env.sample_action)(jax.random.split(action_key, num_envs))
    step_keys = jax.random.split(step_key, num_envs)
    timestep, state = env.step(step_keys, state, actions)
    return obs, state, timestep


def _num_flat_actions(action_space) -> int:
    """Number of actions a (multi-)discrete (pytree of) space collapses into."""
    total = 1
    for space in jax.tree.leaves(action_space):
        if hasattr(space, "n"):
            total *= int(space.n)
        elif hasattr(space, "nvec"):
            total *= int(np.prod(np.asarray(space.nvec)))
        else:
            raise AssertionError(f"Expected a (multi-)discrete space, got {space}")
    return total


@pytest.mark.parametrize(
    "env", REPRESENTATIVE_ENVS.values(), ids=REPRESENTATIVE_ENVS.keys()
)
def test_flatten_observation_wrapper(env: Environment):
    wrapped = jym.FlattenObservationWrapper(env)

    orig_obs, _ = env.reset(SEED)
    flat_obs, _ = wrapped.reset(SEED)

    orig_leaves = observation_arrays(orig_obs)
    flat_leaves = observation_arrays(flat_obs)
    space_leaves = observation_arrays(wrapped.observation_space)

    assert len(orig_leaves) == len(flat_leaves) == len(space_leaves)
    for orig, flat, space in zip(orig_leaves, flat_leaves, space_leaves):
        assert flat.ndim <= 1  # every observation leaf is flattened
        assert flat.size == orig.size  # no elements are lost
        # the declared flat space matches the number of elements in the flat obs
        assert flat.size == int(np.prod(space.shape))


def _plus_one(x):
    return jnp.asarray(x, jnp.float32) + 1


@pytest.mark.parametrize(
    "env", REPRESENTATIVE_ENVS.values(), ids=REPRESENTATIVE_ENVS.keys()
)
def test_transform_observation_wrapper(env: Environment):
    def float_space(space):
        return Box(-jnp.inf, jnp.inf, space.shape, jnp.float32)

    wrapped = jym.TransformObservationWrapper(env, _plus_one, float_space)

    orig_obs, _ = env.reset(SEED)
    new_obs, _ = wrapped.reset(SEED)

    orig_leaves = observation_arrays(orig_obs)
    new_leaves = observation_arrays(new_obs)
    space_leaves = observation_arrays(wrapped.observation_space)
    assert len(orig_leaves) == len(new_leaves) == len(space_leaves)
    for orig, new, space in zip(orig_leaves, new_leaves, space_leaves):
        assert jnp.array_equal(new, _plus_one(orig))
        assert isinstance(space, Box)
        assert space.shape == jnp.shape(orig)
        assert space.dtype == jnp.float32

    # Action masks are passed through untransformed
    partition = jym.wrappers.partition_obs_and_masks
    orig_masks = jax.tree.leaves(partition(orig_obs, env.multi_agent)[1])
    new_masks = jax.tree.leaves(partition(new_obs, env.multi_agent)[1])
    assert len(orig_masks) == len(new_masks)
    for orig, new in zip(orig_masks, new_masks):
        assert jnp.array_equal(orig, new)


def test_transform_observation_wrapper_keeps_space_without_space_fn():
    env = make_proxy_env(obs_dict_flat)
    wrapped = jym.TransformObservationWrapper(env, lambda x: x)
    assert wrapped.observation_space == env.observation_space


def test_transform_observation_wrapper_pytree_of_functions():
    env = make_proxy_env(obs_dict_flat)
    fns = {"vector": lambda x: x * 2, "flag": lambda x: jnp.stack([x, x])}
    space_fns = {
        "vector": lambda s: Box(2 * s.low, 2 * s.high, s.shape, s.dtype),
        "flag": lambda s: MultiDiscrete(np.full(2, s.n), dtype=s.dtype),
    }
    wrapped = jym.TransformObservationWrapper(env, fns, space_fns)

    orig_obs, _ = env.reset(SEED)
    new_obs, _ = wrapped.reset(SEED)
    assert jnp.array_equal(new_obs["vector"], orig_obs["vector"] * 2)
    assert jnp.array_equal(new_obs["flag"], jnp.stack([orig_obs["flag"]] * 2))

    space = wrapped.observation_space
    inner = env.observation_space
    assert space["vector"] == Box(  # type: ignore
        2 * inner["vector"].low, 2 * inner["vector"].high, (6,), jnp.float32
    )
    assert space["flag"] == MultiDiscrete(np.full(2, inner["flag"].n))  # type: ignore


def test_transform_observation_wrapper_transforms_terminal_observation():
    env = make_proxy_env(obs_box_vector, episode_length=3)
    wrapped = jym.TransformObservationWrapper(env, _plus_one)

    _, inner_state = env.reset(SEED)
    _, state = wrapped.reset(SEED)
    saw_episode_end = False
    key = SEED
    for _ in range(6):
        key, step_key, action_key = jax.random.split(key, 3)
        action = env.sample_action(action_key)
        inner_ts, inner_state = env.step(step_key, inner_state, action)
        ts, state = wrapped.step(step_key, state, action)
        assert jnp.array_equal(ts.observation, _plus_one(inner_ts.observation))
        terminal = inner_ts.info[jym.ORIGINAL_OBSERVATION_KEY]
        assert jnp.array_equal(
            ts.info[jym.ORIGINAL_OBSERVATION_KEY], _plus_one(terminal)
        )
        saw_episode_end |= bool(jnp.logical_or(inner_ts.terminated, inner_ts.truncated))
    assert saw_episode_end


@pytest.mark.parametrize("name", DISCRETE_ACTION_ENV_NAMES)
def test_flatten_action_space_wrapper(name: str):
    env = REPRESENTATIVE_ENVS[name]
    wrapped = jym.FlattenActionSpaceWrapper(env)
    flat_space = wrapped.action_space

    if env.multi_agent:
        orig_per_agent, _ = eqx.tree_flatten_one_level(env.action_space)
        flat_per_agent, _ = eqx.tree_flatten_one_level(flat_space)
        for orig, flat in zip(orig_per_agent, flat_per_agent):
            assert isinstance(flat, Discrete)
            assert flat.n == _num_flat_actions(orig)
    else:
        assert isinstance(flat_space, Discrete)
        assert flat_space.n == _num_flat_actions(env.action_space)

    _, _, timestep = _run_single_reset_step(wrapped)
    assert jnp.all(jnp.isfinite(jnp.asarray(jax.tree.leaves(timestep.reward))))


def test_flatten_action_space_wrapper_masks():
    from jaxnasium.wrappers._wrappers import _to_single_discrete_mask as flatten

    # flat actions decode with the first dimension fastest:
    # (0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)
    space = MultiDiscrete(np.array([3, 2]))
    joint = np.array([[1, 0], [1, 1], [0, 1]])  # shape nvec
    per_dim = np.array([[1, 0, 1], [0, 1, 0]])  # one (padded) row per dimension
    assert flatten(space, joint).tolist() == [1, 1, 0, 0, 1, 1]
    assert flatten(space, per_dim).tolist() == [0, 0, 0, 1, 0, 1]

    # earlier leaves decode fastest; valid only where both leaves are
    tree_space = {"a": Discrete(2), "b": space}
    expected = [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0]
    assert flatten(tree_space, {"a": np.array([1, 0]), "b": joint}).tolist() == expected


def test_flatten_action_space_wrapper_joint_mask_env():
    joint_mask_obs = lambda: jym.AgentObservation(
        observation=Box(-1.0, 1.0, (6,)),
        action_mask=Box(np.zeros((4, 10), bool), np.ones((4, 10), bool), (4, 10), bool),
    )
    env = make_proxy_env(joint_mask_obs, lambda: MultiDiscrete(np.array([4, 10])))
    wrapped = jym.FlattenActionSpaceWrapper(env)

    assert wrapped.action_space.n == 40
    assert wrapped.observation_space.action_mask.shape == (40,)  # type: ignore
    obs, _, timestep = _run_single_reset_step(wrapped)
    assert obs.action_mask.shape == (40,)
    assert timestep.observation.action_mask.shape == (40,)  # type: ignore
    assert timestep.info["received_action"].shape == (2,)


def test_scale_reward_wrapper():
    base_env = _make_base_env()
    scale = 0.25
    env = jym.ScaleRewardWrapper(base_env, scale=scale)

    _, _base_state, base_timestep = _run_single_reset_step(base_env)
    _, _, wrapped_timestep = _run_single_reset_step(env)

    assert wrapped_timestep.reward == pytest.approx(base_timestep.reward * scale)


def test_transform_reward_wrapper():
    base_env = _make_base_env()
    env = jym.TransformRewardWrapper(
        base_env,
        transform_fn=lambda reward: reward + 1.0,
    )

    _, _, base_timestep = _run_single_reset_step(base_env)
    _, _, wrapped_timestep = _run_single_reset_step(env)

    assert wrapped_timestep.reward == pytest.approx(base_timestep.reward + 1.0)


def test_log_wrapper():
    env = jym.LogWrapper(_make_base_env())

    key = SEED
    obs, state = env.reset(key)
    assert obs.shape == env.observation_space.shape

    for _ in range(5):
        key, step_key, action_key = jax.random.split(key, 3)
        action = env.sample_action(action_key)
        timestep, state = env.step(step_key, state, action)
        assert "returned_episode_returns" in timestep.info
        assert "returned_episode_lengths" in timestep.info
        assert "returned_episode" in timestep.info
        assert "timestep" in timestep.info


class _BoolRewardWrapper(jym.Wrapper):
    """Some upstream envs (e.g. gymnax FourRooms) return bool rewards."""

    def step(self, key, state, action):
        timestep, state = self._env.step(key, state, action)
        return timestep._replace(reward=jnp.asarray(timestep.reward, bool)), state


def test_log_wrapper_returns_are_scannable_for_bool_rewards():
    env = jym.LogWrapper(_BoolRewardWrapper(_make_base_env()))

    def step(state, key):
        action_key, step_key = jax.random.split(key)
        timestep, state = env.step(step_key, state, env.sample_action(action_key))
        return state, timestep

    _, state = env.reset(SEED)
    # Carrying the state through a scan requires a dtype that is stable across steps
    state, _ = jax.lax.scan(step, state, jax.random.split(SEED, 3))
    assert state.episode_returns.dtype == jnp.float32  # type: ignore
    assert state.returned_episode_returns.dtype == jnp.float32  # type: ignore


def test_vec_env_wrapper():
    env = jym.VecEnvWrapper(_make_base_env())

    obs, _, _ = _run_vec_reset_step(env)

    assert obs.shape[0] == NUM_ENVS


def test_normalize_vec_obs_wrapper():
    raw_env = jym.VecEnvWrapper(_make_norm_env())
    norm_env = jym.NormalizeVecObsWrapper(jym.VecEnvWrapper(_make_norm_env()))

    keys = jax.random.split(SEED, NUM_ENVS)
    _raw_obs, raw_state = raw_env.reset(keys)
    norm_obs, norm_state = norm_env.reset(keys)

    assert norm_obs.shape[0] == NUM_ENVS
    assert jnp.allclose(jnp.mean(norm_obs, axis=0), 0.0, atol=1e-2)

    actions = jnp.zeros(NUM_ENVS, dtype=jnp.int32)
    raw_timestep, _ = raw_env.step(keys, raw_state, actions)
    norm_timestep, _ = norm_env.step(keys, norm_state, actions)

    assert norm_timestep.observation.shape[0] == NUM_ENVS
    assert not jnp.allclose(raw_timestep.observation, norm_timestep.observation)


def test_normalize_vec_reward_wrapper():
    raw_env = jym.VecEnvWrapper(_make_norm_env())
    norm_env = jym.NormalizeVecRewardWrapper(
        jym.VecEnvWrapper(_make_norm_env()), gamma=0.99
    )

    keys = jax.random.split(SEED, NUM_ENVS)
    actions = jnp.array([0, 1, 2, 0])

    _, raw_state = raw_env.reset(keys)
    _, norm_state = norm_env.reset(keys)

    raw_timestep, _ = raw_env.step(keys, raw_state, actions)
    norm_timestep, _ = norm_env.step(keys, norm_state, actions)

    raw_rewards = raw_timestep.reward
    assert jnp.all(raw_rewards == -1.0)
    assert jnp.all(jnp.isfinite(norm_timestep.reward))
    assert not jnp.allclose(norm_timestep.reward, raw_rewards)


@pytest.mark.parametrize("num_envs", [1, 4])
def test_normalize_vec_reward_wrapper_multi_agent_and_num_envs_one(num_envs: int):
    sa_env = jym.NormalizeVecRewardWrapper(
        jym.VecEnvWrapper(_make_norm_env()), gamma=0.99
    )
    _, _, sa_ts = _run_vec_reset_step(sa_env, num_envs=num_envs)
    assert sa_ts.reward.shape == (num_envs,)
    assert jnp.all(jnp.isfinite(sa_ts.reward))

    ma_base = REPRESENTATIVE_ENVS["ma_heterogeneous_box"]
    ma_env = jym.NormalizeVecRewardWrapper(jym.VecEnvWrapper(ma_base), gamma=0.99)
    _, ma_state, ma_ts = _run_vec_reset_step(ma_env, num_envs=num_envs)
    assert jax.tree.structure(ma_ts.reward) == ma_base.agent_structure
    for leaf in jax.tree.leaves(ma_ts.reward):
        assert leaf.shape == (num_envs,)
        assert jnp.all(jnp.isfinite(leaf))

    # Step again to exercise running variance updates and episode-end return resets
    keys = jax.random.split(SEED, num_envs)
    actions = jax.vmap(ma_env.sample_action)(keys)
    ma_ts2, _ = ma_env.step(keys, ma_state, actions)
    for leaf in jax.tree.leaves(ma_ts2.reward):
        assert leaf.shape == (num_envs,)
        assert jnp.all(jnp.isfinite(leaf))


def test_transform_action_wrapper():
    base_env = make_proxy_env(obs_box_vector, lambda: Box(-2.0, 2.0, (3,), jnp.float32))
    env = jym.TransformActionWrapper(
        base_env,
        lambda a: 2 * a,
        lambda s: Box(s.low / 2, s.high / 2, s.shape, s.dtype),
    )
    assert env.action_space == Box(-1.0, 1.0, (3,), jnp.float32)

    _, state = env.reset(SEED)
    action = jnp.array([-1.0, 0.0, 0.5])
    timestep, _ = env.step(SEED, state, action)
    assert jnp.array_equal(timestep.info["received_action"], 2 * action)


def test_clip_action_wrapper():
    action_space = {
        "steer": Box(low=-2.0, high=5.0, shape=(), dtype=jnp.float32),
        "thrust": Box(low=-1.0, high=1.0, shape=(3,), dtype=jnp.float32),
        "gear": Discrete(3),
    }
    env = jym.ClipActionWrapper(make_proxy_env(obs_box_vector, lambda: action_space))
    assert env.action_space == action_space

    _, state = env.reset(SEED)
    action = {
        "steer": jnp.array(9.0),
        "thrust": jnp.array([-3.0, 0.5, 3.0]),
        "gear": jnp.array(2),
    }
    timestep, _ = env.step(SEED, state, action)
    received = timestep.info["received_action"]
    assert received["steer"] == 5.0
    assert jnp.array_equal(received["thrust"], jnp.array([-1.0, 0.5, 1.0]))
    assert received["gear"] == 2  # non-Box actions are not clipped


def test_discrete_action_wrapper():
    num_actions = 11
    base_env = make_proxy_env(
        obs_box_vector, lambda: Box(low=-2.0, high=5.0, shape=(), dtype=jnp.float32)
    )
    env = jym.DiscreteActionWrapper(base_env, num_actions=num_actions)

    assert isinstance(env.action_space, Discrete)
    assert env.action_space.n == num_actions
    assert env.original_action_space == base_env.action_space

    # sample an action from the new env
    discrete_action = jnp.ones_like(env.sample_action(SEED))
    discrete_action = discrete_action * (num_actions // 2)  # middle action

    low = base_env.action_space.low
    high = base_env.action_space.high
    middle = (low + high) / 2
    continuous_action = jnp.ones_like(env.original_action_space.sample(SEED))
    continuous_action = continuous_action * middle  # middle action

    # reward is the average action, so this should be roughly equal in the middle action
    _, state_base = base_env.reset(SEED)
    _, state_discrete = env.reset(SEED)
    timestep_base, state_base = base_env.step(SEED, state_base, continuous_action)
    timestep_discrete, state_discrete = env.step(SEED, state_discrete, discrete_action)
    # breakpoint()
    assert jnp.allclose(timestep_base.reward, timestep_discrete.reward)


def test_discrete_action_wrapper_vector_continuous():
    num_actions = 5
    base_env = make_proxy_env(
        obs_box_vector,
        lambda: Box(low=-2.0, high=5.0, shape=((3,)), dtype=jnp.float32),
    )
    env = jym.DiscreteActionWrapper(base_env, num_actions=num_actions)

    assert isinstance(env.action_space, MultiDiscrete)
    assert jnp.array_equal(
        env.action_space.nvec, np.array([num_actions, num_actions, num_actions])
    )

    # sample an action from the new env
    discrete_action = jym.tree.ones_like(env.sample_action(SEED))
    discrete_action = jym.tree.mul(discrete_action, (num_actions // 2))  # middle action

    low = base_env.action_space.low
    high = base_env.action_space.high
    middle = (low + high) / 2
    continuous_action = jym.tree.ones_like(env.original_action_space.sample(SEED))
    continuous_action = jym.tree.mul(continuous_action, middle)  # middle action

    # reward is the average action, so this should be roughly equal in the middle action
    _, state_base = base_env.reset(SEED)
    _, state_discrete = env.reset(SEED)
    timestep_base, state_base = base_env.step(SEED, state_base, continuous_action)
    timestep_discrete, state_discrete = env.step(SEED, state_discrete, discrete_action)
    assert jnp.allclose(timestep_base.reward, timestep_discrete.reward)


def test_discrete_action_wrapper_pytree_continuous():
    num_actions = 5
    action_space = {
        "steer": Box(low=-2.0, high=5.0, shape=(), dtype=jnp.float32),
        "thrust": Box(low=-1.0, high=1.0, shape=(3,), dtype=jnp.float32),
    }
    base_env = make_proxy_env(obs_box_vector, lambda: action_space)
    env = jym.DiscreteActionWrapper(base_env, num_actions=num_actions)

    assert isinstance(env.action_space["steer"], Discrete)  # type: ignore[attr-defined]
    assert env.action_space["steer"].n == num_actions  # type: ignore[attr-defined]
    assert isinstance(env.action_space["thrust"], MultiDiscrete)  # type: ignore[attr-defined]
    assert jnp.array_equal(env.action_space["thrust"].nvec, np.array([num_actions] * 3))  # type: ignore[attr-defined]

    discrete_action = jym.tree.mul(
        jym.tree.ones_like(env.sample_action(SEED)), num_actions // 2
    )
    continuous_action = jax.tree.map(
        lambda space: jnp.broadcast_to((space.low + space.high) / 2, space.shape),
        env.original_action_space,
    )

    _, state_base = base_env.reset(SEED)
    _, state_discrete = env.reset(SEED)
    timestep_base, _ = base_env.step(SEED, state_base, continuous_action)
    timestep_discrete, _ = env.step(SEED, state_discrete, discrete_action)
    assert jnp.allclose(timestep_base.reward, timestep_discrete.reward)


def test_is_wrapped_and_remove_wrapper():
    env = jym.ScaleRewardWrapper(
        jym.FlattenObservationWrapper(_make_base_env()), scale=2.0
    )

    assert jym.is_wrapped(env, jym.FlattenObservationWrapper)
    assert jym.is_wrapped(env, "ScaleRewardWrapper")
    assert not jym.is_wrapped(env, jym.VecEnvWrapper)

    outer_removed = jym.remove_wrapper(env, jym.ScaleRewardWrapper)
    assert not jym.is_wrapped(outer_removed, jym.ScaleRewardWrapper)
    assert jym.is_wrapped(outer_removed, jym.FlattenObservationWrapper)

    # Removing an inner wrapper leaves the wrappers around it in place.
    inner_removed = jym.remove_wrapper(env, jym.FlattenObservationWrapper)
    assert not jym.is_wrapped(inner_removed, jym.FlattenObservationWrapper)
    assert jym.is_wrapped(inner_removed, jym.ScaleRewardWrapper)

    # `unwrap_to` drops all wrappers outside of it as well.
    unwrapped = jym.unwrap_to(env, jym.FlattenObservationWrapper)
    assert not jym.is_wrapped(unwrapped, jym.FlattenObservationWrapper)
    assert not jym.is_wrapped(unwrapped, jym.ScaleRewardWrapper)


def test_combined_wrappers():
    env = _make_base_env()
    env = jym.FlattenObservationWrapper(env)
    env = jym.ScaleRewardWrapper(env, scale=0.1)
    env = jym.LogWrapper(env)
    env = jym.VecEnvWrapper(env)
    env = jym.NormalizeVecRewardWrapper(env, gamma=0.99)
    env = jym.ScaleRewardWrapper(env, scale=2.0)
    env = jym.NormalizeVecObsWrapper(env)

    obs, state, timestep = _run_vec_reset_step(env)

    assert obs.shape[0] == NUM_ENVS
    assert jnp.all(jnp.isfinite(obs))
    assert jnp.all(jnp.isfinite(timestep.reward))
    assert "returned_episode_returns" in timestep.info
    assert "returned_episode_lengths" in timestep.info

    key = SEED
    for _ in range(3):
        key, step_key, action_key = jax.random.split(key, 3)
        actions = jax.vmap(env.action_space.sample)(
            jax.random.split(action_key, NUM_ENVS)
        )
        step_keys = jax.random.split(step_key, NUM_ENVS)
        timestep, state = env.step(step_keys, state, actions)
        assert jnp.all(jnp.isfinite(timestep.observation))
        assert jnp.all(jnp.isfinite(timestep.reward))


def _stack_action_env(action_space, obs_space=None, multi_agent=False):
    return make_proxy_env(
        obs_space or obs_box_vector, lambda: action_space, multi_agent=multi_agent
    )


def test_stack_action_space_wrapper_stacks_homogeneous_spaces():
    env = _stack_action_env(tuple(Discrete(20) for _ in range(4)))
    wrapped = jym.StackActionSpaceWrapper(env)

    space = wrapped.action_space
    assert isinstance(space, MultiDiscrete)
    assert list(np.asarray(space.nvec)) == [20, 20, 20, 20]

    # the wrapped environment still sees its own action structure
    _, _, timestep = _run_single_reset_step(wrapped)
    received = timestep.info["received_action"]
    assert jax.tree.structure(received) == jax.tree.structure(env.action_space)


def test_stack_action_space_wrapper_flattens_nesting():
    """Arbitrary nesting collapses onto one axis; `MultiDiscrete` leaves keep their dims."""
    env = _stack_action_env(
        {
            "move": (Discrete(3), Discrete(3)),
            "look": MultiDiscrete(np.array([3, 3])),
        }
    )
    wrapped = jym.StackActionSpaceWrapper(env)

    assert list(np.asarray(wrapped.action_space.nvec)) == [3, 3, 3, 3]  # type: ignore

    _, _, timestep = _run_single_reset_step(wrapped)
    received = timestep.info["received_action"]
    assert received["move"][0].shape == () and received["move"][1].shape == ()
    assert received["look"].shape == (2,)


def test_stack_action_space_wrapper_round_trips_actions():
    env = _stack_action_env(tuple(Discrete(9) for _ in range(3)))
    wrapped = jym.StackActionSpaceWrapper(env)

    _, state = wrapped.reset(SEED)
    timestep, _ = wrapped.step(SEED, state, jnp.array([3, 0, 8]))

    assert tuple(int(a) for a in timestep.info["received_action"]) == (3, 0, 8)


@pytest.mark.parametrize(
    "action_space",
    [
        Discrete(7),  # a single space: nothing to stack
        (Discrete(4), Discrete(9)),  # different number of actions
        (Box(low=-1.0, high=1.0, shape=(3,)),) * 2,  # not discrete
    ],
    ids=["single", "heterogeneous", "continuous"],
)
def test_stack_action_space_wrapper_passes_through_unstackable_spaces(action_space):
    env = _stack_action_env(action_space)
    wrapped = jym.StackActionSpaceWrapper(env)

    assert jax.tree.structure(wrapped.action_space) == jax.tree.structure(action_space)
    _, _, timestep = _run_single_reset_step(wrapped)
    received = timestep.info["received_action"]
    assert jax.tree.structure(received) == jax.tree.structure(action_space)


def test_stack_action_space_wrapper_multi_agent():
    action_space = {
        "agent_0": (Discrete(6), Discrete(6), Discrete(6)),
        "agent_1": (Discrete(6), Discrete(6), Discrete(6)),
    }
    obs_space = {"agent_0": obs_box_vector(), "agent_1": obs_box_vector()}
    env = _stack_action_env(action_space, lambda: obs_space, multi_agent=True)
    wrapped = jym.StackActionSpaceWrapper(env)

    space = wrapped.action_space
    assert set(space) == {"agent_0", "agent_1"}  # type: ignore
    for agent_space in space.values():  # type: ignore
        assert isinstance(agent_space, MultiDiscrete)
        assert list(np.asarray(agent_space.nvec)) == [6, 6, 6]

    _, _, timestep = _run_single_reset_step(wrapped)
    assert jax.tree.structure(timestep.info["received_action"]) == jax.tree.structure(
        action_space
    )


def test_stack_action_space_wrapper_stacks_action_masks():
    """Action mask must survive as well !"""
    mask_space = Box(
        low=np.zeros(4, bool), high=np.ones(4, bool), shape=(4,), dtype=bool
    )
    obs_space = jym.AgentObservation(
        observation=obs_box_vector(), action_mask=(mask_space, mask_space)
    )
    env = _stack_action_env((Discrete(4), Discrete(4)), lambda: obs_space)
    wrapped = jym.StackActionSpaceWrapper(env)

    assert wrapped.observation_space.action_mask.shape == (2, 4)  # type: ignore
    obs, _ = wrapped.reset(SEED)
    assert obs.action_mask.shape == (2, 4)


def test_stack_action_space_wrapper_leaves_passed_through_masks_alone():
    def mask_space(n):
        return Box(low=np.zeros(n, bool), high=np.ones(n, bool), shape=(n,), dtype=bool)

    obs_space = jym.AgentObservation(
        observation=obs_box_vector(),
        action_mask=(mask_space(4), mask_space(4), mask_space(4), mask_space(6)),
    )
    env = _stack_action_env(
        (Discrete(4), Discrete(4), Discrete(4), Discrete(6)), lambda: obs_space
    )
    wrapped = jym.StackActionSpaceWrapper(env)

    declared = jax.tree.map(lambda s: s.shape, wrapped.observation_space.action_mask)  # type: ignore
    obs, _ = wrapped.reset(SEED)
    actual = jax.tree.map(lambda m: m.shape, obs.action_mask)

    assert declared == [(3, 4), (6,)]
    assert actual == declared


@pytest.mark.parametrize(
    "env", REPRESENTATIVE_ENVS.values(), ids=REPRESENTATIVE_ENVS.keys()
)
def test_frame_stack_wrapper_spaces(env: Environment):
    num_frames = 3
    wrapped = jym.FrameStackWrapper(env, num_frames=num_frames)

    orig_obs, _ = env.reset(SEED)
    stacked_obs, _ = wrapped.reset(SEED)

    orig_leaves = observation_arrays(orig_obs)
    stacked_leaves = observation_arrays(stacked_obs)
    space_leaves = observation_arrays(wrapped.observation_space)

    assert len(orig_leaves) == len(stacked_leaves) == len(space_leaves)
    for orig, stacked, space in zip(orig_leaves, stacked_leaves, space_leaves):
        assert stacked.shape == (num_frames, *jnp.shape(orig)) == space.shape
        # A fresh episode repeats its first frame
        assert jnp.array_equal(
            stacked, jnp.repeat(jnp.asarray(orig)[None], num_frames, 0)
        )

    # Action masks are passed through, not stacked
    orig_masks = jax.tree.leaves(
        jym.wrappers.partition_obs_and_masks(orig_obs, env.multi_agent)[1]
    )
    stacked_masks = jax.tree.leaves(
        jym.wrappers.partition_obs_and_masks(stacked_obs, env.multi_agent)[1]
    )
    assert len(orig_masks) == len(stacked_masks)
    for orig, stacked in zip(orig_masks, stacked_masks):
        assert jnp.array_equal(orig, stacked)


def test_frame_stack_wrapper_discrete_observation_space():
    env = make_proxy_env(obs_discrete_scalar)
    space = jym.FrameStackWrapper(env, num_frames=4).observation_space
    assert isinstance(space, MultiDiscrete)
    assert space.shape == (4,)
    assert np.array_equal(space.nvec, np.full(4, 5))


def test_frame_stack_wrapper_pushes_and_resets_on_episode_end():
    """Step the wrapped and unwrapped env in lockstep with identical keys/actions."""
    num_frames = 3
    env = make_proxy_env(obs_box_vector, episode_length=4)
    wrapped = jym.FrameStackWrapper(env, num_frames=num_frames)

    _, inner_state = env.reset(SEED)
    stack, state = wrapped.reset(SEED)

    saw_episode_end = False
    key = SEED
    for _ in range(10):
        key, step_key, action_key = jax.random.split(key, 3)
        action = env.sample_action(action_key)
        inner_ts, inner_state = env.step(step_key, inner_state, action)
        ts, state = wrapped.step(step_key, state, action)
        done = jnp.logical_or(inner_ts.terminated, inner_ts.truncated)

        if done:
            saw_episode_end = True
            # New episode: the reset frame repeated
            expected = jnp.repeat(inner_ts.observation[None], num_frames, axis=0)
            # Terminal observation: previous stack plus the real last frame
            terminal = inner_ts.info[jym.ORIGINAL_OBSERVATION_KEY]
            expected_terminal = jnp.concatenate([stack[1:], terminal[None]])
            assert jnp.array_equal(
                ts.info[jym.ORIGINAL_OBSERVATION_KEY], expected_terminal
            )
        else:
            expected = jnp.concatenate([stack[1:], inner_ts.observation[None]])

        assert jnp.array_equal(ts.observation, expected)
        assert jnp.array_equal(ts.observation[-1], inner_ts.observation)
        stack = ts.observation

    assert saw_episode_end


def test_frame_stack_wrapper_under_vec_env():
    env = make_proxy_env(obs_box_vector)
    vec_env = jym.VecEnvWrapper(jym.FrameStackWrapper(env, num_frames=4))
    obs, _, timestep = _run_vec_reset_step(vec_env)
    single_shape = env.observation_space.shape
    assert obs.shape == (NUM_ENVS, 4, *single_shape)
    assert timestep.observation.shape == (NUM_ENVS, 4, *single_shape)


@pytest.mark.parametrize("obs_fn", [obs_dict_vector_and_image, obs_discrete_scalar])
def test_frame_stack_concat_wrapper(obs_fn):
    env, num_frames = make_proxy_env(obs_fn), 3
    stacked_env = jym.FrameStackWrapper(env, num_frames=num_frames)
    concat_env = jym.FrameStackConcatWrapper(env, num_frames=num_frames)

    stacked_obs, stacked_state = stacked_env.reset(SEED)
    concat_obs, concat_state = concat_env.reset(SEED)
    action = env.sample_action(SEED)
    stacked_obs = stacked_env.step(SEED, stacked_state, action)[0].observation
    concat_obs = concat_env.step(SEED, concat_state, action)[0].observation

    orig_spaces = observation_arrays(env.observation_space)
    spaces = observation_arrays(concat_env.observation_space)
    for orig, stacked, concat, space in zip(
        orig_spaces,
        observation_arrays(stacked_obs),
        observation_arrays(concat_obs),
        spaces,
    ):
        assert concat.shape == space.shape
        if orig.shape == ():
            assert jnp.array_equal(concat, stacked)
            continue
        d = orig.shape[-1]
        assert concat.shape == (*orig.shape[:-1], num_frames * d)
        for f in range(num_frames):
            assert jnp.array_equal(concat[..., f * d : (f + 1) * d], stacked[f])


def test_frame_stack_wrapper_rejects_vectorized_env():
    with pytest.raises(ValueError, match="before vectorization"):
        jym.FrameStackWrapper(jym.VecEnvWrapper(_make_base_env()))


def test_box_equality_broadcasts_bounds():
    scalar_bounds = Box(0.0, 1.0, shape=(3,), dtype=jnp.float32)
    array_bounds = Box(
        np.zeros(3, dtype=np.float32),
        np.ones(3, dtype=np.float32),
        shape=(3,),
        dtype=jnp.float32,
    )
    different_bounds = Box(
        np.zeros(3, dtype=np.float32),
        np.array([1.0, 2.0, 1.0], dtype=np.float32),
        shape=(3,),
        dtype=jnp.float32,
    )
    different_shape = Box(0.0, 1.0, shape=(2,), dtype=jnp.float32)

    assert scalar_bounds == array_bounds
    assert scalar_bounds != different_bounds
    assert scalar_bounds != different_shape
