"""A two-player Pgx fixture keeps the DQN regressions independent of optional games."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import jaxnasium as jym
from jaxnasium.algorithms import DQN
from jaxnasium.algorithms.architectures import Identity
from jaxnasium.algorithms.core import Transition, TransitionBuffer
from jaxnasium.wrappers import PgxWrapper

KEY = jax.random.PRNGKey(0)


class _Board(NamedTuple):
    observation: jax.Array
    current_player: jax.Array
    legal_action_mask: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    truncated: jax.Array


class _Game:
    num_players = num_actions = 2
    observation_shape = (1,)

    def init(self, key):
        return _Board(
            jnp.array([1]),
            jnp.array(0),
            jnp.ones(2, bool),
            jnp.zeros(2),
            jnp.array(False),
            jnp.array(False),
        )

    def step(self, state, action, key):
        return state._replace(
            observation=state.observation + 1 + action,
            current_player=1 - state.current_player,
            rewards=jnp.array([1.0, -1.0]),
        )


class _RecordedDQN(DQN):
    # Changing the action recorded for the idle player must be unobservable.
    flip_idle: bool | jax.Array = False

    def collect_rollout(self, agent, env, rollout_state):
        state, batch = super().collect_rollout(agent, env, rollout_state)
        # In this strictly alternating game the next mover was just idle.
        idle = batch.info["current_player"]
        actions = tuple(
            jnp.where((idle == i) & self.flip_idle, 1 - a, a)
            for i, a in enumerate(batch.action)
        )
        return state, batch.replace(action=actions)


def test_pgx_dqn_ignores_unplayed_actions():
    env = jym.LogWrapper(PgxWrapper(_Game()))

    def train(flip):
        trainer = _RecordedDQN(
            flip_idle=jnp.asarray(flip),
            total_timesteps=8,
            num_envs=2,
            update_every=4,
            num_updates=2,
            replay_buffer_size=8,
            batch_size=4,
            warmup_steps=4,
            callbacks=(),
            critic_kwargs={"body": Identity},
        )
        return trainer.train(KEY, env)[0].agents

    for original, flipped in zip(train(False), train(True), strict=True):
        assert eqx.tree_equal(original.critic, flipped.critic)
        assert eqx.tree_equal(original.optimizer_state, flipped.optimizer_state)
        assert int(original.normalizer.obs.count) == 6  # three decisions x two envs
        assert int(jym.tree.get_first(original.optimizer_state, "count")) == 4


def _rollout(actors, following, rewards, *, terminated=False, truncated=False):
    actors = jnp.array(actors)
    obs = jnp.arange(actors.size).reshape(actors.shape)
    return Transition(
        observation=(obs[..., None], obs[..., None] + 100),
        action=(obs, obs + 10),
        reward=(jnp.array(rewards, dtype=float), -jnp.array(rewards, dtype=float)),
        terminated=jnp.broadcast_to(jnp.array(terminated), actors.shape),
        truncated=jnp.broadcast_to(jnp.array(truncated), actors.shape),
        info={"pgx_acting_player": actors, "current_player": jnp.array(following)},
    )


def test_pgx_parallel_decisions_across_rollouts_and_ring_wrap():
    from jaxnasium.algorithms import _pgx_replay

    gamma = (0.5, 0.25)
    batch = _rollout([[0, 1], [1, 0]], [[1, 0], [0, 1]], [[1, 2], [4, 8]])
    first = _pgx_replay.decisions(batch[:1], gamma, None)
    current = (jnp.array([[4], [5]]), jnp.array([[104], [105]]))
    buffer = _pgx_replay.DecisionBuffer(
        max_size=4, sample_batch_size=4, data_sample=first, last_obs=current
    ).insert(first)
    assert not any(turn.ready.any() for turn in first.extra)
    second = _pgx_replay.decisions(batch[1:], gamma, buffer)
    buffer = buffer.insert(second)
    # Only one complete decision per player. Their next observations are still
    # outside the ring, and the two players must read different environments.
    # A callback reading the buffer directly gets the same eligible decisions.
    sample = buffer.sample(KEY, with_next_obs=True)
    assert all(turn.ready.all() for turn in sample.extra)
    unique = buffer.sample(KEY, with_replacement=False, batch_size=3)
    assert unique.next_observation is None
    for turn in unique.extra:
        np.testing.assert_array_equal(turn.ready, [True, False, False])
    for i, expected in enumerate([(0, 0, 3.0, 4), (101, 11, -4.0, 105)]):
        row = sample.view_transposed[i]
        for value, want in zip(
            (row.observation, row.action, row.reward, row.next_observation),
            expected,
            strict=True,
        ):
            np.testing.assert_array_equal(value, want)
        np.testing.assert_array_equal(row.extra.steps, 2)

    # First game ends with player 0 winning. Second game times out: never
    # bootstrap its pending decisions from an auto-reset observation.
    end = _rollout(
        [[0, 1]],
        [[1, 0]],
        [[1, 1]],
        terminated=[[True, False]],
        truncated=[[False, True]],
    )
    closed = _pgx_replay.decisions(end, gamma, buffer)
    for turn in closed.extra:
        np.testing.assert_array_equal(turn.ready, [[True, False]])
    assert closed.reward[0][0, 0] == 1.0
    assert closed.reward[1][0, 0] == -4.25  # -4 + .25 * -1 on the opponent's move
    assert closed.action[1][0, 0] == 12
    assert closed.extra[1].steps[0, 0] == 2

    # The write wraps round. The previous open decisions must not leak into
    # either reset; the same player can also take consecutive turns.
    buffer = buffer.insert(closed)
    reset = _rollout([[0, 0]], [[0, 0]], [[2, 3]])
    next_rows = _pgx_replay.decisions(reset, gamma, buffer)
    np.testing.assert_array_equal(next_rows.extra[0].ready, True)
    np.testing.assert_array_equal(next_rows.extra[1].ready, False)
    np.testing.assert_array_equal(next_rows.extra[0].steps, 1)
    np.testing.assert_array_equal(next_rows.reward[0], [[2.0, 3.0]])


def test_pgx_bootstrap_discount_and_empty_player_update():
    from jaxnasium.algorithms._pgx_replay import ObservationMask, Turn

    agent = (
        DQN(gamma=0.5, critic_kwargs={"body": Identity})
        .init_agent(KEY, PgxWrapper(_Game()))
        .agents[0]
    )
    obs = jym.AgentObservation(jnp.array([[2.0]]), jnp.ones((1, 2), bool))
    row = Transition(
        observation=obs,
        next_observation=obs,
        action=jnp.array([0]),
        reward=jnp.array([1.0]),
        terminated=jnp.array([False]),
        truncated=jnp.array([False]),
        extra=Turn(jnp.array([2]), jnp.array([True])),
    )
    value = agent.critic_target(
        obs.replace(observation=obs.observation[0], action_mask=obs.action_mask[0])
    ).max()
    assert abs(value) > 1e-4
    oracle = row.replace(
        reward=row.reward + 0.25 * value, terminated=jnp.array([True]), extra=None
    )
    updated = agent.update_params(row)
    assert eqx.tree_equal(
        updated.optimizer_state, agent.update_params(oracle).optimizer_state
    )
    # A player with no completed decisions has no batch. Momentum and Polyak
    # averaging must not change state, even after a previous nonzero gradient.
    empty = row.replace(extra=Turn(jnp.array([0]), jnp.array([False])))
    assert eqx.tree_equal(updated.update_params(empty), updated)
    idle = agent.update_normalizer(
        empty.replace(extra=ObservationMask(jnp.array([False])))
    )
    assert eqx.tree_equal(idle.normalizer, agent.normalizer)
    # A short sample without replacement can have padding after valid rows.
    padding = empty.replace(reward=jnp.array([1000.0]))
    mixed = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), row, padding)
    assert eqx.tree_equal(
        agent.update_params(mixed).optimizer_state, updated.optimizer_state
    )


def test_idle_first_player_does_not_freeze_other_players_exploration():
    from jaxnasium.algorithms.dqn import DQNAgent

    class ExtraTurns(_Game):
        def init(self, key):
            return super().init(key)._replace(current_player=jnp.array(1))

        def step(self, state, action, key):
            return (
                super().step(state, action, key)._replace(current_player=jnp.array(1))
            )

    class ReportSchedule(DQNAgent):
        def get_action(self, key, observation, deterministic=False, epsilon=0.0):
            return jnp.asarray(epsilon < 0.5, dtype=jnp.int32)

    trainer = DQN(
        agent_type=ReportSchedule,
        num_envs=1,
        total_timesteps=2,
        update_every=1,
        num_updates=1,
        warmup_steps=2,
        batch_size=2,
        replay_buffer_size=4,
        callbacks=(),
        critic_kwargs={"body": Identity},
    )
    env = jym.LogWrapper(PgxWrapper(ExtraTurns()))
    team, _ = trainer.train(KEY, env)
    assert [
        int(jym.tree.get_first(a.optimizer_state, "count")) for a in team.agents
    ] == [0, 2]
    env = jym.VecEnvWrapper(env)
    obs, state = env.reset(jax.random.split(KEY, 1))
    _, batch = trainer.collect_rollout(team, env, (state, obs, KEY))
    assert batch.action[1][0, 0] == 1


def test_pgx_dqn_preserves_forwarding_agent_and_trainer_hooks():
    from jaxnasium.algorithms.dqn import DQNAgent

    class ForwardAgent(DQNAgent):
        def update_normalizer(self, batch):
            return super().update_normalizer(batch)

    class ForwardTrainer(DQN):
        def _update_agent(self, key, agent, buffer):
            assert isinstance(buffer, TransitionBuffer)
            return super()._update_agent(key, agent, buffer)

    trainer = ForwardTrainer(
        agent_type=ForwardAgent,
        total_timesteps=4,
        num_envs=2,
        update_every=4,
        num_updates=1,
        replay_buffer_size=8,
        batch_size=4,
        warmup_steps=4,
        callbacks=(),
        critic_kwargs={"body": Identity},
    )
    team, _ = trainer.train(KEY, jym.LogWrapper(PgxWrapper(_Game())))
    for player in team.agents:
        assert int(player.normalizer.obs.count) == 4
        assert int(jym.tree.get_first(player.optimizer_state, "count")) == 1
