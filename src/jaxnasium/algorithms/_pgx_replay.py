"""DQN replay for Pgx games with a separate policy per player."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .core import Transition, TransitionBuffer
from .core._multi_agent import to_per_agent


class ObservationMask(eqx.Module):
    """Only attached to a raw batch for the normalizer update."""

    acted: Array


class DecisionBuffer(TransitionBuffer):
    """The live observations follow the latest rows at the write seam."""

    last_obs: tuple

    def __init__(self, *, last_obs, **kwargs):
        super().__init__(**kwargs)
        self.last_obs = last_obs

    def sample(
        self,
        key: PRNGKeyArray,
        with_replacement: bool = True,
        batch_size: int | None = None,
        with_next_obs: bool = False,
    ) -> Transition:
        """Return completed decisions per player. Padding has extra.ready=False."""
        return sample(
            self,
            key,
            self.last_obs,
            with_replacement=with_replacement,
            batch_size=batch_size,
            with_next_obs=with_next_obs,
        )


class Turn(eqx.Module):
    """Elapsed environment steps since the action, and whether it can be replayed."""

    steps: Array
    ready: Array


def apply_if_any(mask, state, update):
    """Preserve the entire state, including optimizer counters, on empty batches."""
    arrays, static = eqx.partition(state, eqx.is_array)
    result = jax.lax.cond(
        mask.any(), lambda: eqx.filter(update(), eqx.is_array), lambda: arrays
    )
    return eqx.combine(result, static)


def _choose(mask, new, old):
    """Select whole observations along the leading environment/batch axis."""

    def select(x, y):
        return jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)

    return jax.tree.map(select, new, old)


def decisions(
    rollout: Transition, gamma, buffer: TransitionBuffer | None
) -> Transition:
    """Store a decision at its closing step, including rewards on opponents' turns.

    Each row carries the latest decision forward until the player acts again or
    the game ends. The last row of the ring also carries unfinished decisions
    into the next rollout. Only completed rows may be sampled.
    """
    previous = (
        None
        if buffer is None
        else buffer.data[buffer.insert_position - 1].view_transposed
    )
    acted = rollout.info["pgx_acting_player"]
    following = rollout.info["current_player"]
    batch = rollout.without_log_info()

    def player_rows(i, player, discount):
        if previous is None:
            first = player[0]
            obs, action, reward = jax.tree.map(
                jnp.zeros_like, (first.observation, first.action, first.reward)
            )
            steps = jnp.zeros_like(reward, dtype=jnp.int32)
        else:
            prev = previous[i]
            obs, action, reward = prev.observation, prev.action, prev.reward
            steps = jnp.where(prev.extra.ready | prev.truncated, 0, prev.extra.steps)

        def advance(carry, inputs):
            obs, action, reward, steps = carry
            t, starts, returns = inputs
            obs = _choose(starts, t.observation, obs)
            action = _choose(starts, t.action, action)
            continuing = jnp.where(steps > 0, reward + discount**steps * t.reward, 0)
            reward = jnp.where(starts, t.reward, continuing)
            steps = jnp.where(starts, 1, jnp.where(steps > 0, steps + 1, 0))
            # On a time limit the next observation is a reset, not a bootstrap.
            ready = (steps > 0) & (t.terminated | (returns & ~t.truncated))
            pending = jnp.where(ready | t.truncated, 0, steps)
            return (obs, action, reward, pending), (
                obs,
                action,
                reward,
                Turn(steps, ready),
            )

        _, (obs, action, reward, turn) = jax.lax.scan(
            advance, (obs, action, reward, steps), (player, acted == i, following == i)
        )
        return player.replace(observation=obs, action=action, reward=reward, extra=turn)

    discounts = to_per_agent(gamma, batch.structure)
    return Transition.from_transposed(
        tuple(
            player_rows(i, player, discounts[i])
            for i, player in enumerate(batch.view_transposed)
        )
    )


def sample(
    buffer: TransitionBuffer,
    key,
    last_obs,
    *,
    with_replacement=True,
    batch_size=None,
    with_next_obs=True,
) -> Transition:
    """Sample uniformly from each player's completed decisions."""
    size = buffer.sample_batch_size if batch_size is None else batch_size

    def draw(player, key, latest):
        ready = player.extra.ready.ravel()
        if with_replacement:
            cumulative = jnp.cumsum(ready)
            count = cumulative[-1]
            # Empty streams yield a placeholder batch and skip the optimizer.
            ranks = jax.random.randint(key, (size,), 0, jnp.maximum(count, 1))
            indices = jnp.where(
                count > 0, jnp.searchsorted(cumulative, ranks, side="right"), 0
            )
        else:
            # When too few rows are ready, the remaining slots carry ready=False.
            scores = jax.random.uniform(key, ready.shape)
            indices = jax.lax.top_k(jnp.where(ready, scores, -jnp.inf), size)[1]
        t, env = jnp.divmod(indices, buffer.num_vec_envs)
        rows = player[t, env]
        if not with_next_obs:
            return rows
        following = (t + 1) % buffer.max_size_per_env
        # The next row after a completed non-terminal decision starts a new
        # decision by the same player. At the write seam use the live observation.
        next_obs = _choose(
            following == buffer.insert_position,
            jax.tree.map(lambda x: x[env], latest),
            jax.tree.map(lambda x: x[following, env], player.observation),
        )
        return rows.replace(next_observation=next_obs)

    players = buffer.data.view_transposed
    keys = jax.random.split(key, len(players))
    return Transition.from_transposed(
        tuple(
            draw(p, k, obs) for p, k, obs in zip(players, keys, last_obs, strict=True)
        )
    )
