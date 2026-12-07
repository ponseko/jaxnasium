import equinox as eqx
import jax
import optax
from jaxtyping import PyTree


def _is_single_agent(x) -> bool:
    return jax.tree.structure(x) == jax.tree.structure(0)


class Schedule(eqx.Module):
    """A simple wrapper around optax schedules to allow for per-agent schedules in multi-agent settings.
    Is either a constant value or a linear schedule from start to end over the course of training."""

    start: float | PyTree
    end: float | PyTree | None
    transition_steps: int

    def __call__(self, count):
        if self.end is None:
            return self.start

        def _linear_or_constant(start, end):
            if end is None:
                return optax.constant_schedule(start)
            return optax.linear_schedule(start, end, self.transition_steps)

        # If either start or end is not multi-agent, do not map that parameter
        if _is_single_agent(self.start):
            return jax.tree.map(
                lambda end: _linear_or_constant(self.start, end)(count),
                self.end,
                is_leaf=lambda x: x is None,
            )
        if _is_single_agent(self.end):
            return jax.tree.map(
                lambda start: _linear_or_constant(start, self.end)(count), self.start
            )

        return jax.tree.map(
            lambda start, end: _linear_or_constant(start, end)(count),
            self.start,
            self.end,
        )
