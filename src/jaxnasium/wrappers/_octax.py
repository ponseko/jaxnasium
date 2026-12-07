from typing import Any

import jax
import numpy as np
from jaxtyping import PRNGKeyArray

from jaxnasium._environment import Observation, TEnvState, TimeStep
from jaxnasium._spaces import Box, Discrete, Space

from ._wrappers import Wrapper


class OctaxWrapper(Wrapper):
    """
    Wrapper for [Octax](https://github.com/riiswa/octax) CHIP-8 environments.

    Octax stores its frames as `(frame_skip, width, height)`; observations are transposed
    to the channels-last image layout `(height, width, frame_skip)`, as the other suites.

    **Arguments:**

    - `_env`: Octax environment.
    """

    _env: Any

    @staticmethod
    def _to_image(obs):
        """Transpose `(frame_skip, width, height)` frames to `(height, width, frame_skip)`."""
        return obs.transpose(2, 1, 0)

    def reset(self, key: PRNGKeyArray) -> tuple[Observation, TEnvState]:
        state, obs, _info = self._env.reset(key)
        return self._to_image(obs), state

    def step(self, key: PRNGKeyArray, state: Any, action: int) -> tuple[TimeStep, Any]:
        state_step, obs, reward, terminated, truncated, info = self._env.step(
            state, action
        )
        timestep_step = TimeStep(
            observation=self._to_image(obs),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        timestep, state = self.auto_reset(key, timestep_step, state_step)
        return timestep, state

    @property
    def observation_space(self) -> Space:
        display = self._env.cached_reset_state.display  # (width, height)
        shape = (*reversed(display.shape), self._env.frame_skip)
        with jax.ensure_compile_time_eval():
            return Box(
                low=np.zeros(shape, dtype=display.dtype),
                high=np.ones(shape, dtype=display.dtype),
                shape=shape,
                dtype=display.dtype,
            )

    @property
    def action_space(self) -> Discrete:
        return Discrete(self._env.num_actions)
