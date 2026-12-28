"""Backwards compatibility for deprecated arguments and removed names."""

from __future__ import annotations

import dataclasses
import warnings
from typing import TYPE_CHECKING, Any

import equinox as eqx

if TYPE_CHECKING:
    from jaxnasium.algorithms import RLAlgorithm


def _warn(message: str):
    warnings.warn(message, FutureWarning, stacklevel=8)


def convert_deprecated(trainer: RLAlgorithm, *init_vars: Any) -> None:
    """Sets the current hyperparameters from deprecated ones.
    `init_vars` are `InitVar`s of the class, as passed to `__post_init__`.
    """
    init_var_names = [
        f.name
        for f in trainer.__dataclass_fields__.values()
        if f._field_type is dataclasses._FIELD_INITVAR  # type: ignore
    ]
    old = dict(zip(init_var_names, init_vars))
    _convert_logging(trainer, old.pop("log_function"), old.pop("log_interval"))
    old = {k: v for k, v in old.items() if v is not None}

    # Checked by name
    class_names = {cls.__name__ for cls in type(trainer).__mro__}
    if "SAC" in class_names:
        old_defaults = {
            "update_every": 128,
            "critics_num_updates": 16,
            "actor_num_updates": 1,
        }
        _convert_updates(trainer, old, old_defaults)
    if "DQN" in class_names:
        _convert_updates(trainer, old, {"update_every": 256, "num_updates": 8})
    if class_names & {"PPO", "PQN", "DQN", "SAC"}:  # others may use their own networks
        _convert_network_kwargs(trainer, "actor_kwargs", class_names)
        _convert_network_kwargs(trainer, "critic_kwargs", class_names)


def _convert_logging(trainer, log_function, log_interval):
    from jaxnasium.algorithms.core._logging import _legacy_callback

    if log_function is None:  # disabled all callbacks
        _warn("`log_function=None` is deprecated, use `callbacks=()` instead.")
        trainer.callbacks = ()
    elif log_function != "unset" or log_interval != "unset":
        if "unset" in (log_function, log_interval):
            raise ValueError(
                "`log_function` and `log_interval` are deprecated and only work "
                "together: use `callbacks` instead."
            )
        _warn("`log_function` and `log_interval` are deprecated, use `callbacks`.")
        log_callback = _legacy_callback(log_function, log_interval)
        trainer.callbacks = (*log_callback, *trainer.callbacks)


def _convert_updates(trainer, old, old_defaults):
    if not old.keys() & old_defaults.keys():
        return
    new_names = ("rollout_length", "utd_ratio", "policy_delay")[: len(old_defaults)]
    _warn(f"{list(old_defaults)} are deprecated, use {list(new_names)} instead.")

    current = [trainer.rollout_length * trainer.num_envs, trainer.num_critic_updates]
    if "policy_delay" in new_names:
        current.append(trainer.num_actor_updates)
    values = []
    for (name, default), new_name, value in zip(
        old_defaults.items(), new_names, current
    ):
        # Not passed: keep an earlier change (e.g. with `replace`), else use the old default
        changed = getattr(trainer, new_name) != getattr(type(trainer), new_name)
        values.append(old.get(name, value if changed else default))

    env_steps, critic_updates, *actor_updates = values
    trainer.rollout_length = max(1, env_steps // trainer.num_envs)
    trainer.utd_ratio = critic_updates / (trainer.rollout_length * trainer.num_envs)
    if actor_updates:
        trainer.policy_delay = max(1, critic_updates // actor_updates[0])


def _convert_network_kwargs(trainer, field, class_names):
    from jaxnasium.algorithms import core

    original = getattr(trainer, field, None)
    if not isinstance(original, dict):
        return
    kwargs = dict(original)

    def pop(**names: str) -> dict[str, Any]:
        """Removes the old names from `kwargs` and returns their values by new name."""
        return {new: kwargs.pop(old) for old, new in names.items() if old in kwargs}

    if architectures := pop(
        obs_architecture_1d="architecture_1d", obs_architecture_2d="architecture_2d"
    ):
        kwargs["obs_network_spec"] = eqx.Partial(
            core.default_obs_encoder, **architectures
        )
    if field == "actor_kwargs":
        pop(assume_independent_output="")  # removed option
        if heads := pop(
            discrete_output_layer="discrete", continuous_output_layer="continuous"
        ):
            normal = core.TanhNormalHead if "SAC" in class_names else core.NormalHead
            heads = {"continuous": normal, **heads}
            kwargs["output_network_spec"] = eqx.Partial(
                core.default_action_head, **heads
            )
    elif (
        "PPO" not in class_names
    ):  # Value networks (as in PPO) still uses output_layer_type as it cannot be a mapping
        kwargs |= pop(output_layer_type="output_network_spec")

    if deprecated := [k for k in original if k not in kwargs]:
        _warn(
            f"{deprecated} in `{field}` are deprecated, use `obs_network_spec` and "
            "`output_network_spec` instead."
        )
        setattr(trainer, field, kwargs)


def raise_if_removed_from_core(name: str) -> None:
    if name in ("PyTreeActionNetwork", "PyTreeQValueNetwork"):
        raise ImportError(
            f"`{name}` was replaced by `PyTreeOutputNetwork` in v0.2.0. Files copied with "
            "`jaxnasium add` in v0.1 need `jaxnasium~=0.1.4`, or should be added again."
        )
