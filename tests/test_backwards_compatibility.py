import warnings
from dataclasses import replace

import equinox as eqx
import pytest

from jaxnasium.algorithms import DQN, PPO, SAC
from jaxnasium.algorithms.architectures import MLP
from jaxnasium.algorithms.core import (
    CategoricalHead,
    NormalHead,
    TanhNormalHead,
    default_action_head,
    default_obs_encoder,
)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_utils_init_imports():
    from jaxnasium.algorithms.utils import (  # noqa: F401
        Schedule,
        Transition,
        TransitionBuffer,
    )
    from jaxnasium.algorithms.utils.experimental import (  # noqa: F401
        create_batched_grid_search,
        create_batched_random_search,
    )


def deprecated(alg, **kwargs):
    """Creates an `alg`, which should warn once, and point to this file."""
    with pytest.warns(FutureWarning) as record:
        trainer = alg(**kwargs)
    assert [r.filename for r in record] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # already converted: no new warning or change
        assert replace(trainer) == trainer
    return trainer


@pytest.mark.parametrize("alg, normal", [(PPO, NormalHead), (SAC, TanhNormalHead)])
def test_actor_kwargs(alg, normal):
    old = {
        "obs_architecture_1d": MLP,
        "discrete_output_layer": CategoricalHead,
        "assume_independent_output": True,
    }
    heads = {"continuous": normal, "discrete": CategoricalHead}
    assert deprecated(alg, actor_kwargs=old).actor_kwargs == {
        "obs_network_spec": eqx.Partial(default_obs_encoder, architecture_1d=MLP),
        "output_network_spec": eqx.Partial(default_action_head, **heads),
    }
    assert len(old) == 3  # the user's dict is not modified


@pytest.mark.parametrize(
    "alg, old, expected",  # (rollout_length, critic updates, actor updates) as in v0.1
    [
        (SAC, {"critics_num_updates": 8}, (16, 8, 1)),
        (SAC, {"actor_num_updates": 4, "num_envs": 64}, (2, 16, 4)),
        (DQN, {"num_updates": 2}, (32, 2, None)),
        (DQN, {"update_every": 64, "num_envs": 16}, (4, 8, None)),
    ],
)
def test_update_arguments(alg, old, expected):
    t = deprecated(alg, **old)
    num_actor_updates = getattr(t, "num_actor_updates", None)
    assert (t.rollout_length, t.num_critic_updates, num_actor_updates) == expected
