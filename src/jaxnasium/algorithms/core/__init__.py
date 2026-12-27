from jaxnasium._internal._deprecate import raise_if_removed_from_core

from ._buffer import (
    PrioritizedTransitionBuffer as PrioritizedTransitionBuffer,
    TransitionBuffer as TransitionBuffer,
)
from ._checkpointing import load_agent as load_agent, save_agent as save_agent
from ._distributions import EpsilonGreedy as EpsilonGreedy
from ._initialization import (
    DEFAULT_BIAS_INIT as DEFAULT_BIAS_INIT,
    DEFAULT_WEIGHT_INIT as DEFAULT_WEIGHT_INIT,
    POLICY_HEAD_WEIGHT_INIT as POLICY_HEAD_WEIGHT_INIT,
    VALUE_HEAD_WEIGHT_INIT as VALUE_HEAD_WEIGHT_INIT,
    ZERO_INIT as ZERO_INIT,
    set_weight_bias as set_weight_bias,
)
from ._input_output import (
    CategoricalHead as CategoricalHead,
    NormalHead as NormalHead,
    PyTreeObsSpaceNetwork as PyTreeObsSpaceNetwork,
    PyTreeOutputNetwork as PyTreeOutputNetwork,
    QHead as QHead,
    TanhDeterministicHead as TanhDeterministicHead,
    TanhNormalHead as TanhNormalHead,
    default_action_head as default_action_head,
    default_obs_encoder as default_obs_encoder,
)
from ._logging import (
    Callback as Callback,
    mean_episode_returns as mean_episode_returns,
    pretty_print_network as pretty_print_network,
    print_returns as print_returns,
    progress_bar as progress_bar,
    scan_callback as scan_callback,
)
from ._multi_agent import MultiAgentWrapper as MultiAgentWrapper
from ._normalization import Normalizer as Normalizer
from ._q_values import QValue as QValue
from ._scan import (
    scan_minibatch_epoch as scan_minibatch_epoch,
    scan_transitions as scan_transitions,
)
from ._schedule import Schedule as Schedule
from ._transition import (
    Transition as Transition,
    n_step_to_cumulative_single_step as n_step_to_cumulative_single_step,
)

# Backwards compatibility
CategoricalLayer = CategoricalHead
NormalLayer = NormalHead
TanhNormalLayer = TanhNormalHead
QLayer = QHead


def __getattr__(name: str):
    raise_if_removed_from_core(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
