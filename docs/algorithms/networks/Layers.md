# PyTree Layers

The pieces that make [agent networks](Networks.md) work on composite (PyTree) observation
and action spaces. The input/output modules build one sub-network per space in the tree; the
output layers turn a body's features into a distribution or Q-values for a single space.

## Input

::: jaxnasium.algorithms.core.PyTreeObsSpaceNetwork
    options:
        members:
            - __init__
            - __call__
            - with_params

::: jaxnasium.algorithms.core.default_obs_encoder

## Output

::: jaxnasium.algorithms.core.PyTreeOutputNetwork
    options:
        members:
            - __init__
            - __call__
            - with_params

::: jaxnasium.algorithms.core.default_action_head

## Heads

These are the per-space heads built by `PyTreeOutputNetwork`, and can be swapped through the
`output_network_spec` argument of the [agent networks](Networks.md)
(e.g. `eqx.Partial(default_action_head, continuous=TanhNormalHead)`).

::: jaxnasium.algorithms.core.CategoricalHead
    options:
        members:
            - __call__
            - with_params

::: jaxnasium.algorithms.core.NormalHead
    options:
        members:
            - __call__
            - with_params

::: jaxnasium.algorithms.core.TanhNormalHead
    options:
        members:
            - __call__
            - with_params

::: jaxnasium.algorithms.core.QHead
    options:
        members:
            - __call__
            - with_params
