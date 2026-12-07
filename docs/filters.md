# Filtered transformations

Filtered operations extending those already found in Equinox ([transformations](https://docs.kidger.site/equinox/api/transformations/))

Equinox's `eqx.filter_jit` and `eqx.filter_vmap` accept any pytree: array leaves are
traced, all other leaves (functions, Python scalars, ...) are static. Jaxnasium adds a few
helpers in the same style. The benefit here is that e.g. an `eqx.Module` holding an activation function can be
carried through a scan or averaged into a target network.

```python
import jaxnasium as jym

# Scan an agent (an eqx.Module with non-array leaves) over minibatches
agent, _ = jym.filter_scan(
    lambda agent, minibatch: (agent.update_params(minibatch), None), agent, minibatches
)

# Soft target-network update
critic_target = jym.filter_polyak_update(critic, critic_target, tau=0.005)
```

::: jaxnasium.filter_scan

::: jaxnasium.filter_polyak_update
