# Integration with PhosKinTime

A neural term cannot be written as SBML. Three routes are open; the PhosKinTime
maintainers and the owner decide.

| | (a) JAX path | (b) distilled inputs | (c) diagnostic |
|---|---|---|---|
| Idea | rebuild the model in Diffrax and add the neural term | tabulate learned rates as `[[inputs]]` | use \(g_\phi\) to propose mechanism changes |
| Stays SBML | no | yes | yes |
| Fit, profiles, bundles | need work | work | work |
| Applies to | both models | neural ODE only | UDE |
| Effort | high | low to medium | low, plus a frozen-\(\theta\) mode |

## Why distillation suits only the neural ODE

\(\hat k_\phi\) and \(\hat s_\phi\) depend on time alone, so tabulating them loses only
interpolation accuracy. \(g_\phi(x,t)\) depends on the state; freezing it along one
trajectory removes the feedback that perturbation predictions need.

## Gate for option (a)

With \(g_\phi\equiv 0\), trajectories must match roadrunner within a stated tolerance
on several parameter vectors before any training.

!!! note
    PhosCrosstalk's mechanistic model is not PhosKinTime's, so fitted weights and
    \(\theta\) do not transfer. PhosKinTime's code was not read while writing this.

Required inputs and trade-offs are detailed in
[INTEGRATION.md](https://github.com/bibymaths/phoscrosstalk/blob/main/handover/INTEGRATION.md).
