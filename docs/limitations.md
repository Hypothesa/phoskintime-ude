# Limitations

- **Not validated on real data.**
- **Size.** Tested on a 16-state model. PhosKinTime network models can have several
  hundred states; training them has not been tried and may be slow or run out of memory.
- **PEtab subset.** Version 1, one SBML model. No pre-equilibration, steady-state
  measurements, per-measurement noise or observable parameters. Unsupported input is
  refused.
- **Events.** Only PhosKinTime's kind of "store a value at time T" event.
- **Priors** are not used: the parameters do not move.
- **Trust.** Loading a model generates and runs Python code from its SBML file.
- **`sbmlode` is pinned** to 0.3.4, the version PhosKinTime 0.7.1 uses.
