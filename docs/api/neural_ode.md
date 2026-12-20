# Neural latent-rate ODE

Two networks replace the data-derived rates `k_act(t)` and `s_prod(t)` of the
mechanistic model, either with `theta` frozen or trained jointly with it.

- Specification: [handover/SPEC.md](../../handover/SPEC.md), Part 1.
- Code: `handover/src/phoscrosstalk_hybrid/node/`. Entry point:
  `run_neural_latent_rate_refinement`.
- `phoscrosstalk.neuralODE`, `phoscrosstalk.neural_ode` and
  `phoscrosstalk.neural_reports` re-export it.
