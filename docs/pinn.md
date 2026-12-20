# Universal differential equation (formerly "PINN")

`dx/dt = f_mech(x, theta, t) + g_phi(x, t)`: the mechanistic model plus a
bounded neural correction, integrated numerically in every training loss. It is
not a physics-informed neural network.

- Specification: [handover/SPEC.md](../handover/SPEC.md), Part 2.
- Code: `handover/src/phoscrosstalk_hybrid/ude/`. Entry point:
  `run_ude_pipeline`.
- `phoscrosstalk.pinn` re-exports it under the old names. Config keys (`[pinn]`),
  output files and the bundle layout keep their old names.

The code's default `[solver] ode_adjoint = "forward"` makes training fail; set it
to `recursive`.
