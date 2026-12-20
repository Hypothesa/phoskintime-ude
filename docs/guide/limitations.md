# Limitations and known defects

These are properties of the reference implementation. It reproduces the earlier
code exactly, so none has been changed.

## Before you train

!!! danger "UDE training fails with the default solver settings"
    `ode_adjoint = "forward"` raises `ValueError` in reverse mode. Set it to
    `"recursive"`.

!!! warning "Inputs are derived from the fitted data"
    \(s_{\text{prod}}(t)\) comes from the phosphosite series being fitted.

## Universal differential equation

- The L-BFGS polish restarts every `print_every` steps and can return its starting
  point without saying so. Compare the loss before and after.
- The failed-solve value \(10^3\) can be lower than a real loss.
- `output_clamp` is ignored; the clamp is always 10.
- The `residual_l2` penalty evaluates the network at \(t=0\).
- Abundance is clipped at 5 in the initial state and loss, whatever `abundance_max` is.
- `pinn_fit_timeseries.tsv` takes the next dense-grid point instead of interpolating.
- `[pinn] optimizer`, `verbose` and `use_max_machine_threads` are not read.

## Neural latent-rate ODE

- `latent_activations` is wrong for `depth` other than 2.
- `save_neural_ode_plots` raises `TypeError` in the latent heatmap when both rate
  priors and `t_protein` are given.
- The loss history is module-global, so runs in one process must not overlap.
- L-BFGS is restarted at every chunk.

The full list is in Part 1 and Part 2 of the
[specification](https://github.com/bibymaths/phoscrosstalk/blob/main/handover/SPEC.md).
