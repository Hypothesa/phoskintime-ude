# Quickstart

`handover/example.py` runs both models on the synthetic sample data with very small
settings. It demonstrates the calls; the fitted numbers mean nothing.

```bash
PYTHONPATH=handover/src uv run python handover/example.py example_out
```

The two entry points are:

=== "Neural latent-rate ODE"

    ```python
    from phoscrosstalk_hybrid.node import run_neural_latent_rate_refinement

    ts, ys, model, loss_history, time_history = run_neural_latent_rate_refinement(
        problem=problem,          # network matrices and bounds
        theta_best=theta_best,    # from a mechanistic fit you supply
        neural_cfg=cfg.neural_ode,
        k_act_fn=k_act_fn,
        s_prod_fn=s_prod_fn,
        ...,
    )
    ```

=== "Universal differential equation"

    ```python
    from phoscrosstalk_hybrid.ude import run_ude_pipeline

    cfg.solver.ode_adjoint = "recursive"   # required, see Limitations
    result = run_ude_pipeline(cfg, dims=dims, ..., outdir="results")
    ```

Full signatures are in the [API reference](../api/index.md).
