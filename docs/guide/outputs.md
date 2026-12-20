# Outputs and bundles

=== "Neural ODE (`<outdir>/neural_ode/`)"

    | File | Content |
    |---|---|
    | `neural_latent_rates.tsv`, `.npz` | data-derived and learned rates |
    | `neural_fit_timeseries.tsv` | fitted and observed values |
    | `neural_fit_timeseries_dense.tsv` | dense trajectory |
    | `neural_training_losses.tsv` | loss and every term per logged step |
    | `neural_metadata.json` | settings, weights, initial and final loss |
    | `joint_refined_theta.npz` | joint mode only |
    | `neural_ode_bundle/` | network weights, metadata, `theta` |

=== "UDE (`<outdir>/`)"

    | File | Content |
    |---|---|
    | `pinn_metadata.json` | dimensions, settings, final loss terms |
    | `theta_opt.npy` | fitted parameters |
    | `pinn_fit_timeseries.tsv` | fitted and observed values |
    | `pinn_residuals.tsv`, `pinn_residual_summary.tsv` | \(g_\phi\) on the dense trajectory |
    | `pinn_loss_components.tsv` | final loss terms |
    | `pinn_bundle/` | network weights, metadata, `theta` |

!!! warning "Bundles are not self-contained"
    They hold weights, sizes and `theta`, but not the data, network matrices, rate
    functions, mechanism name or solver settings. Keep those to re-evaluate a model.
