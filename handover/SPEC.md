# Specification of the two hybrid models

Reference implementation: `src/phoscrosstalk_hybrid/`. Integration options: [INTEGRATION.md](INTEGRATION.md).

| Part | Model | Form | Package |
|---|---|---|---|
| 1 | neural latent-rate ODE | `dx/dt = f_mech(x, theta, t; k_hat(t), s_hat(t))` | `node` |
| 2 | universal differential equation (`ude`, formerly "PINN") | `dx/dt = f_mech(x, theta, t) + g_phi(x, t)` | `ude` |

**The former "PINN" is a UDE.** Every training loss integrates the ODE numerically. There is no collocation or
residual-only loss term, so nothing was separated out of the hand-over.

Both share the mechanistic model (Part 1, section 3), the state layout and the `theta` layout. Section numbers
restart in each part. Neither model is validated: no full training on real data has been run.

## Part 1. Neural latent-rate ODE (`node`)

Derived from the code in `src/phoscrosstalk_hybrid/node/`, `src/phoscrosstalk_hybrid/core/`, and, for input
assembly, from `phoscrosstalk/main.py` and `config.toml` at commit 5baae9b.

**Status.** The model is not validated. No full training on real data was run. Tests show that the refactored code
behaves like the code at 5baae9b on small synthetic inputs, not that the model is scientifically sound.

### 1. What the model is

The mechanistic ODE (section 3) is driven by two external vector functions, `k_act(t)` (protein activation rate,
length K) and `s_prod(t)` (protein synthesis rate, length K). Mechanistically they are fixed functions of the data.
The neural stage replaces both with the outputs of two small networks and leaves every other equation unchanged. It
runs after a mechanistic fit: it needs a parameter vector `theta_best`.

It is a neural ODE in the sense that a network output enters the right-hand side and the loss is differentiated
through the numerical solve. The networks do **not** take the ODE state as input. They are functions of time only
(through `t` and the mechanistic rates at `t`), so they are learned time-dependent forcings, not a learned vector field.

#### 1.1 Networks

Feature vector, shape `(1 + 2K,)`:

    x(t) = [ clip(t / t_max, 0, 1),  max(k_act(t), 0),  max(s_prod(t), 0) ]

`t_max` is the last time of the union of the protein and mRNA grids (1.0 if that is not positive).

Two independent `equinox.nn.MLP`s, one for `k_act` and one for `s_prod`, each: input `1+2K`, output `K`, `depth`
hidden layers of `width` units, softplus hidden activation, linear last layer with bias, float64. Each output is

    rate_hat = softplus(mlp(x) * out_scale) + 1e-8

where `out_scale` is a trainable K-vector initialised to ones. Each network sees the rates of all proteins, so the
output for protein i can depend on every protein. No network or graph structure constrains the MLPs; the graph
matrices enter only through the mechanistic right-hand side. The architecture is tied to K, so a trained network
cannot be transferred to a different protein set.

Inside the ODE the outputs replace `k_act(t)` and `s_prod(t)`; the right-hand side then applies the same smooth
positive part to them as to the mechanistic rates.

#### 1.2 Modes

| | frozen (`learn_theta = false`) | joint (`learn_theta = true`) |
|---|---|---|
| trained | network weights | network weights and theta |
| theta used | `theta_best` | `clip(theta, xl, xu)` if the problem has `xl`/`xu` |
| initial theta | - | `theta_best` |
| extra loss terms | none | theta prior, trajectory prior |

### 2. State, names and parameters

#### 2.1 State

    y = [ R_rna (K), S (K), A (K), Kdyn (M), p (N) ]        dimension 3K + M + N

| block | meaning | index i maps to |
|---|---|---|
| `R_rna` | latent mRNA level (fold-change scale) | `proteins[i]`; observed by the mRNA row with the same symbol |
| `S` | protein signalling state | `proteins[i]` |
| `A` | protein abundance | `proteins[i]`; observed by rows of the data file without a site |
| `Kdyn` | kinase activity | `kinases[i]`; `kin_to_prot_idx[i]` is the protein of the same name, or -1 |
| `p` | relative phosphosite signal | `sites[i]`, labelled `Protein_Residue`; `site_prot_idx[i]` is its protein |

`proteins` is the sorted set of proteins that have at least one phosphosite row. `sites` keeps data-row order.
`kinases` is sorted by name.

The **kinase drive** is `R @ (observed or simulated sites)`, with `R = K_site_kin.T` row-normalised to sum 1
(`R` here is a matrix `(M, N)`, unrelated to `R_rna`). It enters twice: in `s_prod(t)` (from data, section 5) and as
the substrate feedback `u_sub` on `Kdyn` (from the simulated state).

#### 2.2 theta layout

`core.mechanisms.decode_theta`; length `2K + 2 + 3M + N + 4`.

| block | length | transform | default bounds (`core.bounds.create_bounds`, natural scale) |
|---|---|---|---|
| `k_deact` | K | exp | 1e-5 to 2 |
| `d_deg` | K | exp | 1e-5 to 0.5 |
| `beta_g`, `beta_l` | 1, 1 | exp | 1e-5 to 3 |
| `alpha` | M | exp | 0.01 to 10 |
| `kK_act` | M | exp | 1e-5 to 3 |
| `kK_deact` | M | exp | 1e-5 to 3 |
| `k_off` | N | exp | 1e-5 to 5 |
| `gamma_S_p, gamma_A_S, gamma_A_p, gamma_K_net` | 4 | `2 tanh(raw)` | raw in [-gmax, gmax] |

Log entries are clipped to [-20, 10] before `exp`. `theta` and `xl`/`xu` are in the transformed (log or raw) space.
`gmax` is 3.0 when `create_bounds` is called without a bounds section; the `[bounds]` section overrides it, and the
`gamma_abs_max` default in `core/config.py` is 2.0. `gamma_A_p` is decoded but unused.

### 3. Mechanistic model f_mech

Source: `core/mechanisms.py::make_rhs`. Constants: `eps = 1e-8`.

Helpers:

    pos(x)    = 0.5 (x + sqrt(x^2 + 1e-12)) - 0.5e-6           smooth max(x, 0)
    norm(X)_i = sqrt( (sum_j |X_ij|)^2 + eps^2 )               row L1 scale
    sig       = logistic function

Inputs: matrices `Cg`, `Cl` (N x N), `K_site_kin` (N x M), `R` (M x N), `L_alpha` (M x M), index maps
`site_prot_idx`, `kin_to_prot_idx`, `prev_site_idx`, masks `receptor_mask_prot` (K), `receptor_mask_kin` (M).

Shared quantities:

    k = pos(k_act(t)),  s = pos(s_prod(t))
    u(t) = sig(t / 0.1)                                        receptor stimulus
    q = pos(p) / (1 + pos(p))
    c = tanh( beta_g (Cg q)/norm(Cg) + beta_l (Cl q)/norm(Cl) )        per site
    F = exp(c)                                                 crosstalk factor
    mq_g, mc_g = sum of q, of c, over the sites of protein g, divided by sqrt(n_g^2 + eps^2)
    h = gamma_S_p mq + mc + receptor_mask_prot u

**mRNA**

    rho    = sqrt( pos(k_deact) pos(d_deg) + eps )                       per protein
    kp     = pos(k) + eps
    g      = sqrt( (gamma_S_p^2 + gamma_A_S^2 + gamma_K_net^2)/3 + eps )
    lambda = max( 0.5 log((max kp + eps)/(min kp + eps)),  g/(1+g) )     one scalar
    dR_rna = rho (exp(lambda tanh(h)) - R_rna)

**Signalling and abundance**

    dS = k sig(h) (1 - S) - k_deact S
    dA = pos( s (1 + 0.5 tanh(gamma_A_S (S - 0.5))) ) - d_deg A

**Kinase activity**

    u_sub = (R q)/norm(R)
    u_net = -(L_alpha Kdyn)/norm(L_alpha)
    U_m   = u_sub + gamma_K_net u_net + gamma_A_S S[prot(m)] (0 if unmapped) + receptor_mask_kin u
    dKdyn = kK_act (b + (1 - b) sig(U)) (1 - Kdyn) - kK_deact Kdyn

Basal floor `b_m`, from theta and network support:

    e = kK_act / (kK_act + kK_deact + eps)
    bmin = max(1e-6, 0.25 quantile(e, 0.1))
    bmax = min(max(bmin + eps, 0.75 quantile(e, 0.9)), 0.95)
    sup_m = sum_n |K_site_kin[n,m]| + sum_n |R[m,n]|
    rsup  = mean over all M kinases of (sup where receptor kinase else 0); mean(sup) if there is no receptor kinase
    bonus = min( (bmax - bmin) rsup/(mean(sup) + eps), bmax )
    w     = sup + bonus receptor_mask_kin
    b     = bmin + (bmax - bmin) w / (max w + eps)

**Phosphosites**

    k_on = pos( (K_site_kin (alpha Kdyn)) / norm(K_site_kin) )
    gate = 1                                                   "dist"
         = (q_prev/(0.1 + q_prev + eps)) (1 - q)   or  1 - q for a first site      "seq"
         = 1 / (1 + mq[protein of site])                       "rand"
    a    = pos( A[protein of site] / (abundance_max + eps) )
    v    = pos( k_on F gate (1 + 0.5 a) )
    dp   = v/(1 + v) - k_off pos(p)

"Previous site" in `seq` means the previous data row of the same protein (`compute_prev_site_idx`), not the previous
residue position.

Consequences that follow from these equations:

* `R_rna` feeds back into nothing. mRNA data constrain other states only through shared parameters and `k_act`.
* `s_prod` acts only on `A`, and `A` acts on `p` only through the factor `1 + 0.5 a`.
* `k_act` acts on `S` (hence `A`, `Kdyn`, `p`) and, through `lambda`, on `R_rna`.
* The `rna_relax` argument of `make_rhs` is accepted and not used.

### 4. Loss

Trajectories are saved on `t_all`, the sorted union of the protein grid `t` and the mRNA grid `t_rna`.
Simulated values used in the loss: `P = clip(p, 0, inf)`, `A = clip(A, 0, abundance_max)`, `R = clip(R_rna, 0, 20)`.
`T_obs` is the number of unique protein times.

| term | formula | weight key | code default when run through `load_config` |
|---|---|---|---|
| `phospho` | `sum W_data (P - P_data)^2 / (N T)` | `data_weight_phospho` | 1.0 |
| `abundance` | `sum W_data_prot (A[prot_idx_for_A] - A_data)^2 / (K_obs T)`; 0 without data | `data_weight_abundance` | 1.0 |
| `mrna` | `sum W_mrna (R[matched] - rna)^2 / (n_matched T_rna)`; 0 without data | `data_weight_mrna` | 1.0 |
| `k_act_prior` | `sum (k_hat(t_obs) - k_act(t_obs))^2 / (K T_obs)` | `prior_weight_k_act` | 1.0 |
| `s_prod_prior` | `sum (s_hat(t_obs) - s_prod(t_obs))^2 / (K T_obs)` | `prior_weight_s_prod` | 1.0 |
| `theta_prior` (joint) | `sum (theta - theta_best)^2 / dim`, theta clipped, transformed space | `prior_weight_theta` | 10.0 |
| `trajectory_prior` (joint) | `mean (y(t_all) - y_mech(t_all))^2` over every state and time, unweighted | `prior_weight_traj` | 0.1 |

The total is the weighted sum. Denominators are entry counts, not weight sums. If the total is not finite or the solve
does not report success, the total becomes the constant 1e6. Non-finite individual terms are reported as 1e6.

**Reference solve staging (joint mode).** Before the loss is built, the mechanistic ODE is solved once with
`theta_best` and the mechanistic rates on `t_all`, with the same solver settings. Non-finite entries are set to 0. The
result is a constant in the loss. The solve status is not checked.

**Solver.** Diffrax `Tsit5`, `PIDController(rtol, atol)`, `dt0`, `max_steps`, `RecursiveCheckpointAdjoint` in the
loss, `throw=False`. No jump times are passed, so discontinuities of piecewise-constant forcing are left to the step
controller.

**Initial state.** `R_rna` = first mRNA value per protein, clipped to [0, 10], or 1; `S` = 0; `A` = first abundance
value clipped to [0, abundance_max], and 0 for proteins without abundance data; `Kdyn` = 0; `p` = first phosphosite
value, clipped at 0.

### 5. Input assembly

The entry point takes prepared arrays. At 5baae9b `main.py` built them as follows. Parts marked (removed) are not in
`core/` and must be supplied by the host.

1. (removed) If a kinase-site or TF table is given, pre-filter the data CSV to sites named in the kinase table plus all
   rows of proteins named as kinases (and of TF sources/targets when `include_tfs_as_proteins`); filter mRNA rows to
   model proteins and TF sources/targets.
2. `core.data_io.load_site_data`: columns `Protein` or `GeneID`, `Psite` or `Residue`, values `v1..` or `x1..`. Rows
   with a site are phosphosites; rows without are abundance (averaged per protein, only for proteins with sites).
3. Time grids from `[time]`: protein and phosphosite grids must be equal. `load_rna_data` for mRNA.
4. `load_tf_network` and `build_tf_prot_weights`: matrix `(K, n_genes)`, summed edge weights from source gene to
   target protein, not normalised.
5. Optional crosstalk TSV restricts the site list.
6. `apply_scaling(mode=scale_mode)` on phosphosite and abundance data; NaN to 0. mRNA is not scaled.
7. (removed) Loss weights, computed from the unscaled data. `W[i,t] = w_entity[i] w_time[t]`, each factor scaled to
   mean 1. Scheme `uniform`: `w_time = 1`; `early_emphasis(_moderate)`: `exp(-log(c) t / median(t))`, c = 2 (1.5);
   `late_emphasis`: `exp(+log 2 t / median(t))`; `flat_no_noise`: all weights 1. Except in `flat_no_noise`,
   `w_entity = clip(1/(sigma^2 + 1e-4), 0.1, 20)` with `sigma = sqrt(mean(diff(log1p(clip(x, 1e-3, inf)))^2) + 1e-8)`.
8. `build_C_matrices_from_db`: `Cg` from the two PTM SQLite databases, score `0.8 (r1 + r2)/200` (maximum per pair);
   `Cl[i,j] = exp(-|pos_i - pos_j| / length_scale)` for two sites of one protein. Both row-normalised.
9. `K_site_kin`: `load_kinase_site_matrix` (maximum weight per pair), else `build_kinase_site_from_kea` (distinct PMID
   counts, row-normalised), else the identity. `R` = its transpose, row-normalised.
10. `L_alpha`: graph Laplacian from the unified kinase graph if given and `lambda_net > 0`, else zeros.
11. Receptor masks from `[model] receptors` and `receptor_kinases`.
12. `core.derived_rates.make_k_act_fn(t_rna, rna, tf_weights, K, interp_mode, protein_self_rna_idx)` and
    `make_s_prod_fn(t, P_scaled, R, kin_to_prot_idx, K, M, s_prod_fn_type, interp_mode)`. `main.py` passed no basal or
    scale arguments, so the function defaults apply (`k_act`: bounded, 1.0, 2.0; `s_prod`: basal 0.1, scale 2.0)
    whatever the `[derived_rates]` basal/scale keys say. The self-mRNA fallback for proteins without TF input was only
    enabled with `include_tfs_as_proteins`.
13. (removed) mRNA initial value per protein: first mRNA column clipped to [0, 20], default 1.
14. `match_rna_to_model_proteins` by exact symbol.
15. (removed) `theta_best` from the mechanistic multistart fit, and the mechanistic simulation used by the residual
    report. No mechanistic fitter is part of this hand-over; only its bounds are.

The `problem` argument needs attributes `Cg, Cl, K_site_kin, R, L_alpha, site_prot_idx, kin_to_prot_idx,
receptor_mask_prot, receptor_mask_kin` and, for clipping in joint mode, `xl, xu`.

### 6. Training

* Seed: `PRNGKey(neural_cfg.seed)` initialises the networks. There is no other randomness in the code (no
  mini-batches). Bit-for-bit reproducibility across machines or library versions was not tested.
* Optax route (`use_optax = true`): `clip_by_global_norm(grad_clip)` (if > 0), then `adabelief` (default), `adamw`,
  `adam`, `adan`, `radam`, `nadam`, `nadamw`, `lion` or `sgd` (`momentum`, `nesterov`). Constant `learning_rate`, no
  schedule. `weight_decay` applies to `adamw`, `adan`, `nadamw`, `lion`. Non-finite gradient entries are set to 0.
  Exactly `steps` updates; no early stopping.
* `optax_loop = "python"` (live logging) or `"scan"` (one compiled `lax.scan`).
* L-BFGS polish (`lbfgs_polish`, `lbfgs_steps`, default off): Optimistix `LBFGS` (`lbfgs_rtol`, `lbfgs_atol` 1e-8,
  `lbfgs_history_length` 10, `lbfgs_use_inverse` true), in chunks of `print_every` steps. It stops early only if the
  loss becomes non-finite.
* `use_optax = false`: Optimistix `GradientDescent(learning_rate)` with `rtol = atol = 1e-100`, `max_steps = steps`.

Settings (code default in `core/config.py`; value in `config.toml` at 5baae9b):

| key | code | config.toml |
|---|---|---|
| `width`, `depth` | 32, 2 | 128, 4 |
| `steps`, `learning_rate` | 500, 1e-3 | 500, 1e-3 |
| `learn_theta` | false | true |
| `optimizer`, `optax_loop` | adabelief, python | adabelief, scan |
| `seed` | 0 | 42 |
| `rtol`, `atol`, `dt0`, `max_steps` | 1e-5, 1e-7, 0.01, 65536 | 1e-4, 1e-6, 0.02, 4096 |
| `save_dense`, `dense_n_points` | true, 200 | true, 500 |
| `mechanism`; `s_prod_fn` | dist; softplus | rand; bounded |

`config.toml` also had `enabled = false`.

### 7. Outputs

The entry point returns `(ts, ys, model, loss_history, time_history)`: `ts` = unique protein times; `ys` has `P_sim
(N, T)`, `A_sim (K, T)`, `xs (T, 3K+M+N)` and, with mRNA data, `R_sim (K, T_rna)` on `R_time`. `model` is a
`NeuralRateGenerator`, or in joint mode a `JointNeuralMechanisticModel` (`.neural`, `.theta`).

Files in `<outdir>/neural_ode/`:

| file | content / columns |
|---|---|
| `neural_latent_rates.tsv` | `rate_type, entity, time, mechanistic_prior, neural_learned, difference`; `k_act` rows on `t_rna` if given, `s_prod` rows on the protein grid |
| `neural_latent_rates.npz` | `t_obs, t_kact, proteins, k_act_mechanistic, s_prod_mechanistic, k_act_neural, s_prod_neural` |
| `neural_fit_timeseries.tsv` | `time, entity_type (phosphosite, abundance, mrna), entity, value_neural, value_observed` |
| `neural_fit_timeseries_dense.tsv` | `time, entity_type (phosphosite, abundance), entity, value, series_type` (if `save_dense`) |
| `neural_training_losses.tsv` | `step, neural_loss_total, neural_loss_phospho, neural_loss_abundance, neural_loss_mrna, neural_loss_k_act_prior, neural_loss_s_prod_prior, neural_loss_theta_prior, neural_loss_traj_prior` |
| `neural_metadata.json` | settings, weights, initial and final loss and terms |
| `joint_refined_theta.npz` | joint only: `theta_best, theta_refined, delta_theta` |
| `neural_ode_bundle/neural_ode_model.eqx` | the two networks (`NeuralRateGenerator` leaves) |
| `neural_ode_bundle/neural_ode_bundle_meta.json` | `K, width, depth, in_size, learn_theta, theta_dim, bundle_format_version` (1) |
| `neural_ode_bundle/theta_refined.npy` | clipped refined theta (joint) or `theta_best` (frozen) |

With `jaxpr_out_dir`, a report of the loss function is also written.

Plot functions (not called by the entry point): `save_neural_ode_plots` (`neural_ode_training_loss.png`,
`neural_ode_step_time.png`, `neural_ode_trajectories.png`, `neural_ode_latent_heatmap.png`, `neural_fit_<protein>.png`);
`plot_neural_ode_overlay` (`neural_overlay_<protein>.png`); `save_neural_ode_residuals` (`neural_residuals.tsv`:
`entity_type, entity, protein, time, value_observed, value_neural, residual_neural, value_mechanistic,
residual_mechanistic`); `plot_neural_residuals` (`neural_residuals_heatmap_phospho.png`, needs seaborn;
`neural_vs_mech_residuals.png`).

### 8. Assumptions

* The mechanistic fit `theta_best` is a sensible starting point and prior.
* Protein and phosphosite observations share one time grid, and columns of the data match the sorted unique values of
  `t` one to one.
* The data are on a scale compatible with the model (`p` can only approach a bounded range, since influx is below 1).
* Site labels are `Protein_Residue` and protein names contain no underscore (plots and residual tables split on the
  first one).
* JAX runs in float64. `core.mechanisms` switches this on at import.

### 9. Known failure modes and quirks

These are preserved deliberately; none was fixed.

1. A failed or non-finite solve gives the constant 1e6. Its gradient carries no information, so training can stall
   while reporting completion. Check `final_loss` and the terms.
2. The bundle is not self-contained: it lacks `t_max`, names, mechanism, network matrices, the rate functions and
   solver settings. All are needed to evaluate the loaded networks.
3. `load_neural_ode_bundle` returns the networks only, also for joint runs; theta comes from the `.npy`.
4. In joint mode theta is clipped inside the loss (no gradient outside the bounds) and the stored leaf may lie outside
   them; `model.theta` is returned unclipped, the written `theta_refined` is clipped.
5. `latent_activations` is wrong for `depth != 2`. With `scan=True` the middle layers are stored stacked, so the
   result has shape `(depth - 1, width)` and the layers are applied in parallel, not in sequence (empty at depth 1).
6. `save_neural_ode_plots` raises `TypeError` in the latent heatmap when `k_act_init_vals`, `s_prod_init_vals` and
   `t_protein` are all given (observed at depth 2: image shape `(width, 1, T)`), before the per-protein plots are
   drawn. `main.py` did not pass the two rate arrays to this function.
7. In the Python Optax loop only every `print_every`-th step and the last one enter the history, and `step` is the row
   index, not the optimiser step. The scan loop records every step and returns no per-step times. L-BFGS adds one row
   per chunk. History losses from Optax are evaluated before the update of that step.
8. L-BFGS is restarted at every chunk, so its curvature history is lost every `print_every` steps.
9. With `use_optax = false` the history is empty; the losses file has two rows, and `optimizer`, `grad_clip` and
   `lbfgs_polish` are ignored.
10. The loss plot draws a "curriculum boundary" line at the midpoint; there is no curriculum. The trajectory plot shows
    only model curves, for the first five sites and proteins.
11. `neural_metadata.json` describes the Python loop in `optimizer_note` also for scan runs, and `steps` excludes
    L-BFGS steps.
12. The loss history is module-global: concurrent runs in one process are not supported.
13. The rate priors are unclipped at the observed times (loss, export) and clipped at zero inside the ODE. This differs
    only for rate transforms that can be negative (`linear`).
14. `u(0) = 0.5`: the receptor stimulus is already half on at time zero.
15. The bounds come from the caller; in joint mode without `xl`/`xu` theta is unconstrained apart from the decode clips.
16. In the old pipeline the neural rate curves never appeared in the overlay plots: `main.py` looked them up under keys
    that `ys` does not have.
17. Time enters the networks as `t / t_max`, linear in time. With grids from seconds to many hours most early points are
    nearly identical in this feature.

### 10. Module map

| module | content |
|---|---|
| `node/model.py` | `LatentRateMLP`, `NeuralRateGenerator`, `JointNeuralMechanisticModel`, rate closures, forward simulation |
| `node/loss.py` | rate priors, frozen and joint loss factories, reference solve |
| `node/training.py` | optimisers, Optax loops, L-BFGS polish, loss history |
| `node/io.py` | bundle save/load, TSV/NPZ/JSON export, residual table |
| `node/plotting.py` | all PNG plots |
| `node/refine.py` | `run_neural_latent_rate_refinement` |

### 11. Verification

* Golden tests in `handover/tests/` against outputs of 5baae9b on synthetic 3-protein inputs: frozen and joint, Optax and
  Optimistix routes (rtol 1e-7, atol 1e-10).
* A one-off comparison with 5baae9b (not kept as a test): frozen with the scan loop, and joint `seq` with the Python
  loop, both with L-BFGS polish and dense export. Result arrays, TSV/NPZ/JSON/bundle files and PNGs were byte-identical;
  the loss jaxprs were identical after removing object addresses.
* Not run: training on real data, the `jax` GPU backend, long runs.

### 12. References

* R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud. Neural Ordinary Differential Equations. arXiv:1806.07366.
  Checked: title and authors on the arXiv abstract page.
* P. Kidger, C. Garcia. Equinox (neural networks in JAX via callable PyTrees and filtered transformations).
  arXiv:2111.00254. Checked: authors on the arXiv abstract page.
* Ch. Tsitouras. Runge-Kutta pairs of order 5(4) satisfying only the first column simplifying assumption. Computers &
  Mathematics with Applications 62(2), 770-775, 2011. doi:10.1016/j.camwa.2011.06.002. Checked: Crossref record.
* Zhuang et al. AdaBelief optimizer. arXiv:2010.07468. Checked: arXiv abstract page.

## Part 2. Universal differential equation (`ude`)

Code: `handover/src/phoscrosstalk_hybrid/ude/`. This text describes what the code does. It is derived from the code, not from design intent.

**Status.** The model is not validated. No full training on real data has been run. The golden tests only show that the refactor did not change the numbers.

### 1. What it is (and why it is not a PINN)

A universal differential equation:

    dx/dt = f_mech(x, theta, t) + g_phi(x, t)

`f_mech` is a mechanistic ODE and `g_phi` a neural network. Both `theta` and `phi` are fitted together, by integrating this ODE and comparing the solution with data.

The model was called "PINN" in this repository. It has no physics-informed loss: every data term integrates the ODE with diffrax, and the one neural-specific term penalises only the size of the correction (or of the weights). There is no collocation point and no ODE-residual term. In code and prose it is now `ude`.

Legacy names are kept so that configs, bundles and consumers do not change: the `[pinn]` TOML section, `lambda_pinn`, the `pinn_*` files, directories and columns, the `f_pinn_reg` loss name, the keyword arguments `pinn_model`, `pinn_cfg` and `pinn_residuals`, the returned keys (`pinn_model`, `mode = "pinn"`) and the `[pinn]` log prefix. `phoscrosstalk.pinn` and `phoscrosstalk.compare_bundles` are re-export shims.

| Module | Contents |
|---|---|
| `config.py` | `[pinn]` defaults and validation |
| `model.py` | `UDEAugmentation` (`g_phi`) |
| `rhs.py` | `make_ude_rhs` |
| `loss.py` | `make_ude_loss_fn` |
| `training.py` | `train_adam`, `polish_lbfgs` |
| `pipeline.py` | `run_ude_pipeline` (entry point) |
| `io.py` | outputs and model bundle |
| `plotting.py` | plots of one fit |
| `compare.py` | comparison with a neural ODE bundle |
| `utils.py` | state labels, parameter count |

### 2. State

`K` proteins, `M` kinases, `N` phosphosites.

    x = [R_rna (K), S (K), A (K), Kdyn (M), p (N)],   dim = 3K + M + N

| Block | Meaning | Mapping |
|---|---|---|
| `R_rna` | latent mRNA / transcriptional state | per protein; compared with mRNA data where gene symbol equals protein name |
| `S` | protein signalling state | per protein; not observed |
| `A` | protein abundance | per protein; compared with abundance data for the proteins in `prot_idx_for_A` |
| `Kdyn` | kinase activity | per kinase; `kin_to_prot_idx[m]` is the protein with the kinase's name, or -1; not observed |
| `p` | phosphosite signal | per site; `site_prot_idx[n]` is its protein; compared with phosphosite data |

The kinase drive is the quantity inside `f_mech` that sets `dKdyn`: `K_drive = basal + (1 - basal) * sigmoid(U)`, with `U` built from site occupancies (through `R`), the kinase graph (`L_alpha`), the kinase's own protein state `S`, and a receptor stimulus.

### 3. Mechanistic part

See "3. Mechanistic model f_mech" in Part 1. It is `core.mechanisms.make_rhs` with mechanism `dist`, `seq` or `rand`. `theta` has length `2K + 2 + 3M + N + 4`.

Two points that matter here:

- `k_act(t)` and `s_prod(t)` are fixed forcing functions built from data (section 8), not fitted.
- `rna_relax` is passed through but not used by `make_rhs`, which derives the RNA relaxation rate from `k_deact` and `d_deg`. `abundance_max` scales abundance in the phosphorylation flux; it is not a clip on the state.

### 4. Neural part

    g_phi(x, t) = clip( MLP_phi([x, t]) * tanh(s), -10, 10 )      (elementwise)

- `MLP_phi`: `eqx.nn.MLP` with input size `dim + 1`, output size `dim`, `depth` hidden layers of width `width_size`, activation `tanh` (default), `relu`, `gelu`, `silu`, `softplus` or `elu`, linear output, biases, float64.
- `s`: learned vector of length `dim`, initialised as `0.01 * N(0, 1)`, so `tanh(s)` is small at the start.
- The clamp is the module constant 10. It bounds each component of the added derivative.
- `t` is the raw solver time, in the units of the data's time points. It is not normalised.
- The correction is added to every block, `R_rna`, `S`, `A`, `Kdyn` and `p`. Nothing keeps states positive or in [0, 1].
- Initialisation key: `jax.random.PRNGKey([pinn] seed)`, split into an MLP key and a gate key.

### 5. Loss

One ODE solve per evaluation, from `t0 = min` to `t1 = max` of the union of the phospho and mRNA time grids, saved on that union grid. `theta` is first clipped to its bounds `[xl, xu]`.

    total = w_phospho f1 + w_abundance f2 + w_reg f3 + w_mrna f4 + lambda_pinn f_pinn_reg

With `sigma_row` the population standard deviation over time of each observed row (1 if it is at most 1e-6), and residuals `(sim - obs) / sigma_row` (no mean-centring):

| Term | Definition |
|---|---|
| `f1` | `sum(W_data * r_p^2) / P.size`; `p_sim` clipped to `>= 0` |
| `f2` | `sum(W_data_prot * r_A^2) / A.size`; `A_sim` clipped to [0, 5]; 0 without abundance data |
| `f3` | `(reg_lambda * sum(theta^2) + lambda_net * alpha' L_alpha alpha) / len(theta)`; `alpha = exp(clip(log_alpha, -20, 10))`; the network part only if `lambda_net > 0` |
| `f4` | `sum(W_data_mrna * r_R^2) / rna.size`; `R_sim` clipped to [0, 20]; 0 without matched mRNA |
| `f_pinn_reg`, `residual_l2` | mean over saved times of `sum_i g_phi(x(t_j), 0)_i^2` (time input fixed at 0; summed, not averaged, over states) |
| `f_pinn_reg`, `param_l2` | sum of squares of all network arrays (gates included) divided by their number; no dependence on the trajectory |

`f_pinn_reg` is reported unweighted.

**Priors and penalties.** There are no other priors. `f3` pulls every `theta` entry towards 0 (on the log scale for rates, raw for the gammas) and smooths `alpha` over the kinase graph. Box bounds come from `core.bounds.create_bounds` with the `[bounds]` section.

**Failed solves.** Non-finite terms are replaced by 1e3. `total` is set to 1e3 if the solution is non-finite or the solver did not succeed. That value carries no useful gradient.

**Weights and coefficients.**

| Setting | Source | Fallback in `run_ude_pipeline` | `core.config.load_config` default |
|---|---|---|---|
| `w_phospho`, `w_abundance`, `w_reg`, `w_mrna` | `[loss_weights]` | 1 each | 1 each |
| `reg_lambda`, `lambda_net` | `[optimisation]` | 1e-4 | 1e-4 |
| `lambda_pinn` | `[pinn]` | 0.1 | 0.1 |
| `regularize` | `[pinn]` | `residual_l2` | `residual_l2` |

The repository's `config.toml` at commit `5baae9b` overrode some of these: `abundance = 5.0`, `mrna = 2.0`, `lambda_pinn = 0.5`.

### 6. Training

One start. `theta0 = (xl + xu) / 2`; the network is initialised from `seed` (default 0). That is the only random draw in the fit. Determinism across hardware or library versions was not checked.

**Adam.** `optax.chain(clip_by_global_norm(grad_clip), adam(learning_rate))`, jointly on `(theta, phi)`, with `grad_clip = 1.0` (clipping off if `<= 0`), `learning_rate = 1e-3`, `max_steps = 500`. Non-finite gradient entries are set to 0. There is no schedule, no early stopping and no best-iterate tracking. History rows are written every `print_every` (50) steps and at the last step; each holds the loss at the parameters before that step's update.

**L-BFGS polish.** `optimistix.LBFGS` (`lbfgs_rtol = 1e-6`, `lbfgs_atol = 1e-6`, `lbfgs_history_length = 10`), reverse mode. It runs `lbfgs_polish_steps` steps (default 50; `<= 0` skips it) in chunks of `print_every`; each chunk restarts the L-BFGS memory, and all chunks run even if one converged. `theta` is optimised as `u = logit(clip((theta - xl)/(xu - xl), 1e-6, 1 - 1e-6))` and mapped back by `xl + (xu - xl) * sigmoid(u)`; `phi` is unconstrained. The result is kept without checking that it improved on Adam.

The final `theta` is clipped to the bounds.

**Solver.** `[solver] ode_solver`, `ode_adjoint`, `dt0`, `max_steps`, `root_find_max_steps`; adaptive PID step control with `rtol`/`atol` from `[pinn]` (1e-8 each by default, which takes precedence over `[solver]`).

### 7. Outputs and bundle

After training, the fit is integrated again on `[simulation] dense_n_points` (200) uniform points from `t[0]` to `t[-1]`.

| File in `outdir` | Contents |
|---|---|
| `pinn_metadata.json` | `run_mode`, `K`, `M`, `N`, `state_dim`, `theta_dim`, scalar `[pinn]` settings (`pinn_config`), final `f1`..`f4`, `f_pinn_reg`, `total_loss` |
| `theta_opt.npy` | fitted `theta` |
| `pinn_params/pinn_params.npz` | network array leaves `leaf_0`, ... |
| `pinn_loss_components.tsv` | one row: `f1 f2 f3 f4 f_pinn_reg total_loss` |
| `pinn_fit_timeseries.tsv` | `entity_type entity site protein time value_sim value_obs series_type` (`phosphosite` and `protein` rows; no mRNA rows) |
| `pinn_residuals.tsv` | `time state_block entity state_index state_label signed_residual abs_residual`: `g_phi` on the dense trajectory, at the true time |
| `pinn_residual_summary.tsv` | `state_block entity mean_abs max_abs`, sorted by `max_abs` |
| `pareto_front.npz`, `pareto_stats.tsv` | stubs for the old dashboard: `F = [f1..f4]`, `X = theta`, `J = f1+f2+f3+f4+f_pinn_reg` (all unweighted) |
| `pinn_residuals.png`, `pinn_loss_trajectory.png`, `pinn_fit_comparison.png` | plots (first 20 sites in the last) |
| `pinn_bundle/pinn_model.eqx` | `eqx.tree_serialise_leaves` of the network |
| `pinn_bundle/pinn_bundle_meta.json` | `state_dim K M N width_size depth activation output_clamp theta_dim bundle_format_version` (1) |
| `pinn_bundle/theta_opt.npy` | copy of `theta` |

`load_ude_model_bundle(bundle_dir)` returns the tuple `(model, theta_opt, meta)`. It rebuilds the network from the metadata and loads the weights. The bundle does not contain the data, the network matrices, the rate functions, the mechanism name, the bounds or the solver settings, so it cannot reproduce a trajectory on its own. The loss history is not written to a table.

`compare.plot_model_comparison(pinn_dir, neuralode_dir, output_dir)` plots the two `theta` vectors, the loss components and the fitted series. `scripts/compare_pinn_neuralode_bundles.py <outdir>` calls it.

### 8. How the inputs were assembled

From `phoscrosstalk/main.py` and its helpers at commit `5baae9b`. Much of this assembly code is not part of the UDE package.

1. If kinase-site or TF networks were given, the phospho/protein table was first filtered to their entities (and the mRNA table to model proteins and TF genes).
2. `load_site_data` gave sites, proteins, `site_prot_idx`, positions, `Y` (sites x time) and abundance. Time grids came from `[time]`; phospho and protein grids had to be equal. An optional `crosstalk_tsv` filtered sites further.
3. `P = apply_scaling(Y, scale_mode)` (`none`, per-row min-max, or log1p then min-max), NaN to 0; abundance likewise.
4. Weights (`weighting.build_weight_matrices`, computed from the unscaled data): `W = outer(w_entity, w_time)`, each vector normalised to mean 1. `w_entity = 1/(sigma^2 + 1e-4)` clipped to [0.1, 20], where `sigma^2` is the mean squared first difference of `log1p(max(x, 1e-3))` plus 1e-8. `w_time` is 1 for `uniform`; the emphasis schemes use `exp(-/+ log(strength) * t / median(t))` with strength 2 (1.5 for `early_emphasis_moderate`). `flat_no_noise` makes everything 1.
5. `Cg`: symmetric matrix from the PTM SQLite tables `intra_pairs` and `inter_pairs`, entry `0.8 * (score1 + score2) / 200` (maximum over duplicates). `Cl[i, j] = exp(-|pos_i - pos_j| / length_scale)` for two sites of one protein. Both row-normalised.
6. `K_site_kin` (sites x kinases) from a `Kinase, Site, weight` TSV (maximum weight per pair), or from a KEA table, or the identity. `R` is its transpose, rows normalised to sum 1.
7. `L_alpha = D - A` from the unified kinase graph pickle (`weight_mean` edges), if given and `lambda_net > 0`; else zeros.
8. Receptor masks from `[model] receptors` and `receptor_kinases`.
9. `k_act(t)`: TF-weighted mRNA (`W[target, TF] = sum of edge weights`), interpolated in time, then the bounded transfer with basal 1 and scale 2; constant 1 without mRNA or TF network. In `include_tfs_as_proteins` mode a protein without TF input uses its own mRNA.
10. `s_prod(t)`: `R @ P` summed over the kinases belonging to each protein, interpolated, then `[derived_rates] s_prod_fn` with basal 0.1 and scale 2.
    Bounded transfer: `u = z/(1+|z|)`; `basal * (1 + scale*u/(1+u+1e-6))` for `u >= 0`, else `basal / (1 + scale*|u| + 1e-6)`.
    Interpolation is `[time] interpolation`. `main.py` passed none of the `basal`, `scale`, `preprocess`, `tau` or clip settings, so those `[derived_rates]` keys had no effect.
11. mRNA rows were matched to proteins by exact symbol; `R_data0` is the first mRNA time point (1 for unmatched proteins).

**Initial state.** `R_rna` = first column of `R_data0` clipped to [0, 10] (1 without it); `S = 0`; `A` = first abundance value clipped to [0, 5] (0 for unobserved proteins); `Kdyn = 0`; `p` = first scaled phospho value clipped to `>= 0`.

**After the fit**, `main.py` wrote the outputs a second time, saved plots again under `pinn_plots/` (without the residual heatmap, because the result dict has no residuals), and ran the downstream analyses through `NetworkProblem._simulate_pinn`. That glue is not part of this package.

### 9. Assumptions

- Data are non-negative signals on the scale set by `scale_mode`; simulated states are compared with them directly.
- Mechanistic structure plus an additive correction of at most 10 per state per unit time is enough to describe the dynamics.
- One start from the middle of the bounds is adequate. There is no multistart or uncertainty estimate.
- The first observation of each series is the initial condition, although the first mRNA time can be later than the first phospho time.
- Network matrices and rate forcings are fixed and correct.

### 10. Known failure modes and quirks

Found by reading the code. They are preserved, not fixed.

**Modelling**

1. `s_prod(t)` is built from the phosphosite data that are being fitted, and `k_act(t)` from mRNA data that are also fitted by `f4`. The fit is therefore not a prediction from independent inputs.
2. The network can change every state, including the unobserved `S` and `Kdyn`. A good fit does not identify `theta`, and the split between `f_mech` and `g_phi` depends on `lambda_pinn`.
3. No positivity or upper bound on states. Clipping in the loss hides excursions (negative `p`, `A` above 5, `R_rna` above 20) and gives them zero gradient.
4. `t` is not normalised (the old docstring said it was). Times in the hundreds enter the first layer beside states of order 1. The effect on training was not measured.
5. The `residual_l2` penalty evaluates the network at `t = 0` for every saved state, while the ODE uses the true time. Time-dependent corrections away from 0 are not penalised as applied.
6. The penalty is sampled only at observation times, and is summed over states, so its strength relative to the data terms grows with model size.

**Code**

7. `output_clamp` is accepted by the network constructor and stored in the bundle, but the forward pass always uses 10.
8. `[pinn] optimizer`, `verbose` and `use_max_machine_threads` are not read. The repository config asked for `adabelief`; Adam was used.
9. `lbfgs_polish_steps` is not in the `[pinn]` defaults, so 50 polish steps run unless it is set.
10. `[pinn]` values are validated only when `enabled` is true.
11. **Training fails with the default solver settings.** `core.config.load_config` defaults `[solver] ode_adjoint`
    to `forward`, which cannot be differentiated in reverse mode: `run_ude_pipeline` raises `ValueError` at the
    first Adam step (run through the pipeline on a two-site toy problem). Set `ode_adjoint` to `recursive` or
    `checkpoint`. The neural ODE is unaffected; it fixes its own adjoint.
12. `theta` is not projected during Adam. Outside the bounds the clip inside the loss gives zero gradient, so an entry can stay there until the final clip.
13. L-BFGS has no handling of non-finite gradients, unlike the Adam loop.
14. `pinn_fit_timeseries.tsv` does not interpolate. `value_sim` is taken at the first dense grid point at or after the observation time; with 200 points over a long range, early observations are compared with much later states. `pinn_fit_comparison.png` draws the dense curve, so it is not affected.
15. The dense re-simulation does not check the solver status. Its initial state treats infinities differently from the loss.
16. Exceptions in the final loss evaluation, dense simulation, parameter save, bundle save and plots are logged and swallowed. A run can finish with missing or NaN outputs.
17. Bundle metadata takes `width_size`, `depth` and `activation` from the config, not from the network.
18. The `protein` column is the part of the site name before the first `_`.
19. `notebooks/13_pinn_universal_ode_mode.ipynb` shows `bundle['pinn_model']`; the loader returns a tuple. It also passes `output_clamp`, which has no effect (item 7).
20. In the comparison plot, the neural ODE's `f3` column is its `k_act` prior loss, and the two models normalise their terms differently. The bars are not comparable as they stand.

**Observed while writing the golden tests** (on their synthetic 3-protein inputs)

21. **The L-BFGS polish can do nothing without saying so.** It restarts every `print_every` steps, and one Optimistix
    step is one line-search trial. On these inputs the first 22 trials were rejected, so any chunk of 22 or fewer
    returned its starting point. Compare the loss before and after the polish. The neural ODE polish (Part 1) chunks the
    same way; it was not tested for this.
22. **The failed-solve penalty (1e3) is lower than real losses seen on these inputs (about 2082)**, so a failed solve
    can look like an improvement to a line search, with zero gradient.
23. The initial state and the loss clip abundance at a hard-coded 5.0, whatever `abundance_max` is.

### References

Each was checked on the day of writing by retrieving its record and reading the title and authors.

- C. Rackauckas, Y. Ma, J. Martensen, C. Warner, K. Zubov, R. Supekar, D. Skinner, A. Ramadhan, A. Edelman. "Universal Differential Equations for Scientific Machine Learning." arXiv:2001.04385. (arXiv abstract page)
- M. Raissi, P. Perdikaris, G. E. Karniadakis. "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations." Journal of Computational Physics 378, 686-707 (2019). doi:10.1016/j.jcp.2018.10.045. Cited for what a PINN is. (Crossref record for the DOI)
- P. Kidger. "On Neural Differential Equations." arXiv:2202.02435. (arXiv abstract page)
- P. Kidger, C. Garcia. "Equinox: neural networks in JAX via callable PyTrees and filtered transformations." arXiv:2111.00254. (arXiv abstract page)
