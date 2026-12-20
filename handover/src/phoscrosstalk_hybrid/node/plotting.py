"""
PNG diagnostics for a neural-ODE run.

Matplotlib is imported inside the functions, with the ``Agg`` backend.
"""

from __future__ import annotations

import os

import jax.numpy as jnp
import numpy as np

from phoscrosstalk_hybrid.core.logger import get_logger

logger = get_logger().logger


def _pyplot():
    """Return ``matplotlib.pyplot`` with the ``Agg`` backend selected."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    from matplotlib import pyplot  # noqa: PLC0415

    return pyplot

# ---------------------------------------------------------------------------
# Training diagnostics and per-protein fits
# ---------------------------------------------------------------------------

def _save_neural_per_protein_plots(
        outdir,
        ts,
        ys,
        proteins,
        sites,
        P_scaled,
        A_scaled,
        prot_idx_for_A,
        t_protein,
        t_rna,
        rna_obs_matched,
        rna_model_prot_idx,
        k_act_init_vals,
        s_prod_init_vals,
        k_hats_obs,
        s_hats_obs,
        _plt,
):
    """Generate per-protein horizontal layout PNG files for the neural ODE outputs.

    For each protein, creates ``neural_fit_{prot}.png`` with up to three panels:

    * **mRNA / R(t)** – observed vs neural-model trajectory (when RNA data available).
    * **Protein abundance / A(t)** – observed vs neural-model trajectory.
    * **Phosphosites** – observed vs neural-model trajectory for all sites of the protein.

    When *k_act_init_vals*/*k_hats_obs* (or *s_prod_init_vals*/*s_hats_obs*) are
    provided, a bottom row of axes is added showing the mechanistic prior vs the
    neural-learned k_act and s_prod for the protein.

    Args:
        outdir: Directory to write PNG files.
        ts: Time points at which *ys* was evaluated (protein time scale).
        ys: Dict with ``"P_sim"`` ``(N, T)`` and ``"A_sim"`` ``(K, T)``.
        proteins: List of protein names.
        sites: List of phosphosite names (``"PROT_Res"`` format).
        P_scaled: Observed phosphosite data ``(N, T_protein)``.
        A_scaled: Observed protein abundance ``(n_obs, T_protein)``.
        prot_idx_for_A: Protein indices for each row of *A_scaled*.
        t_protein: Protein time points; defaults to *ts* when None.
        t_rna: RNA-specific time points (optional).
        rna_obs_matched: Matched RNA observations ``(n_matched, T_rna)`` (optional).
        rna_model_prot_idx: Protein indices for each row of *rna_obs_matched* (optional).
        k_act_init_vals: Mechanistic k_act priors ``(K, T_obs)`` (optional).
        s_prod_init_vals: Mechanistic s_prod priors ``(K, T_obs)`` (optional).
        k_hats_obs: Neural k_hat ``(T_obs, K)`` (optional).
        s_hats_obs: Neural s_hat ``(T_obs, K)`` (optional).
        _plt: Matplotlib pyplot module (already imported by the caller).
    """
    os.makedirs(outdir, exist_ok=True)

    ts_arr = np.asarray(ts)
    t_prot = np.asarray(t_protein) if t_protein is not None else ts_arr
    P_sim = np.asarray(ys.get("P_sim", np.empty((0, len(ts_arr)))))
    A_sim = np.asarray(ys.get("A_sim", np.empty((0, len(ts_arr)))))
    R_sim = np.asarray(ys["R_sim"]) if "R_sim" in ys else None

    # Determine t-axis for neural mRNA: use t_rna when available, else ts.
    t_rna_arr = np.asarray(t_rna) if (t_rna is not None and len(t_rna) > 0) else None
    t_rna_neural = t_rna_arr if t_rna_arr is not None else ts_arr

    # Determine whether k_act / s_prod bottom strip is available.
    has_rate_strip = (
            (k_act_init_vals is not None and k_hats_obs is not None)
            or (s_prod_init_vals is not None and s_hats_obs is not None)
    )
    # Determine time axis for rate strip: use t_rna for k_act, t_prot for s_prod.
    t_kact_strip = t_rna_arr if t_rna_arr is not None else t_prot
    t_sprod_strip = t_prot

    # Build site-to-protein mapping.
    site_to_prot = {}
    for s_name in (sites or []):
        parts = s_name.split("_", 1)
        site_to_prot[s_name] = parts[0]

    # Precompute site → index lookup to avoid O(N) list.index() calls.
    site_to_index: dict[str, int] = {s: i for i, s in enumerate(sites or [])}

    # Build protein → observed abundance row index mapping.
    prot_to_obs_k = {}
    if prot_idx_for_A is not None and A_scaled is not None:
        for k, p_idx in enumerate(prot_idx_for_A):
            prot_to_obs_k[int(p_idx)] = k

    # Build protein → matched RNA row index mapping.
    prot_to_rna_k = {}
    if rna_model_prot_idx is not None:
        for k, p_idx in enumerate(rna_model_prot_idx):
            prot_to_rna_k[int(p_idx)] = k

    has_rna_global = (
            rna_obs_matched is not None
            and t_rna is not None
            and len(t_rna) > 0
            and len(prot_to_rna_k) > 0
    )

    cmap10 = _plt.cm.tab10

    for p_idx, prot in enumerate(proteins):
        prot_sites = [s for s in (sites or []) if site_to_prot.get(s) == prot]
        has_rna_for_prot = has_rna_global and (p_idx in prot_to_rna_k)
        n_top_panels = (1 if has_rna_for_prot else 0) + 2  # mRNA + abundance + phospho

        # Determine grid: top row + optional bottom strip for rates.
        n_rows = 2 if has_rate_strip else 1
        n_cols = n_top_panels
        height_ratios = [4, 1.5] if has_rate_strip else [4]
        color = cmap10(p_idx % 10)

        fig, axes_grid = _plt.subplots(
            n_rows, n_cols,
            figsize=(9 * n_cols, 7 * n_rows),
            gridspec_kw={"wspace": 0.15, "height_ratios": height_ratios},
            constrained_layout=True,
            squeeze=False,
        )
        top_axes = list(axes_grid[0])
        panel_idx = 0

        # --- mRNA panel ---
        if has_rna_for_prot:
            ax_rna = top_axes[panel_idx]
            panel_idx += 1
            rna_k = prot_to_rna_k[p_idx]
            y_obs_rna = np.asarray(rna_obs_matched[rna_k], dtype=float)
            ax_rna.scatter(t_rna_arr, y_obs_rna, s=50, color=color, zorder=5, label="mRNA (obs)")
            # Overlay neural R_sim trajectory when available.
            if R_sim is not None and p_idx < R_sim.shape[0]:
                ax_rna.plot(
                    t_rna_neural, R_sim[p_idx],
                    "-", lw=2.5, color=color, alpha=0.85, label="mRNA (neural)",
                )
            ax_rna.set_title("mRNA / R(t)", fontsize=12, fontweight="bold")
            ax_rna.set_xlabel("Time (min)")
            ax_rna.set_ylabel("mRNA fold-change / R(t)")
            ax_rna.legend(fontsize=9)
            ax_rna.grid(alpha=0.25)

        # --- Protein abundance panel ---
        ax_prot = top_axes[panel_idx]
        panel_idx += 1
        if p_idx < A_sim.shape[0]:
            ax_prot.plot(ts_arr, A_sim[p_idx], "-", lw=3, color=color, label="Abundance (neural)")
        obs_k = prot_to_obs_k.get(p_idx, None)
        if obs_k is not None and A_scaled is not None:
            y_obs_A = np.asarray(A_scaled[obs_k], dtype=float)
            mask_A = np.isfinite(y_obs_A)
            if np.any(mask_A):
                ax_prot.plot(
                    t_prot[mask_A], y_obs_A[mask_A],
                    "--", lw=2, alpha=0.6, color=color, label="Abundance (obs)",
                )
                ax_prot.scatter(
                    t_prot[mask_A], y_obs_A[mask_A],
                    marker="s", s=55, alpha=0.7, color=color, edgecolors="none",
                )
        ax_prot.set_title("Protein abundance / A(t)", fontsize=12, fontweight="bold")
        ax_prot.set_xlabel("Time (min)")
        ax_prot.set_ylabel("Protein abundance")
        ax_prot.legend(fontsize=9)
        ax_prot.grid(alpha=0.25)

        # --- Phosphosites panel ---
        ax_sites = top_axes[panel_idx]
        cmap20 = _plt.cm.tab20
        if prot_sites and P_sim.shape[0] > 0:
            for si, site in enumerate(prot_sites):
                s_idx = site_to_index.get(site, -1)
                if s_idx < 0 or s_idx >= P_sim.shape[0]:
                    continue
                c = cmap20(si % 20)
                residue = site.split("_", 1)[1] if "_" in site else site
                ax_sites.plot(ts_arr, P_sim[s_idx], "-", lw=3, color=c, label=f"{residue} (neural)")
                if P_scaled is not None and s_idx < P_scaled.shape[0]:
                    y_obs_p = np.asarray(P_scaled[s_idx], dtype=float)
                    mask_p = np.isfinite(y_obs_p)
                    if np.any(mask_p):
                        ax_sites.plot(
                            t_prot[mask_p], y_obs_p[mask_p],
                            "--", lw=2, alpha=0.45, color=c,
                        )
                        ax_sites.scatter(
                            t_prot[mask_p], y_obs_p[mask_p],
                            marker="s", s=45, alpha=0.6, color=c, edgecolors="none",
                        )
        else:
            ax_sites.text(0.5, 0.5, "No phosphosites", transform=ax_sites.transAxes,
                          ha="center", va="center", fontsize=10, alpha=0.7)
        ax_sites.set_title("Phosphosites", fontsize=12, fontweight="bold")
        ax_sites.set_xlabel("Time (min)")
        ax_sites.set_ylabel("Relative signal p(t)")
        ax_sites.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0.0, frameon=True)
        ax_sites.grid(alpha=0.25)

        # --- Bottom strip: mechanistic vs neural rate priors ---
        if has_rate_strip:
            bot_axes = list(axes_grid[1])
            # k_act strip in first available bottom axis.
            ax_kact = bot_axes[0]
            if k_act_init_vals is not None and p_idx < k_act_init_vals.shape[0]:
                ax_kact.plot(t_kact_strip, k_act_init_vals[p_idx], "--",
                             lw=1.5, color="steelblue", alpha=0.8, label="k_act (mech)")
            if k_hats_obs is not None and p_idx < k_hats_obs.shape[1]:
                ax_kact.plot(t_kact_strip, k_hats_obs[:, p_idx],
                             "-", lw=2, color="steelblue", label="k_act (neural)")
            ax_kact.set_title("k_act priors", fontsize=10)
            ax_kact.set_xlabel("Time")
            ax_kact.legend(fontsize=7)
            ax_kact.grid(alpha=0.2)

            # s_prod strip in second bottom axis (if present).
            if len(bot_axes) > 1:
                ax_sprod = bot_axes[1]
                if s_prod_init_vals is not None and p_idx < s_prod_init_vals.shape[0]:
                    ax_sprod.plot(t_sprod_strip, s_prod_init_vals[p_idx], "--",
                                  lw=1.5, color="tomato", alpha=0.8, label="s_prod (mech)")
                if s_hats_obs is not None and p_idx < s_hats_obs.shape[1]:
                    ax_sprod.plot(t_sprod_strip, s_hats_obs[:, p_idx],
                                  "-", lw=2, color="tomato", label="s_prod (neural)")
                ax_sprod.set_title("s_prod priors", fontsize=10)
                ax_sprod.set_xlabel("Time")
                ax_sprod.legend(fontsize=7)
                ax_sprod.grid(alpha=0.2)

            # Hide remaining empty bottom axes.
            for ax_b in bot_axes[2:]:
                ax_b.set_visible(False)

        fig.suptitle(f"{prot} — Neural ODE fit", fontsize=14, fontweight="bold", y=1.01)
        _path = os.path.join(outdir, f"neural_fit_{prot}.png")
        fig.savefig(_path, dpi=300, bbox_inches="tight")
        _plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)

def save_neural_ode_plots(
        outdir: str,
        ts: np.ndarray,
        ys: dict,
        model,
        loss_history: list,
        time_history: list,
        *,
        proteins: list | None = None,
        sites: list | None = None,
        P_scaled: np.ndarray | None = None,
        A_scaled: np.ndarray | None = None,
        prot_idx_for_A: np.ndarray | None = None,
        t_protein: np.ndarray | None = None,
        t_rna: np.ndarray | None = None,
        rna_obs_matched: np.ndarray | None = None,
        rna_model_prot_idx: np.ndarray | None = None,
        k_act_init_vals: np.ndarray | None = None,
        s_prod_init_vals: np.ndarray | None = None,
        k_hats_obs: np.ndarray | None = None,
        s_hats_obs: np.ndarray | None = None,
) -> None:
    """Save diagnostic visualisation plots from a neural ODE training run.

    Produces the following PNG files in *outdir*:

    * ``neural_ode_training_loss.png`` – loss curve over steps (log-y).  When
      there is a curriculum boundary the midpoint is marked with a vertical
      dashed line.
    * ``neural_ode_step_time.png``     – per-step wall-clock time (ms) with a
      rolling-mean overlay (window = 20 steps).
    * ``neural_ode_trajectories.png``  – real vs model trajectories for the
      first sample, one subplot per ODE state dimension (dodgerblue = real,
      crimson = model).
    * ``neural_fit_{prot}.png``        – per-protein horizontal layout
      (mRNA | abundance | phosphosites) when *proteins* and related arrays
      are provided.

    Args:
        outdir:       Directory where PNG files are written.  Created if absent.
        ts:           ``(T,)`` array of time points.
        ys:           Dict with keys ``"P_sim"`` (``(N, T)``) and
                      ``"A_sim"`` (``(K, T)``).
        model (object): Trained Equinox neural model (unused directly; reserved for
                      future latent-state visualisation).
        loss_history: List of per-step total loss values.
        time_history: List of per-step wall-clock times (seconds).
        proteins:     Optional list of protein names for per-protein plots.
        sites:        Optional list of phosphosite names.
        P_scaled:     Optional observed phosphosite data (N, T_protein).
        A_scaled:     Optional observed abundance data (n_obs, T_protein).
        prot_idx_for_A: Optional mapping from A_scaled rows to protein indices.
        t_protein:    Optional protein time points (defaults to *ts* when absent).
        t_rna:        Optional RNA time points.
        rna_obs_matched: Optional matched RNA observations (n_matched, T_rna).
        rna_model_prot_idx: Optional protein indices for matched RNA genes.
        k_act_init_vals: Mechanistic k_act priors (K, T_obs).
        s_prod_init_vals: Mechanistic s_prod priors (K, T_obs).
        k_hats_obs:   Neural-learned k_hat at observed protein times (T_obs, K).
        s_hats_obs:   Neural-learned s_hat at observed protein times (T_obs, K).
    """
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    from matplotlib import pyplot as _plt  # noqa: PLC0415

    os.makedirs(outdir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Training loss curve                                               #
    # ------------------------------------------------------------------ #
    if loss_history:
        fig, ax = _plt.subplots(figsize=(8, 4))
        steps = np.arange(len(loss_history))
        ax.semilogy(steps, loss_history, color="steelblue", linewidth=1.2, label="total loss")

        # Mark curriculum mid-point if there are enough steps
        if len(steps) > 4:
            mid = len(steps) // 2
            ax.axvline(mid, color="gray", linestyle="--", linewidth=0.8, label="curriculum boundary")

        ax.set_xlabel("step")
        ax.set_ylabel("loss (log scale)")
        ax.set_title("Neural ODE training loss")
        ax.legend(fontsize=8)
        _plt.tight_layout()
        _path = os.path.join(outdir, "neural_ode_training_loss.png")
        fig.savefig(_path, dpi=300)
        _plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)

    # ------------------------------------------------------------------ #
    # 2. Per-step computation time                                        #
    # ------------------------------------------------------------------ #
    if time_history:
        dt_ms = np.array(time_history) * 1000.0
        fig, ax = _plt.subplots(figsize=(8, 4))
        ax.plot(dt_ms, color="steelblue", linewidth=0.8, alpha=0.6, label="step time")

        # Rolling mean overlay (window = 20)
        window = min(20, len(dt_ms))
        if window > 1:
            kernel = np.ones(window) / window
            rolling_mean = np.convolve(dt_ms, kernel, mode="valid")
            x_roll = np.arange(window - 1, len(dt_ms))
            ax.plot(x_roll, rolling_mean, color="crimson", linewidth=1.5, label=f"rolling mean (w={window})")

        ax.set_xlabel("step")
        ax.set_ylabel("time (ms)")
        ax.set_title("Neural ODE per-step wall-clock time")
        ax.legend(fontsize=8)
        _plt.tight_layout()
        _path = os.path.join(outdir, "neural_ode_step_time.png")
        fig.savefig(_path, dpi=300)
        _plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)

    # ------------------------------------------------------------------ #
    # 3. Real vs model trajectories                                        #
    # ------------------------------------------------------------------ #
    ts_arr = np.asarray(ts)
    P_sim = np.asarray(ys.get("P_sim", np.empty((0, len(ts_arr)))))
    A_sim = np.asarray(ys.get("A_sim", np.empty((0, len(ts_arr)))))

    all_states = []
    if P_sim.size > 0:
        for i in range(min(P_sim.shape[0], 5)):
            all_states.append(("P", i, P_sim[i]))
    if A_sim.size > 0:
        for i in range(min(A_sim.shape[0], 5)):
            all_states.append(("A", i, A_sim[i]))

    if all_states:
        n_panels = len(all_states)
        fig, axes = _plt.subplots(n_panels, 1, figsize=(8, 2.5 * n_panels), squeeze=False)
        for panel_idx, (label, idx, vals) in enumerate(all_states):
            ax = axes[panel_idx, 0]
            ax.plot(ts_arr, vals, color="crimson", linewidth=1.5, label=f"{label}[{idx}] model")
            ax.set_xlabel("time")
            ax.set_ylabel("value")
            ax.set_title(f"State {label}[{idx}]")
            ax.legend(fontsize=7)
        _plt.tight_layout()
        _path = os.path.join(outdir, "neural_ode_trajectories.png")
        fig.savefig(_path, dpi=300)
        _plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)

    # ------------------------------------------------------------------ #
    # 3b. Latent activation heatmap                                       #
    # ------------------------------------------------------------------ #
    if (
            hasattr(model, "latent_activations")
            and k_act_init_vals is not None
            and s_prod_init_vals is not None
            and t_protein is not None
    ):
        t_arr = np.asarray(t_protein)
        T_obs = t_arr.shape[0]
        t_max = float(t_arr[-1]) if T_obs > 0 else 1.0
        k_hidden_all = []
        s_hidden_all = []
        for ti_idx in range(T_obs):
            t_norm = jnp.array(
                [t_arr[ti_idx] / t_max], dtype=jnp.float64
            )
            k_prior = jnp.asarray(
                k_act_init_vals[:, ti_idx], dtype=jnp.float64
            )
            s_prior = jnp.asarray(
                s_prod_init_vals[:, ti_idx], dtype=jnp.float64
            )
            feats = jnp.concatenate([t_norm, k_prior, s_prior])
            k_h, s_h = model.latent_activations(feats)
            k_hidden_all.append(np.asarray(k_h))
            s_hidden_all.append(np.asarray(s_h))

        k_heatmap = np.stack(k_hidden_all, axis=0).T  # (width, T_obs)
        s_heatmap = np.stack(s_hidden_all, axis=0).T

        fig, axes = _plt.subplots(1, 2, figsize=(12, 4))
        axes[0].imshow(k_heatmap, aspect="auto", cmap="RdBu_r", origin="lower")
        axes[0].set_title("k_act latent activations")
        axes[0].set_xlabel("Time index")
        axes[0].set_ylabel("Neuron")
        axes[1].imshow(s_heatmap, aspect="auto", cmap="RdBu_r", origin="lower")
        axes[1].set_title("s_prod latent activations")
        axes[1].set_xlabel("Time index")
        axes[1].set_ylabel("Neuron")
        _plt.tight_layout()
        _path = os.path.join(outdir, "neural_ode_latent_heatmap.png")
        fig.savefig(_path, dpi=150)
        _plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)
    else:
        logger.debug(
            "[neural_ode] Latent heatmap skipped: "
            "model does not expose latent_activations() or prior data unavailable."
        )

    # ------------------------------------------------------------------ #
    # 4. Per-protein horizontal layout: mRNA | abundance | phosphosites   #
    # ------------------------------------------------------------------ #
    if proteins is not None and len(proteins) > 0:
        _save_neural_per_protein_plots(
            outdir=outdir,
            ts=ts,
            ys=ys,
            proteins=proteins,
            sites=sites,
            P_scaled=P_scaled,
            A_scaled=A_scaled,
            prot_idx_for_A=prot_idx_for_A,
            t_protein=t_protein,
            t_rna=t_rna,
            rna_obs_matched=rna_obs_matched,
            rna_model_prot_idx=rna_model_prot_idx,
            k_act_init_vals=k_act_init_vals,
            s_prod_init_vals=s_prod_init_vals,
            k_hats_obs=k_hats_obs,
            s_hats_obs=s_hats_obs,
            _plt=_plt,
        )

# ---------------------------------------------------------------------------
# Overlay and residual plots
# ---------------------------------------------------------------------------

def plot_neural_ode_overlay(
        outdir: str,
        *,
        ts: np.ndarray,
        ys: dict,
        proteins: list,
        sites: list,
        P_scaled: np.ndarray | None = None,
        A_scaled: np.ndarray | None = None,
        prot_idx_for_A: np.ndarray | None = None,
        t_protein: np.ndarray | None = None,
        t_rna: np.ndarray | None = None,
        rna_obs_matched: np.ndarray | None = None,
        rna_model_prot_idx: np.ndarray | None = None,
        k_act_init_vals: np.ndarray | None = None,
        s_prod_init_vals: np.ndarray | None = None,
        k_hats_obs: np.ndarray | None = None,
        s_hats_obs: np.ndarray | None = None,
) -> None:
    """Plot observed values and mechanistic + neural fit curves as overlays.

    For each protein, saves ``neural_overlay_{prot}.png`` in *outdir* showing:

    * Observed data (scatter markers).
    * Neural ODE fitted curve (solid line).
    * Mechanistic prior trajectory (dashed line, when *k_act_init_vals* /
      *s_prod_init_vals* are provided).
    * Learned k_act and s_prod curves in a bottom strip below the ODE state panels.

    Args:
        outdir:           Directory to write PNG files.
        ts:               Neural ODE evaluation time points (protein scale).
        ys:               Dict with ``"P_sim"`` ``(N, T)`` and ``"A_sim"`` ``(K, T)``.
        proteins:         List of protein names.
        sites:            List of phosphosite names.
        P_scaled:         Observed phosphosite data ``(N, T_prot)``.
        A_scaled:         Observed abundance data ``(n_obs, T_prot)``.
        prot_idx_for_A:   Protein indices for *A_scaled* rows.
        t_protein:        Protein time points (defaults to *ts*).
        t_rna:            RNA time points (optional).
        rna_obs_matched:  Matched RNA observations ``(n_matched, T_rna)``.
        rna_model_prot_idx: Protein indices for RNA gene rows.
        k_act_init_vals:  Mechanistic k_act ``(K, T_obs)``.
        s_prod_init_vals: Mechanistic s_prod ``(K, T_obs)``.
        k_hats_obs:       Neural k_hat ``(T_obs, K)``.
        s_hats_obs:       Neural s_hat ``(T_obs, K)``.

    Returns:
        None: PNG files are written to *outdir*.
    """
    plt = _pyplot()
    os.makedirs(outdir, exist_ok=True)

    ts_arr = np.asarray(ts)
    t_prot = np.asarray(t_protein) if t_protein is not None else ts_arr
    P_sim = np.asarray(ys.get("P_sim", np.empty((0, len(ts_arr)))))
    A_sim = np.asarray(ys.get("A_sim", np.empty((0, len(ts_arr)))))

    has_mech_priors = k_act_init_vals is not None and s_prod_init_vals is not None
    has_neural_rates = k_hats_obs is not None and s_hats_obs is not None

    prot_to_obs_k: dict[int, int] = {}
    if prot_idx_for_A is not None and A_scaled is not None:
        for k, p_idx in enumerate(prot_idx_for_A):
            prot_to_obs_k[int(p_idx)] = k

    prot_to_rna_k: dict[int, int] = {}
    has_rna_global = False
    t_rna_arr = None
    if rna_model_prot_idx is not None and rna_obs_matched is not None and t_rna is not None and len(t_rna) > 0:
        for k, p_idx in enumerate(rna_model_prot_idx):
            prot_to_rna_k[int(p_idx)] = k
        has_rna_global = len(prot_to_rna_k) > 0
        t_rna_arr = np.asarray(t_rna)

    site_to_prot: dict[str, str] = {}
    for s_name in sites:
        parts = s_name.split("_", 1)
        site_to_prot[s_name] = parts[0]

    # Precompute O(1) site→index lookup to avoid O(N_sites) list.index() calls
    # inside the per-protein/per-site loop (which would be O(N_sites²) overall).
    site_to_index: dict[str, int] = {s: i for i, s in enumerate(sites)}

    cmap10 = plt.cm.tab10

    for p_idx, prot in enumerate(proteins):
        color = cmap10(p_idx % 10)
        prot_sites = [s for s in sites if site_to_prot.get(s) == prot]
        has_rna_for_prot = has_rna_global and (p_idx in prot_to_rna_k)

        # Number of ODE state panels + bottom parameter strip
        n_state_panels = (1 if has_rna_for_prot else 0) + 2  # mRNA + abundance + phospho
        n_rate_panels = 2 if (has_mech_priors or has_neural_rates) else 0
        n_rows = 2 if n_rate_panels > 0 else 1

        if n_rate_panels > 0:
            fig, axes = plt.subplots(
                n_rows, max(n_state_panels, n_rate_panels),
                figsize=(9 * max(n_state_panels, n_rate_panels), 12),
                gridspec_kw={"height_ratios": [3, 1], "wspace": 0.15, "hspace": 0.35},
                constrained_layout=False,
            )
            state_axes = axes[0, :n_state_panels]
            rate_axes = axes[1, :n_rate_panels]
            # Hide unused subplots in rate row
            for ax in axes[1, n_rate_panels:]:
                ax.set_visible(False)
        else:
            fig, axes_1d = plt.subplots(1, n_state_panels, figsize=(9 * n_state_panels, 7),
                                         gridspec_kw={"wspace": 0.15}, constrained_layout=True)
            state_axes = [axes_1d] if n_state_panels == 1 else list(axes_1d)
            rate_axes = []

        panel_idx = 0

        # mRNA panel
        if has_rna_for_prot and t_rna_arr is not None:
            ax_rna = state_axes[panel_idx]
            panel_idx += 1
            rna_k = prot_to_rna_k[p_idx]
            y_obs_rna = np.asarray(rna_obs_matched[rna_k], dtype=float)
            ax_rna.scatter(t_rna_arr, y_obs_rna, s=50, color=color, zorder=5, label="mRNA (obs)")
            ax_rna.set_title("mRNA / R(t)", fontsize=12, fontweight="bold")
            ax_rna.set_xlabel("Time (min)")
            ax_rna.set_ylabel("mRNA fold-change")
            ax_rna.legend(fontsize=9)
            ax_rna.grid(alpha=0.25)

        # Abundance panel
        ax_prot = state_axes[panel_idx]
        panel_idx += 1
        if p_idx < A_sim.shape[0]:
            ax_prot.plot(ts_arr, A_sim[p_idx], "-", lw=3, color=color, label="Abundance (neural)")
        obs_k = prot_to_obs_k.get(p_idx)
        if obs_k is not None and A_scaled is not None:
            y_obs_A = np.asarray(A_scaled[obs_k], dtype=float)
            m = np.isfinite(y_obs_A)
            if np.any(m):
                ax_prot.plot(t_prot[m], y_obs_A[m], "--", lw=2, alpha=0.6, color=color, label="Abundance (obs)")
                ax_prot.scatter(t_prot[m], y_obs_A[m], marker="s", s=55, alpha=0.7, color=color, edgecolors="none")
        ax_prot.set_title("Protein abundance / A(t)", fontsize=12, fontweight="bold")
        ax_prot.set_xlabel("Time (min)")
        ax_prot.set_ylabel("Protein abundance")
        ax_prot.legend(fontsize=9)
        ax_prot.grid(alpha=0.25)

        # Phosphosites panel
        ax_sites = state_axes[panel_idx]
        cmap20 = plt.cm.tab20
        for si, site in enumerate(prot_sites):
            s_idx = site_to_index.get(site, -1)
            if s_idx < 0:
                continue
            if s_idx >= P_sim.shape[0]:
                continue
            c = cmap20(si % 20)
            residue = site.split("_", 1)[1] if "_" in site else site
            ax_sites.plot(ts_arr, P_sim[s_idx], "-", lw=3, color=c, label=f"{residue} (neural)")
            if P_scaled is not None and s_idx < P_scaled.shape[0]:
                y_obs_p = np.asarray(P_scaled[s_idx], dtype=float)
                m = np.isfinite(y_obs_p)
                if np.any(m):
                    ax_sites.plot(t_prot[m], y_obs_p[m], "--", lw=2, alpha=0.45, color=c)
                    ax_sites.scatter(t_prot[m], y_obs_p[m], marker="s", s=45, alpha=0.6, color=c, edgecolors="none")
        if not prot_sites:
            ax_sites.text(0.5, 0.5, "No phosphosites", transform=ax_sites.transAxes,
                          ha="center", va="center", fontsize=10, alpha=0.7)
        ax_sites.set_title("Phosphosites", fontsize=12, fontweight="bold")
        ax_sites.set_xlabel("Time (min)")
        ax_sites.set_ylabel("Relative signal p(t)")
        ax_sites.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0.0, frameon=True)
        ax_sites.grid(alpha=0.25)

        # --- Bottom rate strip ---
        if n_rate_panels > 0:
            # k_act panel
            ax_k = rate_axes[0]
            if has_mech_priors and p_idx < k_act_init_vals.shape[0]:
                ax_k.plot(ts_arr, k_act_init_vals[p_idx], "--", lw=1.5, color="gray", label="k_act mech")
            if has_neural_rates and p_idx < k_hats_obs.shape[1]:
                ax_k.plot(ts_arr, k_hats_obs[:, p_idx], "-", lw=1.5, color=color, label="k_act neural")
            ax_k.set_title("k_act(t)", fontsize=10)
            ax_k.set_xlabel("Time (min)")
            ax_k.set_ylabel("k_act")
            ax_k.legend(fontsize=8)
            ax_k.grid(alpha=0.2)

            # s_prod panel
            ax_s = rate_axes[1]
            if has_mech_priors and p_idx < s_prod_init_vals.shape[0]:
                ax_s.plot(ts_arr, s_prod_init_vals[p_idx], "--", lw=1.5, color="gray", label="s_prod mech")
            if has_neural_rates and p_idx < s_hats_obs.shape[1]:
                ax_s.plot(ts_arr, s_hats_obs[:, p_idx], "-", lw=1.5, color=color, label="s_prod neural")
            ax_s.set_title("s_prod(t)", fontsize=10)
            ax_s.set_xlabel("Time (min)")
            ax_s.set_ylabel("s_prod")
            ax_s.legend(fontsize=8)
            ax_s.grid(alpha=0.2)

        fig.suptitle(f"{prot} — Neural ODE overlay", fontsize=14, fontweight="bold", y=1.01)
        _path = os.path.join(outdir, f"neural_overlay_{prot}.png")
        fig.savefig(_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info("[neural_ode] Saved overlay plot %s", _path)

def plot_neural_residuals(
        outdir: str,
        *,
        residuals_tsv: str | None = None,
) -> None:
    """Visualise and compare neural vs mechanistic residuals.

    Reads ``neural_residuals.tsv`` (either from *residuals_tsv* or from
    *outdir*/neural_residuals.tsv) and generates:

    * ``neural_residuals_heatmap_phospho.png`` – heatmap of neural phosphosite
      residuals (sites × time).
    * ``neural_vs_mech_residuals.png`` – scatter of neural residual vs
      mechanistic residual for all entity types, coloured by entity type.

    Args:
        outdir:         Directory to save PNG files (and to find the TSV when
                        *residuals_tsv* is None).
        residuals_tsv:  Path to ``neural_residuals.tsv``.  Defaults to
                        ``outdir/neural_residuals.tsv``.

    Returns:
        None: PNG files are written to *outdir*.
    """
    plt = _pyplot()
    os.makedirs(outdir, exist_ok=True)

    tsv_path = residuals_tsv or os.path.join(outdir, "neural_residuals.tsv")
    if not os.path.exists(tsv_path):
        logger.warning("[neural_ode] neural_residuals.tsv not found at %s; skipping plot.", tsv_path)
        return

    import pandas as pd  # noqa: PLC0415

    df = pd.read_csv(tsv_path, sep="\t")

    # ------------------------------------------------------------------ #
    # 1. Neural phosphosite residuals heatmap                             #
    # ------------------------------------------------------------------ #
    df_p = df[df["entity_type"] == "phosphosite"].copy()
    if not df_p.empty and "residual_neural" in df_p.columns:
        try:
            import seaborn as sns  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "[neural_ode] seaborn is required for the phosphosite residual heatmap. "
                "Install it with: pip install seaborn"
            ) from exc
        pivot = df_p.pivot_table(index="entity", columns="time", values="residual_neural", aggfunc="mean")
        n_sites = len(pivot)
        fig_h = max(6, min(40, n_sites * 0.35))
        fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.2), fig_h))
        sns.heatmap(pivot, ax=ax, cmap="vlag", center=0,
                    xticklabels=[f"{c:.0f}" for c in pivot.columns],
                    yticklabels=True, linewidths=0)
        ax.set_title("Neural ODE — Phosphosite Residuals (neural − observed)", fontsize=12)
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Phosphosite")
        plt.tight_layout()
        _path = os.path.join(outdir, "neural_residuals_heatmap_phospho.png")
        fig.savefig(_path, dpi=300)
        plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)

    # ------------------------------------------------------------------ #
    # 2. Neural vs mechanistic residuals scatter                          #
    # ------------------------------------------------------------------ #
    df_valid = df.dropna(subset=["residual_neural", "residual_mechanistic"])
    if len(df_valid) >= 3:
        fig, ax = plt.subplots(figsize=(8, 8))
        entity_types = df_valid["entity_type"].unique()
        colors = plt.cm.tab10(np.arange(len(entity_types)) / len(entity_types))
        for et, col in zip(entity_types, colors, strict=False):
            sub = df_valid[df_valid["entity_type"] == et]
            ax.scatter(sub["residual_mechanistic"], sub["residual_neural"],
                       s=20, alpha=0.6, color=col, label=et)
        lim = float(max(df_valid[["residual_neural", "residual_mechanistic"]].abs().max().max(), 1e-6))
        ax.axline((0, 0), slope=1, color="gray", lw=1.5, linestyle="--", label="identity")
        ax.axhline(0, color="gray", lw=0.8, alpha=0.5)
        ax.axvline(0, color="gray", lw=0.8, alpha=0.5)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Mechanistic residual (mech − observed)")
        ax.set_ylabel("Neural residual (neural − observed)")
        ax.set_title("Neural ODE vs Mechanistic Residuals")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        _path = os.path.join(outdir, "neural_vs_mech_residuals.png")
        fig.savefig(_path, dpi=300)
        plt.close(fig)
        logger.info("[neural_ode] Saved %s", _path)
