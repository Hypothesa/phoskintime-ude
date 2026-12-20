"""
Everything the neural-ODE stage writes to disk, and the model bundle loader.

File names and column names are part of the interface.
"""

from __future__ import annotations

import json
import os

import equinox as eqx
import jax
import numpy as np

from phoscrosstalk_hybrid.core.logger import get_logger
from phoscrosstalk_hybrid.node.model import NeuralRateGenerator

logger = get_logger().logger

# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------

_NEURAL_ODE_BUNDLE_SUBDIR = "neural_ode_bundle"


def save_neural_ode_bundle(
        neural_outdir: str,
        *,
        neural_model,
        theta_refined: np.ndarray | None,
        neural_cfg=None,
        K: int,
        learn_theta: bool = False,
) -> str:
    """Save the trained neuralODE model as a self-contained, reproducible bundle.

    The bundle is written to ``{neural_outdir}/neural_ode_bundle/`` and
    contains three files:

    * ``neural_ode_model.eqx`` — Equinox-serialised ``NeuralRateGenerator``
      weights (``eqx.tree_serialise_leaves``).  Load with
      :func:`load_neural_ode_bundle`.
    * ``neural_ode_bundle_meta.json`` — structural metadata required to
      re-create the ``NeuralRateGenerator`` skeleton before deserialising
      weights.  Includes ``K``, ``width``, ``depth``, ``in_size``
      (``= 1 + 2*K``), ``learn_theta``, ``theta_dim``,
      ``bundle_format_version``.
    * ``theta_refined.npy`` — the mechanistic rate vector used with this
      neural model (either refined jointly or copied from ``theta_best``).

    This is **separate** from the PINN bundle: it never writes
    ``pinn_model.eqx`` and uses a dedicated subdirectory.

    Args:
        neural_outdir: The neural ODE output directory (i.e.
                       ``{outdir}/neural_ode/``).  The bundle is placed in
                       a ``neural_ode_bundle/`` subdirectory.
        neural_model:  Trained :class:`NeuralRateGenerator` Equinox module.
        theta_refined: Mechanistic rate vector ``(theta_dim,)`` — either
                       jointly refined or copied from ``theta_best``.
        neural_cfg:    Neural-ODE config ``SimpleNamespace`` (provides
                       ``width`` and ``depth``).
        K:             Number of protein/gene species.
        learn_theta:   Whether the bundle was produced by joint
                       theta-refinement (stored in metadata only).

    Returns:
        str: Path to the bundle directory that was created.

    Raises:
        RuntimeError: If both ``neural_model`` and ``theta_refined`` are
                      ``None``.
    """
    if neural_model is None and theta_refined is None:
        raise RuntimeError(
            "save_neural_ode_bundle: both neural_model and theta_refined are None."
        )

    _width = int(getattr(neural_cfg, "width", 32)) if neural_cfg is not None else 32
    _depth = int(getattr(neural_cfg, "depth", 2)) if neural_cfg is not None else 2
    _in_size = 1 + 2 * K  # fixed by NeuralRateGenerator architecture

    bundle_dir = os.path.join(neural_outdir, _NEURAL_ODE_BUNDLE_SUBDIR)
    os.makedirs(bundle_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Structural metadata (needed to rebuild the skeleton)             #
    # ------------------------------------------------------------------ #
    meta: dict = {
        "K": K,
        "width": _width,
        "depth": _depth,
        "in_size": _in_size,
        "learn_theta": bool(learn_theta),
        "theta_dim": (
            int(np.asarray(theta_refined).shape[0])
            if theta_refined is not None
            else None
        ),
        "bundle_format_version": 1,
    }
    meta_path = os.path.join(bundle_dir, "neural_ode_bundle_meta.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    logger.info("[neural_ode] Saved %s", meta_path)

    # ------------------------------------------------------------------ #
    # 2. Equinox model weights (NeuralRateGenerator only)                 #
    # ------------------------------------------------------------------ #
    if neural_model is not None:
        model_path = os.path.join(bundle_dir, "neural_ode_model.eqx")
        try:
            eqx.tree_serialise_leaves(model_path, neural_model)
            logger.info("[neural_ode] Saved %s", model_path)
        except OSError as exc:
            logger.warning(
                "[neural_ode] Could not serialise neural model with eqx: %s", exc
            )

    # ------------------------------------------------------------------ #
    # 3. Mechanistic parameter vector (copy)                              #
    # ------------------------------------------------------------------ #
    if theta_refined is not None:
        theta_path = os.path.join(bundle_dir, "theta_refined.npy")
        np.save(theta_path, np.asarray(theta_refined, dtype=np.float64))
        logger.info("[neural_ode] Saved %s", theta_path)

    logger.info("[neural_ode] Model bundle written to %s", bundle_dir)
    return bundle_dir


def load_neural_ode_bundle(
        bundle_dir: str,
) -> tuple:
    """Load a neuralODE model bundle saved by :func:`save_neural_ode_bundle`.

    Reconstructs the :class:`NeuralRateGenerator` skeleton from
    ``neural_ode_bundle_meta.json``, then deserialises the weights from
    ``neural_ode_model.eqx`` using
    :func:`equinox.tree_deserialise_leaves`.

    Args:
        bundle_dir: Path to the ``neural_ode_bundle/`` directory created by
                    :func:`save_neural_ode_bundle`.

    Returns:
        tuple: ``(neural_model, theta_refined, meta)`` where

        * ``neural_model`` – loaded :class:`NeuralRateGenerator`
          (or ``None`` if ``neural_ode_model.eqx`` is absent).
        * ``theta_refined`` – ``np.ndarray`` mechanistic parameters
          (or ``None`` if ``theta_refined.npy`` is absent).
        * ``meta`` – ``dict`` with the structural metadata.

    Raises:
        FileNotFoundError: If ``neural_ode_bundle_meta.json`` is not found
                           in *bundle_dir*.
    """
    meta_path = os.path.join(bundle_dir, "neural_ode_bundle_meta.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(
            f"load_neural_ode_bundle: {meta_path!r} not found.  "
            "Was the bundle created with save_neural_ode_bundle()?"
        )

    with open(meta_path) as fh:
        meta = json.load(fh)

    _K = int(meta["K"])
    _width = int(meta.get("width", 32))
    _depth = int(meta.get("depth", 2))

    # Build a skeleton with a fixed key (weights will be overwritten by
    # eqx.tree_deserialise_leaves; the key value does not affect the loaded model).
    skeleton = NeuralRateGenerator(K=_K, width=_width, depth=_depth, key=jax.random.PRNGKey(0))

    neural_model = None
    model_path = os.path.join(bundle_dir, "neural_ode_model.eqx")
    if os.path.isfile(model_path):
        try:
            neural_model = eqx.tree_deserialise_leaves(model_path, skeleton)
            logger.info("[neural_ode] Loaded neural model from %s", model_path)
        except OSError as exc:
            logger.warning(
                "[neural_ode] Could not deserialise neural model: %s", exc
            )
    else:
        logger.warning("[neural_ode] neural_ode_model.eqx not found in %s", bundle_dir)

    theta_refined = None
    theta_path = os.path.join(bundle_dir, "theta_refined.npy")
    if os.path.isfile(theta_path):
        theta_refined = np.load(theta_path)
        logger.info(
            "[neural_ode] Loaded theta_refined from %s (shape=%s)",
            theta_path,
            theta_refined.shape,
        )
    else:
        logger.warning("[neural_ode] theta_refined.npy not found in %s", bundle_dir)

    return neural_model, theta_refined, meta

# ---------------------------------------------------------------------------
# Exports written by the refinement run
# ---------------------------------------------------------------------------

def save_refined_theta(
        neural_outdir: str,
        theta_best: np.ndarray,
        theta_refined: np.ndarray,
) -> None:
    """Write ``joint_refined_theta.npz`` (joint mode only)."""
    theta_npz_path = os.path.join(neural_outdir, "joint_refined_theta.npz")
    np.savez(
        theta_npz_path,
        theta_best=np.asarray(theta_best, dtype=np.float64),
        theta_refined=theta_refined,
        delta_theta=theta_refined - np.asarray(theta_best, dtype=np.float64),
    )
    logger.info("[neural_ode] Saved %s", theta_npz_path)

def export_latent_rates(
        neural_outdir: str,
        *,
        proteins: list,
        t_kact: np.ndarray,
        t_obs: np.ndarray,
        k_act_mech_rna: np.ndarray,
        k_hats_rna: np.ndarray,
        s_prod_init_vals: np.ndarray,
        s_hats_obs: np.ndarray,
) -> None:
    """
    Write ``neural_latent_rates.tsv`` and ``neural_latent_rates.npz``.

    ``k_hats_rna`` is ``(len(t_kact), K)``, ``s_hats_obs`` is ``(len(t_obs), K)``
    and the mechanistic arrays are ``(K, T)``.
    """
    import pandas as pd  # noqa: PLC0415

    rate_rows = []
    for ti_idx, t_val in enumerate(t_kact):
        for p_idx, prot in enumerate(proteins):
            rate_rows.append(
                {
                    "rate_type": "k_act",
                    "entity": prot,
                    "time": float(t_val),
                    "mechanistic_prior": float(k_act_mech_rna[p_idx, ti_idx]),
                    "neural_learned": float(k_hats_rna[ti_idx, p_idx]),
                    "difference": float(
                        k_hats_rna[ti_idx, p_idx] - k_act_mech_rna[p_idx, ti_idx]
                    ),
                }
            )

    for ti_idx, t_val in enumerate(t_obs):
        for p_idx, prot in enumerate(proteins):
            rate_rows.append(
                {
                    "rate_type": "s_prod",
                    "entity": prot,
                    "time": float(t_val),
                    "mechanistic_prior": float(s_prod_init_vals[p_idx, ti_idx]),
                    "neural_learned": float(s_hats_obs[ti_idx, p_idx]),
                    "difference": float(
                        s_hats_obs[ti_idx, p_idx] - s_prod_init_vals[p_idx, ti_idx]
                    ),
                }
            )

    df_rates = pd.DataFrame(rate_rows)
    rates_tsv = os.path.join(neural_outdir, "neural_latent_rates.tsv")
    df_rates.to_csv(rates_tsv, sep="\t", index=False)
    logger.info("[neural_ode] Saved %s", rates_tsv)

    np.savez(
        os.path.join(neural_outdir, "neural_latent_rates.npz"),
        t_obs=t_obs,
        t_kact=t_kact,
        proteins=np.array(proteins),
        k_act_mechanistic=k_act_mech_rna,
        s_prod_mechanistic=s_prod_init_vals,
        k_act_neural=k_hats_rna.T,
        s_prod_neural=s_hats_obs.T,
    )

def export_fit_timeseries(
        neural_outdir: str,
        *,
        proteins: list,
        sites: list,
        t_obs: np.ndarray,
        sim_obs: dict,
        P_scaled: np.ndarray,
        A_scaled: np.ndarray,
        prot_idx_for_A: np.ndarray,
        t_rna_arr: np.ndarray | None = None,
        R_sim_rna: np.ndarray | None = None,
        rna_obs_matched: np.ndarray | None = None,
        rna_model_prot_idx: np.ndarray | None = None,
) -> None:
    """
    Write ``neural_fit_timeseries.tsv``.

    mRNA rows are added only when ``R_sim_rna`` (``(K, T_rna)``) is given.
    """
    import pandas as pd  # noqa: PLC0415

    # Build reverse mapping: protein index → row index in A_scaled.
    # Only proteins in prot_idx_for_A have observed abundance data.
    prot_to_obs_k = {int(prot_idx_for_A[k]): k for k in range(len(prot_idx_for_A))}

    ts_rows = []
    for ti_idx, t_val in enumerate(t_obs):
        for s_idx, site in enumerate(sites):
            ts_rows.append(
                {
                    "time": float(t_val),
                    "entity_type": "phosphosite",
                    "entity": site,
                    "value_neural": float(sim_obs["P_sim"][s_idx, ti_idx]),
                    "value_observed": float(P_scaled[s_idx, ti_idx])
                    if ti_idx < P_scaled.shape[1]
                    else float("nan"),
                }
            )
        for p_idx, prot in enumerate(proteins):
            obs_k = prot_to_obs_k.get(p_idx, None)
            if obs_k is not None and ti_idx < A_scaled.shape[1]:
                obs_val = float(A_scaled[obs_k, ti_idx])
            else:
                obs_val = float("nan")
            ts_rows.append(
                {
                    "time": float(t_val),
                    "entity_type": "abundance",
                    "entity": prot,
                    "value_neural": float(sim_obs["A_sim"][p_idx, ti_idx]),
                    "value_observed": obs_val,
                }
            )

    # mRNA rows: simulated at t_rna, with the observed mRNA values.
    if R_sim_rna is not None:
        rna_obs_arr = np.asarray(rna_obs_matched, dtype=np.float64)  # (n_matched, T_rna)

        for gene_idx, p_idx in enumerate(rna_model_prot_idx):
            prot_name = proteins[int(p_idx)]
            for ti_idx, t_val in enumerate(t_rna_arr):
                obs_rna = (
                    float(rna_obs_arr[gene_idx, ti_idx])
                    if ti_idx < rna_obs_arr.shape[1]
                    else float("nan")
                )
                ts_rows.append(
                    {
                        "time": float(t_val),
                        "entity_type": "mrna",
                        "entity": prot_name,
                        "value_neural": float(R_sim_rna[int(p_idx), ti_idx]),
                        "value_observed": obs_rna,
                    }
                )

    df_ts = pd.DataFrame(ts_rows)
    ts_path = os.path.join(neural_outdir, "neural_fit_timeseries.tsv")
    df_ts.to_csv(ts_path, sep="\t", index=False)
    logger.info("[neural_ode] Saved %s", ts_path)

def export_dense_timeseries(
        neural_outdir: str,
        *,
        proteins: list,
        sites: list,
        t_dense_arr: np.ndarray,
        sim_dense: dict,
) -> None:
    """Write ``neural_fit_timeseries_dense.tsv`` (phosphosites and abundance)."""
    import pandas as pd  # noqa: PLC0415

    dense_rows = []
    for ti_idx, t_val in enumerate(t_dense_arr):
        for s_idx, site in enumerate(sites):
            dense_rows.append(
                {
                    "time": float(t_val),
                    "entity_type": "phosphosite",
                    "entity": site,
                    "value": float(sim_dense["P_sim"][s_idx, ti_idx]),
                    "series_type": "neural_refined_dense",
                }
            )
        for p_idx, prot in enumerate(proteins):
            dense_rows.append(
                {
                    "time": float(t_val),
                    "entity_type": "abundance",
                    "entity": prot,
                    "value": float(sim_dense["A_sim"][p_idx, ti_idx]),
                    "series_type": "neural_refined_dense",
                }
            )

    df_dense = pd.DataFrame(dense_rows)
    dense_path = os.path.join(neural_outdir, "neural_fit_timeseries_dense.tsv")
    df_dense.to_csv(dense_path, sep="\t", index=False)
    logger.info("[neural_ode] Saved %s", dense_path)

def export_training_losses(
        neural_outdir: str,
        *,
        history: list[dict],
        steps: int,
        loss_init: float,
        terms_init: tuple,
        loss_final: float,
        terms_final: tuple,
) -> None:
    """
    Write ``neural_training_losses.tsv``.

    With an empty history (Optimistix route) two rows are written: the initial
    and the final loss.
    """
    import pandas as pd  # noqa: PLC0415

    if history:
        df_losses = pd.DataFrame(history)
    else:
        df_losses = pd.DataFrame(
            [
                {
                    "step": 0,
                    "neural_loss_total": float(loss_init),
                    "neural_loss_phospho": terms_init[0],
                    "neural_loss_abundance": terms_init[1],
                    "neural_loss_mrna": terms_init[2],
                    "neural_loss_k_act_prior": terms_init[3],
                    "neural_loss_s_prod_prior": terms_init[4],
                    "neural_loss_theta_prior": terms_init[5],
                    "neural_loss_traj_prior": terms_init[6],
                },
                {
                    "step": int(steps),
                    "neural_loss_total": float(loss_final),
                    "neural_loss_phospho": terms_final[0],
                    "neural_loss_abundance": terms_final[1],
                    "neural_loss_mrna": terms_final[2],
                    "neural_loss_k_act_prior": terms_final[3],
                    "neural_loss_s_prod_prior": terms_final[4],
                    "neural_loss_theta_prior": terms_final[5],
                    "neural_loss_traj_prior": terms_final[6],
                },
            ]
        )

    losses_path = os.path.join(neural_outdir, "neural_training_losses.tsv")
    df_losses.to_csv(losses_path, sep="\t", index=False)
    logger.info("[neural_ode] Saved %s", losses_path)

def save_run_metadata(
        neural_outdir: str,
        *,
        neural_cfg,
        use_optax: bool,
        learn_theta: bool,
        loss_init: float,
        terms_init: tuple,
        loss_final: float,
        terms_final: tuple,
) -> None:
    """Write ``neural_metadata.json``."""
    metadata = {
        "enabled": True,
        "width": int(neural_cfg.width),
        "depth": int(neural_cfg.depth),
        "steps": int(neural_cfg.steps),
        "seed": int(neural_cfg.seed),
        "optimizer": (
            f"optax.{getattr(neural_cfg, 'optimizer', 'adabelief')}"
            if use_optax
            else "optimistix.GradientDescent"
        ),
        "optimizer_note": (
            "Optax uses a Python outer loop with a JIT-compiled step, so per-step "
            "logging and training-loss TSV export are reliable."
            if use_optax
            else "Optimistix GradientDescent path retained for compatibility."
        ),
        "learning_rate": float(neural_cfg.learning_rate),
        "grad_clip": float(getattr(neural_cfg, "grad_clip", 1.0)),
        "weight_decay": float(getattr(neural_cfg, "weight_decay", 0.0)),
        "rtol": float(neural_cfg.rtol),
        "atol": float(neural_cfg.atol),
        "dt0": float(neural_cfg.dt0),
        "max_steps": int(neural_cfg.max_steps),
        "prior_weights": {
            "k_act": float(neural_cfg.prior_weight_k_act),
            "s_prod": float(neural_cfg.prior_weight_s_prod),
            "theta": float(getattr(neural_cfg, "prior_weight_theta", 10.0)),
            "trajectory": float(getattr(neural_cfg, "prior_weight_traj", 0.1)),
        },
        "data_weights": {
            "phospho": float(neural_cfg.data_weight_phospho),
            "abundance": float(neural_cfg.data_weight_abundance),
            "mrna": float(neural_cfg.data_weight_mrna),
        },
        "theta_fixed": not learn_theta,
        "learn_theta": bool(learn_theta),
        "theta_refined_path": "joint_refined_theta.npz" if learn_theta else None,
        "state_variables": ["R", "S", "A", "Kdyn", "P"],
        "initial_loss": float(loss_init),
        "final_loss": float(loss_final),
        "initial_loss_terms": {
            "phospho": terms_init[0],
            "abundance": terms_init[1],
            "mrna": terms_init[2],
            "k_act_prior": terms_init[3],
            "s_prod_prior": terms_init[4],
            "theta_prior": terms_init[5],
            "trajectory_prior": terms_init[6],
        },
        "final_loss_terms": {
            "phospho": terms_final[0],
            "abundance": terms_final[1],
            "mrna": terms_final[2],
            "k_act_prior": terms_final[3],
            "s_prod_prior": terms_final[4],
            "theta_prior": terms_final[5],
            "trajectory_prior": terms_final[6],
        },
        "note": (
            "Post-fit latent-rate refinement. If learn_theta is false, theta_best is held fixed. "
            "If learn_theta is true, theta is initialized from theta_best, clipped to bounds when "
            "available, and regularized toward theta_best."
        ),
    }

    meta_path = os.path.join(neural_outdir, "neural_metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("[neural_ode] Saved %s", meta_path)

# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------

def save_neural_ode_residuals(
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
        mech_P_sim: np.ndarray | None = None,
        mech_A_sim: np.ndarray | None = None,
        mech_R_sim: np.ndarray | None = None,
        mech_t: np.ndarray | None = None,
        mech_t_rna: np.ndarray | None = None,
) -> None:
    """Save per-row time-wise residuals for each ODE state.

    Writes ``neural_residuals.tsv`` to *outdir* in long format.  Each row
    records the entity, time, neural residual (neural_fit − observed), and —
    when mechanistic simulation arrays are provided — the mechanistic residual
    (mech_fit − observed) for direct comparison.

    Time scales:

    * mRNA / R(t): uses *t_rna* (RNA-specific time axis).
    * Protein abundance / A(t): uses *t_protein* (protein time axis).
    * Phosphosite / P(t): uses *t_protein* (protein time axis).

    Args:
        outdir:         Directory to write ``neural_residuals.tsv``.
        ts:             Neural ODE evaluation time points (protein scale).
        ys:             Dict with ``"P_sim"`` ``(N, T)`` and ``"A_sim"`` ``(K, T)``.
        proteins:       List of protein names.
        sites:          List of phosphosite names.
        P_scaled:       Observed phosphosite data ``(N, T_prot)``.
        A_scaled:       Observed abundance data ``(n_obs, T_prot)``.
        prot_idx_for_A: Protein indices for *A_scaled* rows.
        t_protein:      Protein time points (defaults to *ts*).
        t_rna:          RNA time points.
        rna_obs_matched: Matched RNA observations ``(n_matched, T_rna)``.
        rna_model_prot_idx: Protein indices for each RNA gene row.
        mech_P_sim:     Mechanistic phosphosite simulation ``(N, T_mech)``.
        mech_A_sim:     Mechanistic abundance simulation ``(K, T_mech)``.
        mech_R_sim:     Mechanistic mRNA simulation ``(K, T_mech_rna)`` — must be
                        paired with the RNA time grid, not the protein time grid.
        mech_t:         Time points for mechanistic P/A simulation (protein grid;
                        defaults to *t_protein*).
        mech_t_rna:     Time points for mechanistic mRNA simulation (RNA grid).
                        When provided its length must equal ``mech_R_sim.shape[1]``.
                        If omitted, ``t_rna`` is used as a fallback.

    Returns:
        None: ``neural_residuals.tsv`` is written to *outdir*.
    """
    import pandas as pd  # noqa: PLC0415

    os.makedirs(outdir, exist_ok=True)

    ts_arr = np.asarray(ts)
    t_prot = np.asarray(t_protein) if t_protein is not None else ts_arr
    t_mech = np.asarray(mech_t) if mech_t is not None else t_prot
    t_mech_rna = np.asarray(mech_t_rna) if mech_t_rna is not None else None
    P_sim = np.asarray(ys.get("P_sim", np.empty((0, len(ts_arr)))))
    A_sim = np.asarray(ys.get("A_sim", np.empty((0, len(ts_arr)))))

    prot_to_obs_k: dict[int, int] = {}
    if prot_idx_for_A is not None and A_scaled is not None:
        for k, p_idx in enumerate(prot_idx_for_A):
            prot_to_obs_k[int(p_idx)] = k

    prot_to_rna_k: dict[int, int] = {}
    t_rna_arr = None
    if rna_model_prot_idx is not None and rna_obs_matched is not None and t_rna is not None and len(t_rna) > 0:
        for k, p_idx in enumerate(rna_model_prot_idx):
            prot_to_rna_k[int(p_idx)] = k
        t_rna_arr = np.asarray(t_rna)

    site_to_prot: dict[str, str] = {}
    for s_name in sites:
        parts = s_name.split("_", 1)
        site_to_prot[s_name] = parts[0]

    rows: list[dict] = []

    # Phosphosite residuals
    for s_idx, site in enumerate(sites):
        if s_idx >= P_sim.shape[0]:
            continue
        y_neural = P_sim[s_idx]  # (T_neural,)
        y_obs = np.asarray(P_scaled[s_idx], dtype=float) if P_scaled is not None and s_idx < P_scaled.shape[0] else None

        for ti_idx, t_val in enumerate(ts_arr):
            # Map neural time point to the nearest observed (t_prot) index.
            ti_prot = int(np.argmin(np.abs(t_prot - t_val))) if len(t_prot) > 0 else ti_idx
            obs_val = float(y_obs[ti_prot]) if (y_obs is not None and ti_prot < len(y_obs)) else float("nan")
            neural_val = float(y_neural[ti_idx])
            neural_resid = neural_val - obs_val if np.isfinite(obs_val) else float("nan")

            # Mechanistic residual at the nearest time index (reuse mech_ti below).
            mech_resid = float("nan")
            mech_val_out = float("nan")
            if mech_P_sim is not None and s_idx < mech_P_sim.shape[0]:
                mech_ti = int(np.argmin(np.abs(t_mech - t_val))) if len(t_mech) > 0 else 0
                mech_val_out = float(mech_P_sim[s_idx, mech_ti])
                mech_resid = mech_val_out - obs_val if np.isfinite(obs_val) else float("nan")

            rows.append({
                "entity_type": "phosphosite",
                "entity": site,
                "protein": site_to_prot.get(site, ""),
                "time": float(t_val),
                "value_observed": obs_val,
                "value_neural": neural_val,
                "residual_neural": neural_resid,
                "value_mechanistic": mech_val_out,
                "residual_mechanistic": mech_resid,
            })

    # Abundance residuals
    for p_idx, prot in enumerate(proteins):
        if p_idx >= A_sim.shape[0]:
            continue
        y_neural = A_sim[p_idx]
        obs_k = prot_to_obs_k.get(p_idx)
        y_obs = np.asarray(A_scaled[obs_k], dtype=float) if (obs_k is not None and A_scaled is not None) else None

        for ti_idx, t_val in enumerate(ts_arr):
            # Map neural time point to the nearest observed (t_prot) index.
            ti_prot = int(np.argmin(np.abs(t_prot - t_val))) if len(t_prot) > 0 else ti_idx
            obs_val = float(y_obs[ti_prot]) if (y_obs is not None and ti_prot < len(y_obs)) else float("nan")
            neural_val = float(y_neural[ti_idx])
            neural_resid = neural_val - obs_val if np.isfinite(obs_val) else float("nan")

            mech_resid = float("nan")
            mech_val_out = float("nan")
            if mech_A_sim is not None and p_idx < mech_A_sim.shape[0]:
                mech_ti = int(np.argmin(np.abs(t_mech - t_val))) if len(t_mech) > 0 else 0
                mech_val_out = float(mech_A_sim[p_idx, mech_ti])
                mech_resid = mech_val_out - obs_val if np.isfinite(obs_val) else float("nan")

            rows.append({
                "entity_type": "abundance",
                "entity": prot,
                "protein": prot,
                "time": float(t_val),
                "value_observed": obs_val,
                "value_neural": neural_val,
                "residual_neural": neural_resid,
                "value_mechanistic": mech_val_out,
                "residual_mechanistic": mech_resid,
            })

    # mRNA residuals — populate value_neural / residual_neural from R_sim when available.
    R_sim_ys = ys.get("R_sim") if ys is not None else None
    R_sim_arr = np.asarray(R_sim_ys) if R_sim_ys is not None else None

    if t_rna_arr is not None:
        for p_idx, prot in enumerate(proteins):
            rna_k = prot_to_rna_k.get(p_idx)
            if rna_k is None:
                continue
            y_obs_rna = np.asarray(rna_obs_matched[rna_k], dtype=float)

            for ti_idx, t_val in enumerate(t_rna_arr):
                obs_val = float(y_obs_rna[ti_idx]) if ti_idx < len(y_obs_rna) else float("nan")

                # Neural mRNA from R_sim (shape K × T_rna when available).
                if R_sim_arr is not None and p_idx < R_sim_arr.shape[0] and ti_idx < R_sim_arr.shape[1]:
                    neural_rna_val = float(R_sim_arr[p_idx, ti_idx])
                    neural_rna_resid = neural_rna_val - obs_val if np.isfinite(obs_val) else float("nan")
                else:
                    neural_rna_val = float("nan")
                    neural_rna_resid = float("nan")

                mech_val_out = float("nan")
                mech_resid = float("nan")
                if mech_R_sim is not None and p_idx < mech_R_sim.shape[0]:
                    # mech_R_sim is on the RNA grid — must NOT use the protein-grid
                    # t_mech for indexing.  Resolve the correct RNA reference axis:
                    if t_mech_rna is not None and len(t_mech_rna) == mech_R_sim.shape[1]:
                        t_ref = t_mech_rna
                    elif t_rna_arr is not None and len(t_rna_arr) == mech_R_sim.shape[1]:
                        t_ref = t_rna_arr
                    else:
                        raise ValueError(
                            "save_neural_ode_residuals: mech_R_sim has shape "
                            f"{mech_R_sim.shape} but no compatible RNA time axis was "
                            f"supplied. len(t_rna)={len(t_rna_arr) if t_rna_arr is not None else None}, "
                            f"len(mech_t)={len(t_mech)}, "
                            f"len(mech_t_rna)={len(t_mech_rna) if t_mech_rna is not None else None}. "
                            "Pass mech_t_rna matching the RNA grid to save_neural_ode_residuals."
                        )
                    mech_ti = int(np.argmin(np.abs(t_ref - t_val))) if len(t_ref) > 0 else 0
                    if mech_ti >= mech_R_sim.shape[1]:
                        raise IndexError(
                            f"save_neural_ode_residuals: mech_ti={mech_ti} is out of bounds "
                            f"for mech_R_sim axis 1 with size {mech_R_sim.shape[1]}. "
                            f"t_ref has length {len(t_ref)}, t_val={t_val}."
                        )
                    mech_val_out = float(mech_R_sim[p_idx, mech_ti])
                    mech_resid = mech_val_out - obs_val if np.isfinite(obs_val) else float("nan")

                rows.append({
                    "entity_type": "mrna",
                    "entity": prot,
                    "protein": prot,
                    "time": float(t_val),
                    "value_observed": obs_val,
                    "value_neural": neural_rna_val,
                    "residual_neural": neural_rna_resid,
                    "value_mechanistic": mech_val_out,
                    "residual_mechanistic": mech_resid,
                })

    df_resid = pd.DataFrame(rows)
    resid_path = os.path.join(outdir, "neural_residuals.tsv")
    df_resid.to_csv(resid_path, sep="\t", index=False)
    logger.info("[neural_ode] Saved residuals to %s (%d rows)", resid_path, len(rows))
