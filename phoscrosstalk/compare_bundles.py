# SPDX-License-Identifier: MIT
"""
Plotting and inspection utilities for saved PINN and neuralODE model bundles.

Both model families produce self-contained bundle directories on disk.  This
module lets you inspect and compare them **without** re-running the full
pipeline.

Public API
----------
``plot_pinn_bundle_analysis(model_dir, output_dir=None)``
    Comprehensive plots for a PINN bundle.

``plot_neuralode_bundle_analysis(model_dir, output_dir=None)``
    Comprehensive plots for a neuralODE bundle.

``plot_model_comparison(pinn_dir, neuralode_dir, output_dir)``
    Side-by-side comparison of the two model families.

Bundle directory layouts
------------------------
PINN bundle (written by ``save_pinn_model_bundle`` / ``save_pinn_outputs``)::

    {outdir}/pinn_bundle/
        pinn_model.eqx
        pinn_bundle_meta.json
        theta_opt.npy
    {outdir}/
        pinn_metadata.json          (optional)
        pinn_loss_components.tsv    (optional)
        pinn_fit_timeseries.tsv     (optional)
        pinn_residuals.tsv          (optional)

neuralODE bundle (written by ``save_neural_ode_bundle`` /
``run_neural_latent_rate_refinement``)::

    {neural_outdir}/neural_ode_bundle/
        neural_ode_model.eqx
        neural_ode_bundle_meta.json
        theta_refined.npy
    {neural_outdir}/
        neural_metadata.json        (optional)
        neural_training_losses.tsv  (optional)
        neural_fit_timeseries.tsv   (optional)
        neural_latent_rates.tsv     (optional)
        neural_latent_rates.npz     (optional)

Notes
-----
* All output plots are saved as both ``.png`` and ``.pdf``.
* If a required input file is missing, the corresponding plot is skipped with
  a warning; the function never raises on missing optional files.
* Only matplotlib is used — seaborn is never imported.
* All paths are handled as :class:`pathlib.Path` objects internally.
"""


from __future__ import annotations

import csv
import json
import pathlib
from typing import Any

import matplotlib
from phoscrosstalk_hybrid.core.logger import get_logger

matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np

_logger = get_logger()


def _read_json(path: pathlib.Path) -> dict | None:
    """Return parsed JSON or *None* if the file is missing/invalid."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None
    except Exception as exc:
        _logger.warning("Could not read %s: %s", path, exc)
        return None


def _read_csv_if_exists(path: pathlib.Path) -> list[dict] | None:
    """Return a list-of-dicts from a CSV/TSV or *None* if absent."""
    if not path.is_file():
        return None
    try:
        sep = "\t" if path.suffix in (".tsv", ".tab") else ","
        rows: list[dict] = []
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh, delimiter=sep)
            for row in reader:
                rows.append({k: _coerce_numeric(v) for k, v in row.items()})
        return rows or None
    except Exception as exc:
        _logger.warning("Could not read %s: %s", path, exc)
        return None


def _coerce_numeric(value: str) -> Any:
    """Try to convert a string to int → float → str."""
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _ensure_dir(path: pathlib.Path) -> pathlib.Path:
    """Create *path* and all parents; return *path*."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _savefig(fig: plt.Figure, output_dir: pathlib.Path, stem: str) -> None:
    """Save *fig* as ``{output_dir}/{stem}.png`` and ``.pdf``."""
    for ext in ("png", "pdf"):
        dest = output_dir / f"{stem}.{ext}"
        try:
            fig.savefig(dest, bbox_inches="tight", dpi=150)
            _logger.info("Saved %s", dest)
        except Exception as exc:
            _logger.warning("Could not save %s: %s", dest, exc)
    plt.close(fig)


def _safe_array(x: Any) -> np.ndarray | None:
    """Convert *x* to a NumPy array; return *None* on failure."""
    if x is None:
        return None
    try:
        arr = np.asarray(x, dtype=float)
        if arr.size == 0:
            return None
        return arr
    except Exception:
        return None


def plot_model_comparison(
        pinn_dir: str | pathlib.Path,
        neuralode_dir: str | pathlib.Path,
        output_dir: str | pathlib.Path,
) -> None:
    """
    Produce side-by-side comparison plots for a PINN bundle and a neuralODE
    bundle.

    Generates the following plots in *output_dir*:

    * ``comparison_theta.{png,pdf}`` — mechanistic parameter vectors
      side-by-side (PINN ``theta_opt`` vs neuralODE ``theta_refined``).
    * ``comparison_timeseries_{etype}.{png,pdf}`` — fitted vs observed
      trajectories for each entity type, with one column for PINN and one for
      neuralODE.
    * ``comparison_loss.{png,pdf}`` — loss component overview for both models.

    Files that cannot be loaded are skipped with a warning.

    Args:
        pinn_dir:      Path to the PINN bundle directory
                       (e.g. ``…/pinn_bundle/``).
        neuralode_dir: Path to the neuralODE bundle directory
                       (e.g. ``…/neural_ode_bundle/``).
        output_dir:    Directory where comparison plots are written.
    """
    pinn_dir = pathlib.Path(pinn_dir)
    neuralode_dir = pathlib.Path(neuralode_dir)
    output_dir = pathlib.Path(output_dir)
    _ensure_dir(output_dir)

    _logger.info(
        "[bundle_analysis] comparison: pinn=%s  neuralode=%s  out=%s",
        pinn_dir, neuralode_dir, output_dir,
    )

    pinn_run_dir = pinn_dir.parent
    node_run_dir = neuralode_dir.parent

    # ------------------------------------------------------------------ #
    # Load theta vectors                                                  #
    # ------------------------------------------------------------------ #
    pinn_theta = _safe_array(
        np.load(pinn_dir / "theta_opt.npy")
        if (pinn_dir / "theta_opt.npy").is_file()
        else (np.load(pinn_run_dir / "theta_opt.npy") if (pinn_run_dir / "theta_opt.npy").is_file() else None)
    )
    node_theta = _safe_array(
        np.load(neuralode_dir / "theta_refined.npy")
        if (neuralode_dir / "theta_refined.npy").is_file()
        else None
    )

    # ------------------------------------------------------------------ #
    # Plot: theta comparison                                              #
    # ------------------------------------------------------------------ #
    _comparison_plot_theta(pinn_theta, node_theta, output_dir)

    # ------------------------------------------------------------------ #
    # Load loss data for comparison bar chart                             #
    # ------------------------------------------------------------------ #
    pinn_loss_rows = _read_csv_if_exists(pinn_run_dir / "pinn_loss_components.tsv")
    pinn_meta = _read_json(pinn_dir / "pinn_bundle_meta.json") or _read_json(pinn_run_dir / "pinn_metadata.json") or {}
    node_loss_rows = _read_csv_if_exists(node_run_dir / "neural_training_losses.tsv")
    node_meta = _read_json(neuralode_dir / "neural_ode_bundle_meta.json") or _read_json(
        node_run_dir / "neural_metadata.json") or {}

    _comparison_plot_loss(pinn_loss_rows, pinn_meta, node_loss_rows, node_meta, output_dir)

    # ------------------------------------------------------------------ #
    # Load timeseries data for comparison                                 #
    # ------------------------------------------------------------------ #
    pinn_ts = _read_csv_if_exists(pinn_run_dir / "pinn_fit_timeseries.tsv")
    node_ts = _read_csv_if_exists(node_run_dir / "neural_fit_timeseries.tsv")
    labels = _read_json(pinn_run_dir / "labels.json") or _read_json(node_run_dir / "labels.json")

    _comparison_plot_timeseries(pinn_ts, node_ts, labels, output_dir)

    _logger.info("[bundle_analysis] Comparison plots saved to %s", output_dir)


def _comparison_plot_theta(
        pinn_theta: np.ndarray | None,
        node_theta: np.ndarray | None,
        output_dir: pathlib.Path,
) -> None:
    """Bar chart comparing PINN theta_opt and neuralODE theta_refined."""
    if pinn_theta is None and node_theta is None:
        _logger.warning("[bundle_analysis] comparison: no theta data available.")
        return
    try:
        n_pinn = len(pinn_theta) if pinn_theta is not None else 0
        n_node = len(node_theta) if node_theta is not None else 0
        n_max = max(n_pinn, n_node)
        if n_max == 0:
            return

        x = np.arange(n_max)
        fig, ax = plt.subplots(figsize=(max(6, n_max * 0.4), 4))
        width = 0.38
        if pinn_theta is not None:
            ax.bar(x[:n_pinn] - width / 2, pinn_theta, width=width,
                   color="#4C72B0", alpha=0.85, edgecolor="k", lw=0.4, label="PINN θ_opt")
        if node_theta is not None:
            ax.bar(x[:n_node] + width / 2, node_theta, width=width,
                   color="#7B1FA2", alpha=0.85, edgecolor="k", lw=0.4, label="neuralODE θ_refined")
        ax.set_xticks(x)
        ax.set_xticklabels([f"θ{i}" for i in range(n_max)], rotation=70, ha="right", fontsize=7)
        ax.set_ylabel("Parameter value")
        ax.set_title("Model Comparison: Mechanistic Parameter Vectors", fontsize=10)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _savefig(fig, output_dir, "comparison_theta")
    except Exception as exc:
        _logger.warning("[bundle_analysis] comparison theta plot failed: %s", exc)


def _comparison_plot_loss(
        pinn_loss_rows: list[dict] | None,
        pinn_meta: dict,
        node_loss_rows: list[dict] | None,
        node_meta: dict,
        output_dir: pathlib.Path,
) -> None:
    """Grouped bar chart comparing key loss components."""
    _COMMON_KEYS = ["f1", "f2", "f3", "f4"]
    pinn_loss: dict[str, float] = {}
    node_loss: dict[str, float] = {}

    if pinn_loss_rows:
        pinn_loss = {k: float(v) for k, v in pinn_loss_rows[0].items() if k in _COMMON_KEYS}
    elif pinn_meta:
        pinn_loss = {k: float(pinn_meta[k]) for k in _COMMON_KEYS if k in pinn_meta}

    if node_loss_rows:
        last = node_loss_rows[-1]
        for k, mapping in [("f1", "neural_loss_phospho"), ("f2", "neural_loss_abundance"),
                           ("f3", "neural_loss_k_act_prior"), ("f4", "neural_loss_mrna")]:
            if mapping in last:
                node_loss[k] = float(last[mapping])
    elif node_meta:
        for k in _COMMON_KEYS:
            if k in node_meta:
                node_loss[k] = float(node_meta[k])

    if not pinn_loss and not node_loss:
        _logger.warning("[bundle_analysis] comparison: no loss data for either model.")
        return
    try:
        all_keys = sorted(set(list(pinn_loss.keys()) + list(node_loss.keys())))
        _PRETTY = {"f1": "Phospho (f₁)", "f2": "Abund. (f₂)",
                   "f3": "Reg. (f₃)", "f4": "mRNA (f₄)"}
        x = np.arange(len(all_keys))
        width = 0.38
        fig, ax = plt.subplots(figsize=(max(5, len(all_keys) * 1.2), 4))
        if pinn_loss:
            pinn_vals = [pinn_loss.get(k, 0.0) for k in all_keys]
            ax.bar(x - width / 2, pinn_vals, width=width,
                   color="#4C72B0", alpha=0.85, edgecolor="k", lw=0.4, label="PINN")
        if node_loss:
            node_vals = [node_loss.get(k, 0.0) for k in all_keys]
            ax.bar(x + width / 2, node_vals, width=width,
                   color="#7B1FA2", alpha=0.85, edgecolor="k", lw=0.4, label="neuralODE")
        ax.set_xticks(x)
        ax.set_xticklabels([_PRETTY.get(k, k) for k in all_keys], fontsize=9)
        ax.set_ylabel("Loss value")
        ax.set_title("Model Comparison: Loss Components", fontsize=10)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        _savefig(fig, output_dir, "comparison_loss")
    except Exception as exc:
        _logger.warning("[bundle_analysis] comparison loss plot failed: %s", exc)


def _comparison_plot_timeseries(
        pinn_ts: list[dict] | None,
        node_ts: list[dict] | None,
        labels_json: dict | None,
        output_dir: pathlib.Path,
) -> None:
    """Side-by-side timeseries comparison for each entity type."""
    if not pinn_ts and not node_ts:
        _logger.warning("[bundle_analysis] comparison: no timeseries data for either model.")
        return
    try:
        def _group(rows):
            g: dict[str, dict[str, list]] = {}
            if not rows:
                return g
            for row in rows:
                etype = str(row.get("entity_type", "unknown"))
                entity = str(row.get("entity", "unknown"))
                g.setdefault(etype, {}).setdefault(entity, []).append(row)
            return g

        pinn_grouped = _group(pinn_ts)
        node_grouped = _group(node_ts)
        all_etypes = sorted(set(list(pinn_grouped.keys()) + list(node_grouped.keys())))

        for etype in all_etypes:
            pe = pinn_grouped.get(etype, {})
            ne = node_grouped.get(etype, {})
            all_enames = sorted(set(list(pe.keys()) + list(ne.keys())))
            if not all_enames:
                continue

            ncols = min(4, len(all_enames))
            nrows = (len(all_enames) + ncols - 1) // ncols
            fig, axes = plt.subplots(
                nrows, ncols * 2,
                figsize=(3.0 * ncols * 2, 2.5 * nrows),
                squeeze=False,
            )

            for en_idx, ename in enumerate(all_enames):
                row_i = en_idx // ncols
                col_i = (en_idx % ncols) * 2  # left = PINN, right = neuralODE

                for col_offset, model_name, rows_d, sim_key, color in [
                    (0, "PINN", pe.get(ename, []), "value_sim", "#4C72B0"),
                    (1, "neuralODE", ne.get(ename, []), "value_neural", "#7B1FA2"),
                ]:
                    ax = axes[row_i, col_i + col_offset]
                    if rows_d:
                        rows_sorted = sorted(rows_d, key=lambda r: r.get("time", 0))
                        t_vals = np.array([r.get("time", 0) for r in rows_sorted], dtype=float)
                        sim = np.array([r.get(sim_key, np.nan) for r in rows_sorted], dtype=float)
                        obs_k = "value_obs" if model_name == "PINN" else "value_observed"
                        obs = np.array([r.get(obs_k, np.nan) for r in rows_sorted], dtype=float)
                        ax.plot(t_vals, sim, color=color, lw=1.5, label=model_name)
                        mask = np.isfinite(obs)
                        if mask.any():
                            ax.scatter(t_vals[mask], obs[mask], s=16, color="#E91E63",
                                       zorder=5, label="obs")
                        if en_idx == 0 and col_offset == 0:
                            ax.legend(fontsize=5)
                    else:
                        ax.text(0.5, 0.5, "n/a", transform=ax.transAxes,
                                ha="center", va="center", fontsize=8, color="gray")
                    ax.set_title(f"{ename}\n({model_name})", fontsize=6)
                    ax.tick_params(labelsize=5)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)

            for ax in axes.flatten()[len(all_enames) * 2:]:
                ax.set_visible(False)

            fig.suptitle(f"Comparison: {etype} — PINN vs neuralODE", fontsize=10)
            fig.tight_layout()
            safe_etype = etype.replace(" ", "_").replace("/", "_")
            _savefig(fig, output_dir, f"comparison_timeseries_{safe_etype}")
    except Exception as exc:
        _logger.warning("[bundle_analysis] comparison timeseries plot failed: %s", exc)
