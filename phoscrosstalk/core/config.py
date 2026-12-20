"""
Model dimensions and the configuration sections the neural ODE and UDE read.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


@dataclass(frozen=True, slots=True)
class ModelDims:
    """Per-run immutable model dimensions."""

    K: int
    M: int
    N: int
    _current = None

    def __post_init__(self):
        for name, val in [("K", self.K), ("M", self.M), ("N", self.N)]:
            if not isinstance(val, (int, np.integer)) or int(val) <= 0:
                raise ValueError(f"ModelDims.{name} must be a positive int; got {val!r}")
            object.__setattr__(self, name, int(val))

    @classmethod
    def set_dims(cls, k, m, n) -> "ModelDims":
        """Compatibility constructor for explicit K/M/N values."""
        dims = cls(K=k, M=m, N=n)
        cls._current = dims
        return dims

    @classmethod
    def from_data(cls, P_data, A_data, kin_to_prot_idx) -> "ModelDims":
        """Infer immutable K/M/N directly from loaded data arrays."""
        N = int(np.asarray(P_data).shape[0])
        K = int(np.asarray(A_data).shape[0]) if (A_data is not None and np.asarray(A_data).size > 0) else N
        M = int(len(kin_to_prot_idx))
        dims = cls(K=K, M=M, N=N)
        cls._current = dims
        return dims

    @classmethod
    def current(cls) -> "ModelDims | None":
        """Return the latest constructed dims for compatibility paths."""
        return cls._current

# Defaults for the sections the two models read.  Values are unchanged from
# phoscrosstalk/config.py at commit 5baae9b.
_DEFAULTS = {
    "model": {
        "mechanism": "dist",
    },
    "optimisation": {
        "lambda_net": 0.0001,
        "reg_lambda": 0.0001,
    },
    "loss_weights": {
        "phospho": 1.0,
        "abundance": 1.0,
        "mrna": 1.0,
        "reg": 1.0,
    },
    "solver": {
        "ode_solver": "tsit5",
        "ode_adjoint": "forward",
        "rtol": 1e-6,
        "atol": 1e-9,
        "max_steps": 16384,
        "dt0": 0.01,
        "root_find_max_steps": 10,
    },
    "time": {
        "interpolation": "piecewise_constant",
    },
    "derived_rates": {
        "s_prod_fn": "softplus",
        "rna_relax": 0.1,
    },
    "bounds": {
        "rate_min": 1e-5,
        "rate_max": 10.0,
        "protein_degradation_max": 0.5,
        "k_deact_max": 2.0,  # upper bound for k_deact, separate from rate_max
        "kinase_rate_max": 3.0,
        "phosphatase_rate_max": 5.0,
        "beta_coupling_max": 3.0,  # upper bound for beta_g / beta_l
        "alpha_min": 0.01,  # lower bound for alpha, prevents collapse near zero
        "gamma_abs_max": 2.0,
        "rna_max": 10.0,  # used in make_rhs() R_rna clip; NOT in create_bounds()
        "abundance_max": 5.0,  # used in make_rhs() A clip / simulation; NOT in create_bounds()
    },
    # Dense / continuous output after fitting.
    # Does NOT affect the optimisation loss; purely for post-fit export and
    # dashboard visualisation.
    "simulation": {
        # Run a dense-grid forward simulation after fitting and save the output.
        "dense_output": True,
        # Number of uniformly-spaced time points in [0, t_max_observed].
        "dense_n_points": 200,
        # Label written to the interpolation_method column in the dense output TSV.
        "dense_interpolation": "diffrax_dense",
        # Write protein_fit_timeseries_dense.tsv to the output directory.
        "save_dense": True,
    },
    # Post-fit neural latent-rate refinement (optional).
    # Only active when enabled = true.  Old configs without this section
    # default to enabled = false and are entirely unaffected.
    "neural_ode": {
        # Set to true to run the neural latent-rate refinement stage.
        "enabled": False,
        # Bool Flag for learning all parameters.
        "learn_theta": False,
        # MLP hidden layer width.
        "width": 32,
        # MLP depth (number of hidden layers).
        "depth": 2,
        # Number of Optimistix GradientDescent training steps.
        "steps": 500,
        # Gradient-descent learning rate.
        "learning_rate": 1e-3,
        # Regularisation weight toward mechanistic k_act prior.
        "prior_weight_k_act": 1.0,
        # Regularisation weight toward mechanistic s_prod prior.
        "prior_weight_s_prod": 1.0,
        # Phosphosite data loss weight.
        "data_weight_phospho": 1.0,
        # Protein abundance data loss weight.
        "data_weight_abundance": 1.0,
        # mRNA data loss weight.
        "data_weight_mrna": 1.0,
        # JAX random seed for neural parameter initialisation.
        "seed": 0,
        # Diffrax ODE relative tolerance used during neural training.
        "rtol": 1e-5,
        # Diffrax ODE absolute tolerance used during neural training.
        "atol": 1e-7,
        # Diffrax ODE initial step size.
        "dt0": 0.01,
        # Maximum Diffrax ODE internal steps during neural training.
        "max_steps": 65536,
        # Write dense neural-refined timeseries for dashboard visualisation.
        "save_dense": True,
        # Number of time points in the dense neural output grid.
        "dense_n_points": 200,
        # Use Optax optimiser (True) instead of Optimistix GradientDescent (False).
        "use_optax": True,
        # Optax optimiser name: "adabelief" | "adam" | "sgd" | "lbfgs" etc.
        "optimizer": "adabelief",
        # Optax training loop style: "python" (eager) or "scan" (jax.lax.scan).
        "optax_loop": "python",
        # Log training progress every N steps.
        "print_every": 250,
    },
    # PINN / Universal ODE augmentation mode.
    # Only active when enabled = true.  Old configs without this section
    # default to enabled = false and are entirely unaffected.
    # When enabled = true, mechanistic multistart and post-fit neuralODE are
    # bypassed.  A single-start PINN optimisation is run instead.
    "pinn": {
        # Set to true to enable PINN mode (bypasses mechanistic multistart
        # and post-fit neuralODE).
        "enabled": False,
        # Architecture
        "width_size": 64,
        "depth": 2,
        "activation": "tanh",
        # Regularisation
        "lambda_pinn": 0.1,
        "regularize": "residual_l2",
        # Optimisation
        "max_steps": 500,
        "learning_rate": 1e-3,
        "rtol": 1e-8,
        "atol": 1e-8,
        "seed": 0,
        "verbose": True,
        "print_every": 50,
        "grad_clip": 1.0,
        "optimizer": "adam",
        # Runtime
        "use_max_machine_threads": True,
    },
    # Diagnostic / developer flags.  All default to False so production runs
    # are completely unaffected.
    "debug": {
        # When True, capture jaxpr (JAX computation graph) for each major
        # flow step and save HTML + PDF reports under <output_dir>/jaxpr_reports/.
        # Requires WeasyPrint for PDF output; HTML is always saved.
        "save_jaxpr_reports": False,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge *override* into *base* recursively; returns merged copy."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def load_config(path: str | None = None) -> SimpleNamespace:
    """
    Parse *path* (a TOML file) and return a :class:`SimpleNamespace` containing
    all configuration sections as nested :class:`SimpleNamespace` objects.

    If *path* is ``None`` or the file does not exist the built-in defaults are
    used instead – no error is raised so the caller can detect and report the
    missing file.

    Args:
        path: Path to a ``config.toml`` file. Defaults to ``None``.

    Returns:
        SimpleNamespace with sections corresponding to config.toml sections.
    """
    merged = dict(_DEFAULTS)

    if path is not None and os.path.exists(path):
        with open(path, "rb") as fh:
            toml_data = tomllib.load(fh)
        merged = _deep_merge(_DEFAULTS, toml_data)

    def _to_ns(d):
        if isinstance(d, dict):
            return SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
        return d

    cfg = _to_ns(merged)

    # ------------------------------------------------------------------
    # Normalize string-valued config fields after TOML/default merge.

    cfg.time.interpolation = str(
        getattr(cfg.time, "interpolation", "piecewise_constant")
    ).lower()

    return cfg
