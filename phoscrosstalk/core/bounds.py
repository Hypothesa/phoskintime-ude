# SPDX-License-Identifier: MIT
"""
Optimistix-based objective functions and parameter fitting for the phospho-network.

Primary fitting path (canonical Diffrax + Optimistix approach):
  - ODE solve inside the optimization objective using diffrax.Tsit5.
  - diffrax.SaveAt(ts=...) with explicit saved timepoints.
  - diffrax.DirectAdjoint() for differentiating through the ODE solve (required
    because Optimistix least-squares solvers use forward-mode autodiff).
  - Optimistix LevenbergMarquardt with optx.least_squares for the main fitting path.
  - Residual vector (not scalar) as the optimization objective.

Loss components (diagnostics, computed from residuals):
  f1 : phosphosite relative-signal loss – mean(W_data  * (P_sim - P_data)^2)
  f2 : protein abundance loss       – mean(W_prot  * (A_sim - A_data)^2)
  f3 : regularisation               – L2 + Laplacian network term
  f4 : mRNA / R_rna state loss      – mean(W_mrna  * (R_sim - R_obs)^2)
                                      zero when no RNA data provided

Residual vector structure (for optx.least_squares):
  [sqrt(w_phospho*W_data) * (P_sim - P_data),   shape: (N*T_prot,)
   sqrt(w_abundance*W_prot) * (A_sim - A_data),  shape: (K_obs*T_prot,)
   sqrt(w_mrna*W_mrna) * (R_sim - R_obs),        shape: (n_rna,)
   sqrt(reg_lambda) * theta,                      shape: (n_var,)
   sqrt(lambda_net) * alpha_net_reg]              shape: (M,)  [when lambda_net>0]

State layout: y = [R_rna, S, A, Kdyn, p]  (dim = 3*K + M + N)
"""


















import numpy as np


def create_bounds(K, M, N, bounds=None):
    """
    Create lower and upper bound vectors for the optimization parameter space.

    The optimized parameter vector is stored in transformed coordinates. Positive
    rate parameters are represented on a log scale, while the four gamma
    parameters are represented as raw signed values used by the parameter
    decoder.

    ``k_act`` and ``s_prod`` are not optimization variables. They are derived
    from input data through the rate-construction functions. Therefore, the
    parameter dimension is:

    ``2 * K + 2 + 3 * M + N + 4``

    The parameter blocks are ordered as:

    - ``k_deact``: protein signalling deactivation rates, length ``K``.
    - ``d_deg``: protein degradation rates, length ``K``.
    - ``beta_g``: global crosstalk coupling strength, scalar.
    - ``beta_l``: local crosstalk coupling strength, scalar.
    - ``alpha``: kinase-site activation strengths, length ``M``.
    - ``kK_act``: kinase activation rates, length ``M``.
    - ``kK_deact``: kinase deactivation rates, length ``M``.
    - ``k_off``: phosphosite dephosphorylation rates, length ``N``.
    - ``gamma`` values: signed regulatory coupling parameters, length ``4``.

    Args:
        K (int):
            Number of model proteins.

        M (int):
            Number of kinases.

        N (int):
            Number of phosphosites.

        bounds (types.SimpleNamespace | None, optional):
            Optional configuration namespace corresponding to the ``[bounds]``
            section of ``config.toml``. When provided, the following attributes
            override the built-in defaults:

            - ``rate_min``: lower bound for ALL positive rate parameters.
            - ``rate_max``: generic upper bound; only used where no dedicated
              ceiling exists.
            - ``protein_degradation_max``: upper bound for ``d_deg``.
            - ``k_deact_max``: upper bound for ``k_deact``; separate from
              ``rate_max`` so deactivation rates can be constrained tightly.
            - ``kinase_rate_max``: upper bound for ``kK_act`` and ``kK_deact``.
            - ``phosphatase_rate_max``: upper bound for ``k_off``.
            - ``beta_coupling_max``: upper bound for ``beta_g`` and ``beta_l``;
              separate from ``rate_max`` to prevent large crosstalk coupling.
            - ``alpha_min``: lower bound for ``alpha``; prevents collapse near
              zero which would silence kinase contributions entirely.
            - ``gamma_abs_max``: absolute bound for the raw gamma parameters
              (tanh-encoded; NOT log-space).

            Attributes not consumed here (no effect on ``create_bounds``):

            - ``rna_max``: hard clip for ``R_rna`` in ``make_rhs()`` / simulation
              code; NOT a parameter bound and NOT used by ``create_bounds()``.
            - ``abundance_max``: hard clip for protein abundance ``A`` in
              ``make_rhs()`` / simulation code; NOT a parameter bound and NOT
              used by ``create_bounds()``.

            If ``bounds`` is ``None`` or an attribute is missing, the function
            falls back to hard-coded defaults.

    Returns:
        (tuple): ``(xl, xu, dim)`` where ``xl`` is the lower-bound vector of shape
            ``(dim,)``, ``xu`` is the upper-bound vector of shape ``(dim,)``, and
            ``dim`` is the total number of optimization variables.
            Bounds for positive biological rates are in log space; bounds for gamma
            parameters are in raw parameter space.
    """
    # Resolve bound values from config or fall back to hard-coded defaults.
    if bounds is not None:
        _rate_min = float(getattr(bounds, "rate_min", 1e-5))
        _rate_max = float(getattr(bounds, "rate_max", 10.0))
        _ddeg_max = float(getattr(bounds, "protein_degradation_max", 0.5))
        _kdeact_max = float(getattr(bounds, "k_deact_max", 2.0))
        _kin_max = float(getattr(bounds, "kinase_rate_max", 3.0))
        _phos_max = float(getattr(bounds, "phosphatase_rate_max", 5.0))
        _beta_max = float(getattr(bounds, "beta_coupling_max", 3.0))
        _alpha_min = float(getattr(bounds, "alpha_min", 0.01))
        _gamma_max = float(getattr(bounds, "gamma_abs_max", 3.0))
        # rna_max is consumed by make_rhs() as a clipping value, not by create_bounds().
        # abundance_max is consumed by make_rhs() / simulation code as a clipping value,
        # not by create_bounds().
    else:
        _rate_min = 1e-5
        _rate_max = 10.0
        _ddeg_max = 0.5
        _kdeact_max = 2.0
        _kin_max = 3.0
        _phos_max = 5.0
        _beta_max = 3.0
        _alpha_min = 0.01
        _gamma_max = 3.0

    dim = 2 * K + 2 + 3 * M + N + 4
    xl, xu = np.zeros(dim), np.zeros(dim)
    idx = 0
    # Protein: k_deact, d_deg (k_act and s_prod removed – derived from data)
    # k_deact — dedicated ceiling separate from generic rate_max
    xl[idx: idx + K] = np.log(_rate_min)
    xu[idx: idx + K] = np.log(_kdeact_max)
    idx += K  # k_deact
    # d_deg (restricted upper bound for biological plausibility)
    xl[idx: idx + K] = np.log(_rate_min)
    xu[idx: idx + K] = np.log(_ddeg_max)
    idx += K
    # Coupling — dedicated beta_coupling_max ceiling, not generic rate_max
    xl[idx] = np.log(_rate_min)
    xu[idx] = np.log(_beta_max)
    idx += 1  # beta_g
    xl[idx] = np.log(_rate_min)
    xu[idx] = np.log(_beta_max)
    idx += 1  # beta_l
    # Kinase: alpha, kK_act, kK_deact
    # alpha — dedicated lower bound to prevent collapse near zero
    xl[idx: idx + M] = np.log(_alpha_min)
    xu[idx: idx + M] = np.log(_rate_max)
    idx += M  # alpha
    xl[idx: idx + M] = np.log(_rate_min)
    xu[idx: idx + M] = np.log(_kin_max)
    idx += M
    xl[idx: idx + M] = np.log(_rate_min)
    xu[idx: idx + M] = np.log(_kin_max)
    idx += M
    # Site: k_off
    xl[idx: idx + N] = np.log(_rate_min)
    xu[idx: idx + N] = np.log(_phos_max)
    idx += N
    # Gammas (tanh raw)
    xl[idx: idx + 4] = -_gamma_max
    xu[idx: idx + 4] = _gamma_max
    idx += 4
    return xl, xu, dim
