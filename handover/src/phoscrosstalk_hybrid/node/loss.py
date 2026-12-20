"""
Losses of the two training modes and the mechanistic reference solve.

Both loss factories return ``loss_fn(params, args) -> (total, aux)`` where
``aux`` is the 7-tuple ``(phospho, abundance, mrna, k_act_prior, s_prod_prior,
theta_prior, trajectory_prior)``.
"""

from __future__ import annotations

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from phoscrosstalk_hybrid.core.mechanisms import make_rhs
from phoscrosstalk_hybrid.node.model import make_neural_rate_fns

# Penalty value for non-finite ODE results during neural training.
_NEURAL_PENALTY: float = 1e6

# ---------------------------------------------------------------------------
# Mechanistic rate priors
# ---------------------------------------------------------------------------

def _evaluate_mechanistic_rate_priors(k_act_fn, s_prod_fn, t_obs: np.ndarray):
    """
    Evaluate mechanistic k_act/s_prod priors at observed times.

    Tries a JAX-vmap path first. Falls back to the Python loop if the derived
    rate closures contain NumPy/Python logic that is not JAX-traceable.
    """
    t_obs_j = jnp.asarray(t_obs, dtype=jnp.float64)

    try:
        k_vals_j = jax.vmap(k_act_fn)(t_obs_j)  # (T_obs, K)
        s_vals_j = jax.vmap(s_prod_fn)(t_obs_j)  # (T_obs, K)

        k_vals = np.asarray(k_vals_j, dtype=np.float64).T
        s_vals = np.asarray(s_vals_j, dtype=np.float64).T

        if not np.all(np.isfinite(k_vals)) or not np.all(np.isfinite(s_vals)):
            raise FloatingPointError("non-finite vmap rate prior values")

        return k_vals, s_vals, "jax.vmap"

    except (
        jax.errors.TracerBoolConversionError,
        jax.errors.ConcretizationTypeError,
        jax.errors.UnexpectedTracerError,
        TypeError,
        # JAX vmap can raise RuntimeError/ValueError for non-traceable closures
        # (e.g. closures that call numpy/scipy internally). Fall back to the
        # Python loop which evaluates each time point individually.
        RuntimeError,
        ValueError,
    ):
        k_vals = np.stack(
            [np.asarray(k_act_fn(float(ti)), dtype=np.float64) for ti in t_obs],
            axis=1,
        )
        s_vals = np.stack(
            [np.asarray(s_prod_fn(float(ti)), dtype=np.float64) for ti in t_obs],
            axis=1,
        )
        return k_vals, s_vals, "python-loop"


def _eval_neural_rates_on_observed_grid(
        model,
        *,
        t_obs_j: jax.Array,
        t_max_j: jax.Array,
        k_act_init_obs_j: jax.Array,
        s_prod_init_obs_j: jax.Array,
):
    """
    Evaluate neural k_hat/s_hat on all observed times using vmap.

    Inputs:
        k_act_init_obs_j: (K, T_obs)
        s_prod_init_obs_j: (K, T_obs)

    Returns:
        k_hats_obs: (K, T_obs)
        s_hats_obs: (K, T_obs)
    """
    t_norms = jnp.clip(t_obs_j / t_max_j, 0.0, 1.0)[:, None]
    k_priors_obs = k_act_init_obs_j.T
    s_priors_obs = s_prod_init_obs_j.T
    features_obs = jnp.concatenate([t_norms, k_priors_obs, s_priors_obs], axis=1)

    k_hats_obs, s_hats_obs = jax.vmap(model)(features_obs)
    return k_hats_obs.T, s_hats_obs.T

# ---------------------------------------------------------------------------
# Shared loss terms
# ---------------------------------------------------------------------------

def _data_terms(
        xs: jax.Array,
        *,
        K: int,
        M: int,
        abundance_max: float,
        prot_idx_solver_j: jax.Array,
        P_data_j: jax.Array,
        A_scaled_j: jax.Array,
        prot_idx_j: jax.Array,
        W_data_j: jax.Array,
        W_prot_j: jax.Array,
        has_mrna: bool,
        rna_j: jax.Array | None,
        mrna_idx_j: jax.Array | None,
        rna_prot_idx_j: jax.Array | None,
        W_rna_j: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Weighted mean-square misfits ``(f_phospho, f_abund, f_mrna)``.

    ``xs`` is the trajectory ``(T_all, 3K+M+N)`` on the union time grid.  Each
    term is divided by the number of observed entries, not by the weight sum.
    """
    n_p = max(1, int(P_data_j.size))
    n_A = max(1, int(A_scaled_j.size))
    has_abundance = A_scaled_j.size > 0
    n_rna = max(1, int(rna_j.size)) if (has_mrna and rna_j is not None) else 1

    xs_prot = xs[prot_idx_solver_j, :]
    P_sim = jnp.clip(xs_prot[:, 3 * K + M:], 0.0, None).T
    A_sim = jnp.clip(xs_prot[:, 2 * K: 3 * K], 0.0, abundance_max).T

    diff_p = P_sim - P_data_j
    f_phospho = jnp.sum(W_data_j * diff_p * diff_p) / jnp.asarray(
        n_p, dtype=jnp.float64
    )

    if has_abundance:
        A_sim_obs = A_sim[prot_idx_j, :]
        diff_A = A_sim_obs - A_scaled_j
        f_abund = jnp.sum(W_prot_j * diff_A * diff_A) / jnp.asarray(
            n_A, dtype=jnp.float64
        )
    else:
        f_abund = jnp.asarray(0.0, dtype=jnp.float64)

    if has_mrna and rna_j is not None and mrna_idx_j is not None:
        xs_rna = xs[mrna_idx_j, :]
        R_sim_rna = jnp.clip(xs_rna[:, :K], 0.0, 20.0).T
        R_sim_matched = R_sim_rna[rna_prot_idx_j, :]
        diff_R = R_sim_matched - rna_j
        f_mrna = jnp.sum(W_rna_j * diff_R * diff_R) / jnp.asarray(
            n_rna, dtype=jnp.float64
        )
    else:
        f_mrna = jnp.asarray(0.0, dtype=jnp.float64)

    return f_phospho, f_abund, f_mrna


def _rate_prior_terms(
        model: eqx.Module,
        *,
        K: int,
        t_obs_j: jax.Array,
        t_max_j: jax.Array,
        k_act_init_obs_j: jax.Array,
        s_prod_init_obs_j: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Mean-square distance of the neural rates from the mechanistic rates."""
    T_obs = t_obs_j.shape[0]
    k_hats_obs, s_hats_obs = _eval_neural_rates_on_observed_grid(
        model,
        t_obs_j=t_obs_j,
        t_max_j=t_max_j,
        k_act_init_obs_j=k_act_init_obs_j,
        s_prod_init_obs_j=s_prod_init_obs_j,
    )

    diff_k = k_hats_obs - k_act_init_obs_j
    diff_s = s_hats_obs - s_prod_init_obs_j
    n_rates = jnp.asarray(float(K * T_obs), dtype=jnp.float64)

    f_k_prior = jnp.sum(diff_k * diff_k) / n_rates
    f_s_prior = jnp.sum(diff_s * diff_s) / n_rates

    return f_k_prior, f_s_prior

# ---------------------------------------------------------------------------
# Loss factories
# ---------------------------------------------------------------------------

def _make_neural_loss_fn(
        *,
        K: int,
        M: int,
        N: int,
        mechanism: str,
        theta_j: jax.Array,
        y0_j: jax.Array,
        t0_val: float,
        t1_val: float,
        t_eval_j: jax.Array,
        prot_idx_solver_j: jax.Array,
        prev_site_idx_j: jax.Array,
        Cg_j: jax.Array,
        Cl_j: jax.Array,
        K_sk_j: jax.Array,
        R_j: jax.Array,
        La_j: jax.Array,
        spi_j: jax.Array,
        k2p_j: jax.Array,
        rmp_j: jax.Array,
        rmk_j: jax.Array,
        P_data_j: jax.Array,
        A_scaled_j: jax.Array,
        prot_idx_j: jax.Array,
        W_data_j: jax.Array,
        W_prot_j: jax.Array,
        t_obs_j: jax.Array,
        k_act_init_obs_j: jax.Array,
        s_prod_init_obs_j: jax.Array,
        t_max: float,
        has_mrna: bool,
        rna_j: jax.Array | None,
        mrna_idx_j: jax.Array | None,
        rna_prot_idx_j: jax.Array | None,
        W_rna_j: jax.Array | None,
        w_phospho: float,
        w_abundance: float,
        w_mrna: float,
        prior_weight_k_act: float,
        prior_weight_s_prod: float,
        rtol: float,
        atol: float,
        dt0: float,
        max_steps: int,
        rna_relax: float,
        abundance_max: float,
        k_act_init_fn,
        s_prod_init_fn,
        static,
):
    """Build the frozen-theta neural loss function."""
    t_max_j = jnp.asarray(t_max, dtype=jnp.float64)
    penalty_j = jnp.asarray(_NEURAL_PENALTY, dtype=jnp.float64)

    ode_static_args = (
        theta_j,
        Cg_j,
        Cl_j,
        spi_j,
        K_sk_j,
        R_j,
        La_j,
        k2p_j,
        rmp_j,
        rmk_j,
        prev_site_idx_j,
    )

    sctrl = diffrax.PIDController(rtol=rtol, atol=atol)
    saveat = diffrax.SaveAt(ts=t_eval_j)
    adjoint = diffrax.RecursiveCheckpointAdjoint()

    def neural_loss_fn(params, _args):
        model = eqx.combine(params, static)

        _k_hat_fn, _s_hat_fn = make_neural_rate_fns(
            model,
            t_max_j=t_max_j,
            k_act_init_fn=k_act_init_fn,
            s_prod_init_fn=s_prod_init_fn,
        )

        rhs_fn = make_rhs(
            K,
            M,
            N,
            mechanism,
            k_act_fn=_k_hat_fn,
            s_prod_fn=_s_hat_fn,
            rna_relax=rna_relax,
            abundance_max=abundance_max,
        )

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(rhs_fn),
            diffrax.Tsit5(),
            t0=t0_val,
            t1=t1_val,
            dt0=dt0,
            y0=y0_j,
            args=ode_static_args,
            saveat=saveat,
            stepsize_controller=sctrl,
            max_steps=max_steps,
            adjoint=adjoint,
            throw=False,
        )

        xs = sol.ys
        solve_ok = jnp.all(jnp.isfinite(xs)) & (
                sol.result == diffrax.RESULTS.successful
        )

        f_phospho, f_abund, f_mrna = _data_terms(
            xs,
            K=K,
            M=M,
            abundance_max=abundance_max,
            prot_idx_solver_j=prot_idx_solver_j,
            P_data_j=P_data_j,
            A_scaled_j=A_scaled_j,
            prot_idx_j=prot_idx_j,
            W_data_j=W_data_j,
            W_prot_j=W_prot_j,
            has_mrna=has_mrna,
            rna_j=rna_j,
            mrna_idx_j=mrna_idx_j,
            rna_prot_idx_j=rna_prot_idx_j,
            W_rna_j=W_rna_j,
        )

        f_k_prior, f_s_prior = _rate_prior_terms(
            model,
            K=K,
            t_obs_j=t_obs_j,
            t_max_j=t_max_j,
            k_act_init_obs_j=k_act_init_obs_j,
            s_prod_init_obs_j=s_prod_init_obs_j,
        )

        total = (
                jnp.asarray(w_phospho, dtype=jnp.float64) * f_phospho
                + jnp.asarray(w_abundance, dtype=jnp.float64) * f_abund
                + jnp.asarray(w_mrna, dtype=jnp.float64) * f_mrna
                + jnp.asarray(prior_weight_k_act, dtype=jnp.float64) * f_k_prior
                + jnp.asarray(prior_weight_s_prod, dtype=jnp.float64) * f_s_prior
        )

        total = jnp.where(jnp.isfinite(total), total, penalty_j)
        total = jnp.where(solve_ok, total, penalty_j)

        f_phospho = jnp.where(jnp.isfinite(f_phospho), f_phospho, penalty_j)
        f_abund = jnp.where(jnp.isfinite(f_abund), f_abund, penalty_j)
        f_mrna = jnp.where(jnp.isfinite(f_mrna), f_mrna, penalty_j)
        f_k_prior = jnp.where(jnp.isfinite(f_k_prior), f_k_prior, penalty_j)
        f_s_prior = jnp.where(jnp.isfinite(f_s_prior), f_s_prior, penalty_j)

        zero = jnp.asarray(0.0, dtype=jnp.float64)
        return (
            total,
            (
                f_phospho,
                f_abund,
                f_mrna,
                f_k_prior,
                f_s_prior,
                zero,  # f_theta_prior
                zero,  # f_traj_prior
            ),
        )

    return neural_loss_fn

def _solve_mechanistic_reference(
        *,
        K: int,
        M: int,
        N: int,
        mechanism: str,
        theta_j: jax.Array,
        y0_j: jax.Array,
        t0_val: float,
        t1_val: float,
        t_eval_j: jax.Array,
        prev_site_idx_j: jax.Array,
        Cg_j: jax.Array,
        Cl_j: jax.Array,
        K_sk_j: jax.Array,
        R_j: jax.Array,
        La_j: jax.Array,
        spi_j: jax.Array,
        k2p_j: jax.Array,
        rmp_j: jax.Array,
        rmk_j: jax.Array,
        k_act_fn,
        s_prod_fn,
        rtol: float,
        atol: float,
        dt0: float,
        max_steps: int,
        rna_relax: float,
        abundance_max: float,
) -> jax.Array:
    """Solve the original mechanistic ODE once for trajectory regularisation."""
    rhs_mech = make_rhs(
        K,
        M,
        N,
        mechanism,
        k_act_fn=k_act_fn,
        s_prod_fn=s_prod_fn,
        rna_relax=rna_relax,
        abundance_max=abundance_max,
    )

    ode_args = (
        theta_j,
        Cg_j,
        Cl_j,
        spi_j,
        K_sk_j,
        R_j,
        La_j,
        k2p_j,
        rmp_j,
        rmk_j,
        prev_site_idx_j,
    )

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs_mech),
        diffrax.Tsit5(),
        t0=t0_val,
        t1=t1_val,
        dt0=dt0,
        y0=y0_j,
        args=ode_args,
        saveat=diffrax.SaveAt(ts=t_eval_j),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
        throw=False,
    )

    xs = jnp.asarray(sol.ys, dtype=jnp.float64)
    xs = jnp.where(jnp.isfinite(xs), xs, 0.0)
    return xs

def _make_joint_loss_fn(
        *,
        K: int,
        M: int,
        N: int,
        mechanism: str,
        theta_init_j: jax.Array,
        theta_lower_j: jax.Array | None,
        theta_upper_j: jax.Array | None,
        xs_mech_ref_j: jax.Array,
        y0_j: jax.Array,
        t0_val: float,
        t1_val: float,
        t_eval_j: jax.Array,
        prot_idx_solver_j: jax.Array,
        prev_site_idx_j: jax.Array,
        Cg_j: jax.Array,
        Cl_j: jax.Array,
        K_sk_j: jax.Array,
        R_j: jax.Array,
        La_j: jax.Array,
        spi_j: jax.Array,
        k2p_j: jax.Array,
        rmp_j: jax.Array,
        rmk_j: jax.Array,
        P_data_j: jax.Array,
        A_scaled_j: jax.Array,
        prot_idx_j: jax.Array,
        W_data_j: jax.Array,
        W_prot_j: jax.Array,
        t_obs_j: jax.Array,
        k_act_init_obs_j: jax.Array,
        s_prod_init_obs_j: jax.Array,
        t_max: float,
        has_mrna: bool,
        rna_j: jax.Array | None,
        mrna_idx_j: jax.Array | None,
        rna_prot_idx_j: jax.Array | None,
        W_rna_j: jax.Array | None,
        w_phospho: float,
        w_abundance: float,
        w_mrna: float,
        prior_weight_k_act: float,
        prior_weight_s_prod: float,
        prior_weight_theta: float,
        prior_weight_traj: float,
        rtol: float,
        atol: float,
        dt0: float,
        max_steps: int,
        rna_relax: float,
        abundance_max: float,
        k_act_init_fn,
        s_prod_init_fn,
        static,
):
    """Build the joint neural + theta loss function."""
    t_max_j = jnp.asarray(t_max, dtype=jnp.float64)
    penalty_j = jnp.asarray(_NEURAL_PENALTY, dtype=jnp.float64)

    sctrl = diffrax.PIDController(rtol=rtol, atol=atol)
    saveat = diffrax.SaveAt(ts=t_eval_j)
    adjoint = diffrax.RecursiveCheckpointAdjoint()

    has_theta_bounds = theta_lower_j is not None and theta_upper_j is not None

    def joint_loss_fn(params, _args):
        joint_model = eqx.combine(params, static)
        neural_model = joint_model.neural

        theta_raw = jnp.asarray(joint_model.theta, dtype=jnp.float64)
        if has_theta_bounds:
            theta_j = jnp.clip(theta_raw, theta_lower_j, theta_upper_j)
        else:
            theta_j = theta_raw

        _k_hat_fn, _s_hat_fn = make_neural_rate_fns(
            neural_model,
            t_max_j=t_max_j,
            k_act_init_fn=k_act_init_fn,
            s_prod_init_fn=s_prod_init_fn,
        )

        rhs_fn = make_rhs(
            K,
            M,
            N,
            mechanism,
            k_act_fn=_k_hat_fn,
            s_prod_fn=_s_hat_fn,
            rna_relax=rna_relax,
            abundance_max=abundance_max,
        )

        ode_args = (
            theta_j,
            Cg_j,
            Cl_j,
            spi_j,
            K_sk_j,
            R_j,
            La_j,
            k2p_j,
            rmp_j,
            rmk_j,
            prev_site_idx_j,
        )

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(rhs_fn),
            diffrax.Tsit5(),
            t0=t0_val,
            t1=t1_val,
            dt0=dt0,
            y0=y0_j,
            args=ode_args,
            saveat=saveat,
            stepsize_controller=sctrl,
            max_steps=max_steps,
            adjoint=adjoint,
            throw=False,
        )

        xs = sol.ys
        solve_ok = jnp.all(jnp.isfinite(xs)) & (
                sol.result == diffrax.RESULTS.successful
        )

        f_phospho, f_abund, f_mrna = _data_terms(
            xs,
            K=K,
            M=M,
            abundance_max=abundance_max,
            prot_idx_solver_j=prot_idx_solver_j,
            P_data_j=P_data_j,
            A_scaled_j=A_scaled_j,
            prot_idx_j=prot_idx_j,
            W_data_j=W_data_j,
            W_prot_j=W_prot_j,
            has_mrna=has_mrna,
            rna_j=rna_j,
            mrna_idx_j=mrna_idx_j,
            rna_prot_idx_j=rna_prot_idx_j,
            W_rna_j=W_rna_j,
        )

        f_k_prior, f_s_prior = _rate_prior_terms(
            neural_model,
            K=K,
            t_obs_j=t_obs_j,
            t_max_j=t_max_j,
            k_act_init_obs_j=k_act_init_obs_j,
            s_prod_init_obs_j=s_prod_init_obs_j,
        )

        diff_theta = theta_j - theta_init_j
        f_theta_prior = jnp.sum(diff_theta * diff_theta) / jnp.asarray(
            float(theta_init_j.shape[0]), dtype=jnp.float64
        )

        diff_xs = xs - xs_mech_ref_j
        f_traj_prior = jnp.sum(diff_xs * diff_xs) / jnp.asarray(
            float(xs_mech_ref_j.size), dtype=jnp.float64
        )

        total = (
                jnp.asarray(w_phospho, dtype=jnp.float64) * f_phospho
                + jnp.asarray(w_abundance, dtype=jnp.float64) * f_abund
                + jnp.asarray(w_mrna, dtype=jnp.float64) * f_mrna
                + jnp.asarray(prior_weight_k_act, dtype=jnp.float64) * f_k_prior
                + jnp.asarray(prior_weight_s_prod, dtype=jnp.float64) * f_s_prior
                + jnp.asarray(prior_weight_theta, dtype=jnp.float64) * f_theta_prior
                + jnp.asarray(prior_weight_traj, dtype=jnp.float64) * f_traj_prior
        )

        total = jnp.where(jnp.isfinite(total), total, penalty_j)
        total = jnp.where(solve_ok, total, penalty_j)

        f_phospho = jnp.where(jnp.isfinite(f_phospho), f_phospho, penalty_j)
        f_abund = jnp.where(jnp.isfinite(f_abund), f_abund, penalty_j)
        f_mrna = jnp.where(jnp.isfinite(f_mrna), f_mrna, penalty_j)
        f_k_prior = jnp.where(jnp.isfinite(f_k_prior), f_k_prior, penalty_j)
        f_s_prior = jnp.where(jnp.isfinite(f_s_prior), f_s_prior, penalty_j)
        f_theta_prior = jnp.where(jnp.isfinite(f_theta_prior), f_theta_prior, penalty_j)
        f_traj_prior = jnp.where(jnp.isfinite(f_traj_prior), f_traj_prior, penalty_j)

        return (
            total,
            (
                f_phospho,
                f_abund,
                f_mrna,
                f_k_prior,
                f_s_prior,
                f_theta_prior,
                f_traj_prior,
            ),
        )

    return joint_loss_fn
