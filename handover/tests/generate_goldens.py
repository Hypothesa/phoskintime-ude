"""Build the frozen inputs and reference outputs for the golden tests.

The goldens were generated from the pre-refactor code (commit 5baae9b).
Regenerating them from refactored code defeats their purpose::

    PYTHONPATH=<clone of 5baae9b> python generate_goldens.py --sample-data <dir>

``--sample-data`` is ``notebooks/sample_data`` (synthetic, 3 proteins). Without
it the existing ``goldens/inputs.npz`` is reused.

SYNTHETIC inputs, not present in sample_data and constructed here with a fixed
NumPy seed: Cg, Cl, L_alpha, the receptor masks, the loss weight matrices and
the fixed theta vector. The time grids are those of ``config.toml`` [time];
the first 9 of the 14 columns of mrna.csv are used for the 9 mRNA times.

The ``compute_*`` functions below are shared with ``test_goldens.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

from _imports import (  # isort: skip  (sets the JAX environment first)
    PACKAGE,
    ModelDims,
    NeuralRateGenerator,
    PINNAugmentation,
    build_full_A0,
    compute_prev_site_idx,
    create_bounds,
    load_neural_ode_bundle,
    load_pinn_model_bundle,
    make_combined_rhs,
    make_k_act_fn,
    make_pinn_loss_fn,
    make_rhs,
    make_s_prod_fn,
    run_neural_latent_rate_refinement,
    run_pinn_pipeline,
    save_neural_ode_bundle,
    save_pinn_model_bundle,
)

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

GOLDEN_DIR = Path(__file__).resolve().parent / "goldens"
MECHANISMS = ("dist", "seq", "rand")

# ---------------------------------------------------------------------------
# Run settings (small widths, few steps)
# ---------------------------------------------------------------------------

NEURAL_CFG = dict(
    width=6, depth=2, steps=1, learning_rate=1e-2, seed=3, print_every=1,
    optimizer="adam", grad_clip=1.0, use_optax=True, optax_loop="python",
    rtol=1e-5, atol=1e-7, dt0=0.01, max_steps=65536,
    data_weight_phospho=1.0, data_weight_abundance=0.7, data_weight_mrna=0.5,
    prior_weight_k_act=0.2, prior_weight_s_prod=0.3,
    prior_weight_theta=10.0, prior_weight_traj=0.1,
    save_dense=False, lbfgs_polish=False,
)

UDE_PINN = dict(
    enabled=True, width_size=6, depth=2, activation="tanh", seed=5,
    lambda_pinn=0.1, regularize="residual_l2", max_steps=1,
    learning_rate=1e-3, grad_clip=1.0, print_every=1, rtol=1e-6, atol=1e-9,
    lbfgs_polish_steps=0,
)
UDE_LOSS_WEIGHTS = dict(phospho=1.0, abundance=0.7, reg=1.3, mrna=0.5)
UDE_OPT = dict(lambda_net=1e-2, reg_lambda=1e-3)
UDE_SOLVER = dict(ode_solver="tsit5", ode_adjoint="recursive", max_steps=65536, dt0=0.01)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _read(path, delimiter=","):
    with open(path, newline="") as fh:
        return list(csv.reader(fh, delimiter=delimiter))


def build_inputs(sample_dir: Path) -> dict:
    rng = np.random.default_rng(20240101)

    proteins, sites, site_prot, P, A, prot_idx_A = [], [], [], [], [], []
    for row in _read(sample_dir / "protephospho.csv")[1:]:
        gene, psite, values = row[0], row[1], [float(v) for v in row[2:]]
        if gene not in proteins:
            proteins.append(gene)
        if psite:
            sites.append(f"{gene}_{psite}")
            site_prot.append(proteins.index(gene))
            P.append(values)
        else:
            prot_idx_A.append(proteins.index(gene))
            A.append(values)

    ks_rows = _read(sample_dir / "kinase_sites.tsv", "\t")[1:]
    kinases = list(dict.fromkeys(r[1] for r in ks_rows))
    K, M, N = len(proteins), len(kinases), len(sites)
    K_site_kin = np.zeros((N, M))
    for site, kin, w in ks_rows:
        K_site_kin[sites.index(site), kinases.index(kin)] = float(w)
    R = K_site_kin.T.copy()
    R /= R.sum(axis=1, keepdims=True)

    rna_rows = {r[0]: [float(v) for v in r[1:10]] for r in _read(sample_dir / "mrna.csv")[1:]}
    rna = np.array([rna_rows[p] for p in proteins])
    tf_w = np.zeros((K, K))
    for src, tgt, w in _read(sample_dir / "tf_mrna.csv")[1:]:
        tf_w[proteins.index(tgt), proteins.index(src)] = float(w)
    rs = tf_w.sum(axis=1, keepdims=True)
    tf_w = np.divide(tf_w, rs, out=np.zeros_like(tf_w), where=rs > 0)

    t = np.array([0, 0.5, 0.75, 1, 2, 4, 8, 16, 30, 60, 120, 240, 480, 960], float)
    t_rna = np.array([4, 8, 15, 30, 60, 120, 240, 480, 960], float)

    def _row_norm(mat):
        return mat / mat.sum(axis=1, keepdims=True)

    same = np.equal.outer(site_prot, site_prot)
    off = 1.0 - np.eye(N)
    Cg = _row_norm(rng.uniform(0.0, 1.0, (N, N)) * off * ~same)
    Cl = _row_norm(rng.uniform(0.0, 1.0, (N, N)) * off * same)
    L_alpha = np.array([[0.5, -0.5], [-0.5, 0.5]])
    assert M == 2

    # Fixed theta: k_deact, d_deg, beta_g, beta_l, alpha, kK_act, kK_deact, k_off, gamma
    theta = np.concatenate([
        np.log(rng.uniform(0.05, 0.4, K)),
        np.log(rng.uniform(0.01, 0.1, K)),
        np.log(rng.uniform(0.3, 1.0, 2)),
        np.log(rng.uniform(0.3, 1.5, M)),
        np.log(rng.uniform(0.05, 0.6, M)),
        np.log(rng.uniform(0.05, 0.6, M)),
        np.log(rng.uniform(0.05, 0.8, N)),
        rng.uniform(-0.8, 0.8, 4),
    ])

    return dict(
        proteins=np.array(proteins), kinases=np.array(kinases), sites=np.array(sites),
        t=t, t_rna=t_rna,
        P=np.array(P), A=np.array(A), prot_idx_A=np.array(prot_idx_A),
        rna=rna, rna_model_prot_idx=np.arange(K), tf_prot_weights=tf_w,
        site_prot_idx=np.array(site_prot), K_site_kin=K_site_kin, R=R,
        Cg=Cg, Cl=Cl, L_alpha=L_alpha,
        kin_to_prot_idx=np.array([proteins.index(k) for k in kinases]),
        receptor_mask_prot=np.array([int(p == "EGFR") for p in proteins]),
        receptor_mask_kin=np.array([int(k == "EGFR") for k in kinases]),
        W_data=rng.uniform(0.5, 1.5, (N, len(t))),
        W_data_prot=rng.uniform(0.5, 1.5, (len(prot_idx_A), len(t))),
        W_data_mrna=rng.uniform(0.5, 1.5, (K, len(t_rna))),
        theta=theta,
    )


def load_inputs() -> SimpleNamespace:
    with np.load(GOLDEN_DIR / "inputs.npz") as z:
        return SimpleNamespace(**{k: z[k] for k in z.files})


def _dims(d):
    return ModelDims.set_dims(len(d.proteins), len(d.kinases), len(d.sites))


def _rate_fns(d):
    K, M = len(d.proteins), len(d.kinases)
    k_act_fn = make_k_act_fn(
        t_rna=d.t_rna, rna_data=d.rna, tf_prot_weights=d.tf_prot_weights, K=K,
        interp_mode="piecewise_constant", protein_self_rna_idx=np.arange(K),
    )
    s_prod_fn = make_s_prod_fn(
        t_protein=d.t, Y_data=d.P, R_kin_site=d.R,
        kin_to_prot_idx=d.kin_to_prot_idx, K=K, M=M,
        s_prod_fn_type="bounded", interp_mode="piecewise_constant",
    )
    return k_act_fn, s_prod_fn


def _mech_args(d, theta, kin_to_prot_idx=None):
    f = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
    i = lambda x: jnp.asarray(x, dtype=jnp.int32)  # noqa: E731
    k2p = d.kin_to_prot_idx if kin_to_prot_idx is None else kin_to_prot_idx
    return (
        f(theta), f(d.Cg), f(d.Cl), i(d.site_prot_idx), f(d.K_site_kin), f(d.R),
        f(d.L_alpha), i(k2p), f(d.receptor_mask_prot), f(d.receptor_mask_kin),
        i(compute_prev_site_idx(d.site_prot_idx.astype(np.int32), len(d.sites))),
    )


def _fixed_state(d):
    dim = 3 * len(d.proteins) + len(d.kinases) + len(d.sites)
    return jnp.asarray(0.15 + 0.7 * np.abs(np.sin(np.arange(dim) + 1.0)))


def _leaves(prefix, model):
    leaves = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    return {f"{prefix}_{i:02d}": np.asarray(x) for i, x in enumerate(leaves)}


def _assert_same_leaves(a, b):
    la, lb = _leaves("p", a), _leaves("p", b)
    assert la.keys() == lb.keys()
    for key in la:
        np.testing.assert_array_equal(la[key], lb[key])


# ---------------------------------------------------------------------------
# Mechanistic pieces: bounds, derived rates, RHS
# ---------------------------------------------------------------------------

def compute_mechanistic(d, workdir=None) -> dict:
    K, M, N = len(d.proteins), len(d.kinases), len(d.sites)
    out = {}
    out["xl"], out["xu"], _ = create_bounds(K, M, N)
    k_act_fn, s_prod_fn = _rate_fns(d)
    times = [0.0, 0.6, 5.0, 45.0, 960.0]
    out["k_act"] = np.stack([np.asarray(k_act_fn(x)) for x in times])
    out["s_prod"] = np.stack([np.asarray(s_prod_fn(x)) for x in times])

    y = _fixed_state(d)
    pinn = PINNAugmentation(
        state_dim=y.shape[0], width_size=6, depth=2, activation="tanh",
        key=jax.random.PRNGKey(5),
    )
    out["pinn_correction"] = np.asarray(pinn(y, jnp.float64(5.0)))
    for mech in MECHANISMS:
        rhs = make_rhs(K, M, N, mech, k_act_fn=k_act_fn, s_prod_fn=s_prod_fn)
        out[f"rhs_{mech}"] = np.stack(
            [np.asarray(rhs(x, y, _mech_args(d, d.theta))) for x in (0.05, 5.0)]
        )
        combined = make_combined_rhs(K, M, N, mech, k_act_fn=k_act_fn, s_prod_fn=s_prod_fn)
        args = _mech_args(d, d.theta)
        np.testing.assert_array_equal(
            np.asarray(combined(5.0, y, (*args, None))), out[f"rhs_{mech}"][1]
        )
        out[f"combined_rhs_{mech}"] = np.asarray(combined(5.0, y, (*args, pinn)))
    # Kinase without a model protein (index -1) takes a separate branch.
    rhs = make_rhs(K, M, N, "dist", k_act_fn=k_act_fn, s_prod_fn=s_prod_fn)
    out["rhs_unmapped_kinase"] = np.asarray(
        rhs(5.0, y, _mech_args(d, d.theta, kin_to_prot_idx=np.array([0, -1])))
    )
    # No derived rates: constant fallbacks.
    out["rhs_no_rates"] = np.asarray(make_rhs(K, M, N, "dist")(5.0, y, _mech_args(d, d.theta)))
    return out


# ---------------------------------------------------------------------------
# Neural ODE (public entry point)
# ---------------------------------------------------------------------------

def compute_neural(d, workdir, *, learn_theta, mechanism="dist", **overrides) -> dict:
    dims = _dims(d)
    xl, xu, _ = create_bounds(dims.K, dims.M, dims.N)
    problem = SimpleNamespace(
        Cg=d.Cg, Cl=d.Cl, K_site_kin=d.K_site_kin, R=d.R, L_alpha=d.L_alpha,
        site_prot_idx=d.site_prot_idx, kin_to_prot_idx=d.kin_to_prot_idx,
        receptor_mask_prot=d.receptor_mask_prot, receptor_mask_kin=d.receptor_mask_kin,
        xl=xl, xu=xu,
    )
    k_act_fn, s_prod_fn = _rate_fns(d)
    cfg = SimpleNamespace(**{**NEURAL_CFG, "learn_theta": learn_theta, **overrides})
    ts, ys, model, loss_history, _ = run_neural_latent_rate_refinement(
        dims=dims, problem=problem, theta_best=d.theta, k_act_fn=k_act_fn,
        s_prod_fn=s_prod_fn, t=d.t, P_scaled=d.P, A_scaled=d.A,
        prot_idx_for_A=d.prot_idx_A, W_data=d.W_data, W_data_prot=d.W_data_prot,
        proteins=d.proteins.tolist(), sites=d.sites.tolist(), kinases=d.kinases.tolist(),
        t_rna=d.t_rna, rna_obs_matched=d.rna, rna_model_prot_idx=d.rna_model_prot_idx,
        W_data_mrna_matched=d.W_data_mrna, outdir=str(workdir), neural_cfg=cfg,
        mechanism=mechanism, R_data0=d.rna,
    )
    outdir = Path(workdir) / "neural_ode"
    meta = json.loads((outdir / "neural_metadata.json").read_text())

    out = {
        "loss_initial": np.float64(meta["initial_loss"]),
        "loss_final": np.float64(meta["final_loss"]),
        "loss_history": np.asarray(loss_history),
        "ts": np.asarray(ts),
    }
    for stage in ("initial", "final"):
        for name, value in meta[f"{stage}_loss_terms"].items():
            out[f"{stage}_{name}"] = np.float64(value)
    for name in ("P_sim", "A_sim", "R_sim", "xs"):
        out[name] = np.asarray(ys[name])

    neural = model.neural if learn_theta else model
    out.update(_leaves("param", neural))
    if learn_theta:
        out["theta"] = np.asarray(model.theta)

    # Latent rates of the trained network at fixed features.
    K = dims.K
    features = jnp.asarray(0.1 + 0.8 * np.abs(np.cos(np.arange(1 + 2 * K))))
    out["rate_k"], out["rate_s"] = (np.asarray(v) for v in neural(features))

    # Bundle written by the entry point, then an explicit save/load round trip.
    theta_used = out["theta"] if learn_theta else d.theta
    loaded, theta_loaded, bundle_meta = load_neural_ode_bundle(str(outdir / "neural_ode_bundle"))
    assert isinstance(loaded, NeuralRateGenerator)
    assert bundle_meta["learn_theta"] is learn_theta
    _assert_same_leaves(loaded, neural)
    np.testing.assert_allclose(theta_loaded, np.clip(theta_used, xl, xu), rtol=0, atol=0)
    path = save_neural_ode_bundle(
        str(Path(workdir) / "resave"), neural_model=loaded, theta_refined=theta_loaded,
        neural_cfg=cfg, K=K, learn_theta=learn_theta,
    )
    again, theta_again, _ = load_neural_ode_bundle(path)
    _assert_same_leaves(again, neural)
    np.testing.assert_array_equal(theta_again, theta_loaded)
    return out


# ---------------------------------------------------------------------------
# UDE ("PINN")
# ---------------------------------------------------------------------------

def compute_ude_loss(d, workdir=None, *, mechanism="dist", regularize="residual_l2",
                     lambda_pinn=0.1) -> dict:
    """Loss, components, gradient and trajectory at fixed (theta, network)."""
    dims = _dims(d)
    K, M, N = dims.K, dims.M, dims.N
    xl, xu, _ = create_bounds(K, M, N)
    k_act_fn, s_prod_fn = _rate_fns(d)
    pinn = PINNAugmentation(
        state_dim=3 * K + M + N, width_size=6, depth=2, activation="tanh",
        key=jax.random.PRNGKey(5),
    )
    loss_fn = make_pinn_loss_fn(
        dims, d.t, d.P, d.A, d.prot_idx_A, d.W_data, d.W_data_prot, d.Cg, d.Cl,
        d.site_prot_idx, d.K_site_kin, d.R, d.L_alpha, d.kin_to_prot_idx,
        d.receptor_mask_prot, d.receptor_mask_kin, mechanism,
        lambda_net=UDE_OPT["lambda_net"], reg_lambda=UDE_OPT["reg_lambda"],
        lambda_pinn=lambda_pinn, regularize=regularize,
        w_phospho=UDE_LOSS_WEIGHTS["phospho"], w_abundance=UDE_LOSS_WEIGHTS["abundance"],
        w_reg=UDE_LOSS_WEIGHTS["reg"], w_mrna=UDE_LOSS_WEIGHTS["mrna"],
        rtol=1e-6, atol=1e-9, max_steps=65536, k_act_fn=k_act_fn, s_prod_fn=s_prod_fn,
        t_mrna=d.t_rna, rna_data_scaled=d.rna, rna_model_prot_idx=d.rna_model_prot_idx,
        R_data0=d.rna, W_data_mrna=d.W_data_mrna, xl=xl, xu=xu,
    )
    theta = jnp.asarray(d.theta)
    (total, aux), grads = eqx.filter_jit(
        eqx.filter_value_and_grad(lambda p: loss_fn(p, None), has_aux=True)
    )((theta, pinn))
    out = {"total": np.asarray(total), "components": np.asarray([float(a) for a in aux])}
    out["grad_theta"] = np.asarray(grads[0])
    out.update(_leaves("grad_net", grads[1]))
    return out


def compute_ude_trajectory(d, workdir=None, *, mechanism="dist") -> dict:
    """Augmented trajectory at fixed (theta, network), via make_combined_rhs."""
    dims = _dims(d)
    K, M, N = dims.K, dims.M, dims.N
    k_act_fn, s_prod_fn = _rate_fns(d)
    pinn = PINNAugmentation(
        state_dim=3 * K + M + N, width_size=6, depth=2, activation="tanh",
        key=jax.random.PRNGKey(5),
    )
    rhs = make_combined_rhs(K, M, N, mechanism, k_act_fn=k_act_fn, s_prod_fn=s_prod_fn)
    y0 = np.zeros(3 * K + M + N)
    y0[:K] = d.rna[:, 0]
    y0[2 * K:3 * K] = build_full_A0(K, d.P.shape[1], d.A, d.prot_idx_A)[:, 0]
    y0[3 * K + M:] = d.P[:, 0]
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs), diffrax.Tsit5(), t0=0.0, t1=float(d.t[-1]), dt0=0.01,
        y0=jnp.asarray(y0), args=(*_mech_args(d, d.theta), pinn),
        saveat=diffrax.SaveAt(ts=jnp.asarray(d.t)),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9),
        max_steps=65536,
    )
    return {"ys": np.asarray(sol.ys)}


def compute_ude_train(d, workdir, *, lbfgs_steps=0) -> dict:
    """run_pinn_pipeline: one Adam step, optionally followed by an L-BFGS polish.

    The polish runs in chunks of ``print_every`` steps, restarting the solver
    each time. An Optimistix "step" is one line-search trial, and on these inputs
    the first 22 trials are rejected, so a short chunk returns its starting
    point. ``print_every`` is set to ``lbfgs_steps`` (one chunk), and 24 trials
    give the first accepted polish. Longer runs are too sensitive to rounding to
    serve as a golden.
    """
    dims = _dims(d)
    cfg = SimpleNamespace(
        pinn=SimpleNamespace(**{
            **UDE_PINN,
            "lbfgs_polish_steps": lbfgs_steps,
            "print_every": max(1, lbfgs_steps),
        }),
        solver=SimpleNamespace(**UDE_SOLVER),
        optimisation=SimpleNamespace(**UDE_OPT),
        loss_weights=SimpleNamespace(**UDE_LOSS_WEIGHTS),
        derived_rates=SimpleNamespace(rna_relax=0.1),
        simulation=SimpleNamespace(dense_n_points=25),
    )
    k_act_fn, s_prod_fn = _rate_fns(d)
    res = run_pinn_pipeline(
        cfg, dims=dims, t=d.t, P_scaled=d.P, A_scaled=d.A, prot_idx_for_A=d.prot_idx_A,
        W_data=d.W_data, W_data_prot=d.W_data_prot, Cg=d.Cg, Cl=d.Cl,
        site_prot_idx=d.site_prot_idx, K_site_kin=d.K_site_kin, R=d.R, L_alpha=d.L_alpha,
        kin_to_prot_idx=d.kin_to_prot_idx, receptor_mask_prot=d.receptor_mask_prot,
        receptor_mask_kin=d.receptor_mask_kin, mechanism="dist", k_act_fn=k_act_fn,
        s_prod_fn=s_prod_fn, t_rna=d.t_rna, rna_obs_matched=d.rna,
        rna_model_prot_idx=d.rna_model_prot_idx, rna_fit_genes=d.proteins.tolist(),
        R_data0=d.rna, W_data_mrna=d.W_data_mrna, outdir=str(workdir),
        proteins=d.proteins.tolist(), kinases=d.kinases.tolist(), sites=d.sites.tolist(),
    )
    assert res["ys"] is not None, "dense forward simulation failed"
    hist = res["loss_history"]
    keys = ("step", "total_loss", "f1", "f2", "f3", "f4", "f_pinn_reg")
    out = {
        "theta_opt": np.asarray(res["theta_opt"]),
        "components_final": np.asarray(
            [res["loss_components"][k] for k in (*keys[2:], "total_loss")]
        ),
        "history": np.asarray([[row[k] for k in keys] for row in hist], dtype=np.float64),
        "ts": np.asarray(res["ts"]),
        "ys": np.asarray(res["ys"]),
    }
    out.update(_leaves("param", res["pinn_model"]))

    path = save_pinn_model_bundle(
        str(workdir), pinn_model=res["pinn_model"], theta_opt=res["theta_opt"],
        pinn_cfg=cfg.pinn, dims=dims,
    )
    loaded, theta_loaded, meta = load_pinn_model_bundle(path)
    assert meta["state_dim"] == 3 * dims.K + dims.M + dims.N
    _assert_same_leaves(loaded, res["pinn_model"])
    np.testing.assert_array_equal(theta_loaded, res["theta_opt"])
    return out


# name -> (function, keyword arguments)
CASES = {
    "mechanistic": (compute_mechanistic, {}),
    "neural_frozen": (compute_neural, dict(learn_theta=False)),
    "neural_joint": (compute_neural, dict(learn_theta=True)),
    # Plain SGD without clipping: the update is -lr * gradient, so it pins the
    # gradient magnitude, which a single Adam step does not.
    "neural_frozen_sgd": (compute_neural, dict(learn_theta=False, optimizer="sgd", grad_clip=0.0)),
    "neural_joint_sgd": (compute_neural, dict(learn_theta=True, optimizer="sgd", grad_clip=0.0)),
    "ude_loss": (compute_ude_loss, {}),
    "ude_loss_param_l2_seq": (compute_ude_loss, dict(regularize="param_l2", mechanism="seq")),
    "ude_trajectory": (compute_ude_trajectory, {}),
    "ude_train_adam": (compute_ude_train, {}),
    "ude_train_lbfgs": (compute_ude_train, dict(lbfgs_steps=24)),
}


def run_case(name, d, workdir) -> dict:
    fn, kwargs = CASES[name]
    return fn(d, workdir, **kwargs)


def main() -> None:
    import tempfile
    import time


    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-data", type=Path)
    ap.add_argument("--out", type=Path, default=GOLDEN_DIR)
    args = ap.parse_args()
    print("model code from", PACKAGE.__file__)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.sample_data:
        inputs = build_inputs(args.sample_data.resolve())
        np.savez(args.out / "inputs.npz", **inputs)
        d = SimpleNamespace(**inputs)
    else:
        d = load_inputs()

    cwd = os.getcwd()
    for name in CASES:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                out = run_case(name, d, Path(tmp))
            finally:
                os.chdir(cwd)
        np.savez(args.out / f"{name}.npz", **out)
        print(f"{name}: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
