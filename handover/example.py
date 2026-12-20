"""
Run both hybrid models on the synthetic sample data, with tiny settings.

    PYTHONPATH=handover/src python handover/example.py [outdir]

This shows how the entry points are called. A few training steps on three
synthetic proteins say nothing about model quality.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phoscrosstalk_hybrid.core.bounds import create_bounds
from phoscrosstalk_hybrid.core.config import ModelDims, load_config
from phoscrosstalk_hybrid.core.data_io import (
    apply_scaling,
    build_tf_prot_weights,
    load_kinase_site_matrix,
    load_rna_data,
    load_site_data,
    load_tf_network,
    match_rna_to_model_proteins,
    row_normalize,
)
from phoscrosstalk_hybrid.core.derived_rates import make_k_act_fn, make_s_prod_fn
from phoscrosstalk_hybrid.node import run_neural_latent_rate_refinement
from phoscrosstalk_hybrid.ude import run_ude_pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "notebooks" / "sample_data"
MECHANISM = "dist"


def build_inputs() -> dict:
    """Assemble model inputs from ``notebooks/sample_data``."""
    times = [float(i) for i in range(1, 15)]  # column index, not physical time
    sites, proteins, site_prot_idx, positions, t, Y, A, A_names = load_site_data(
        str(SAMPLE / "protephospho.csv"), times
    )
    P_scaled = apply_scaling(Y, mode="none")[0]
    K, N = len(proteins), len(sites)

    A_scaled = np.zeros((0, len(t)))
    prot_idx_for_A = np.zeros(0, dtype=int)
    if A is not None and np.asarray(A).size:
        A_scaled = apply_scaling(A, mode="none")[0]
        prot_idx_for_A = np.array([proteins.index(p) for p in A_names], dtype=int)

    K_site_kin, kinases = load_kinase_site_matrix(str(SAMPLE / "kinase_sites.tsv"), sites)
    M = len(kinases)
    R = row_normalize(K_site_kin.T)
    kin_to_prot_idx = np.array(
        [proteins.index(k) if k in proteins else -1 for k in kinases], dtype=int
    )

    gene_ids, t_rna, rna = load_rna_data(str(SAMPLE / "mrna.csv"), times)
    tf_net = load_tf_network(str(SAMPLE / "tf_mrna.csv"), gene_ids=gene_ids)
    tf_weights = build_tf_prot_weights(tf_net, gene_ids, proteins)
    _, rna_obs, rna_prot_idx, _ = match_rna_to_model_proteins(gene_ids, rna, proteins)

    # The sample data has no PTM databases or kinase graph: no crosstalk between
    # proteins, a simple distance kernel within a protein, no kinase Laplacian.
    same_protein = site_prot_idx[:, None] == site_prot_idx[None, :]
    pos = np.nan_to_num(np.asarray(positions, dtype=float))
    Cl = np.where(same_protein, np.exp(-np.abs(pos[:, None] - pos[None, :]) / 50.0), 0.0)
    np.fill_diagonal(Cl, 0.0)

    network = dict(
        Cg=np.zeros((N, N)),
        Cl=row_normalize(Cl),
        K_site_kin=K_site_kin,
        R=R,
        L_alpha=np.zeros((M, M)),
        site_prot_idx=site_prot_idx,
        kin_to_prot_idx=kin_to_prot_idx,
        receptor_mask_prot=np.zeros(K, dtype=int),
        receptor_mask_kin=np.zeros(M, dtype=int),
    )
    return dict(
        dims=ModelDims(K=K, M=M, N=N),
        network=network,
        proteins=proteins,
        kinases=kinases,
        sites=sites,
        t=t,
        t_rna=t_rna,
        P_scaled=P_scaled,
        A_scaled=A_scaled,
        prot_idx_for_A=prot_idx_for_A,
        rna_obs=rna_obs,
        rna_prot_idx=rna_prot_idx,
        k_act_fn=make_k_act_fn(t_rna, rna, tf_weights, K),
        s_prod_fn=make_s_prod_fn(t, P_scaled, R, kin_to_prot_idx, K, M),
    )


def main(outdir: str = "example_out") -> None:
    d = build_inputs()
    dims = d["dims"]
    cfg = load_config(None)
    xl, xu, _ = create_bounds(dims.K, dims.M, dims.N, bounds=cfg.bounds)
    common = dict(
        dims=dims,
        t=d["t"],
        P_scaled=d["P_scaled"],
        A_scaled=d["A_scaled"],
        prot_idx_for_A=d["prot_idx_for_A"],
        W_data=np.ones_like(d["P_scaled"]),
        W_data_prot=np.ones_like(d["A_scaled"]),
        proteins=d["proteins"],
        kinases=d["kinases"],
        sites=d["sites"],
        t_rna=d["t_rna"],
        rna_obs_matched=d["rna_obs"],
        rna_model_prot_idx=d["rna_prot_idx"],
        k_act_fn=d["k_act_fn"],
        s_prod_fn=d["s_prod_fn"],
        mechanism=MECHANISM,
    )

    neural = cfg.neural_ode
    neural.width, neural.depth, neural.steps = 8, 1, 3
    # No mechanistic fitter is part of this hand-over: theta_best is a placeholder.
    run_neural_latent_rate_refinement(
        problem=SimpleNamespace(**d["network"], xl=xl, xu=xu),
        theta_best=(xl + xu) / 2.0,
        neural_cfg=neural,
        W_data_mrna_matched=np.ones_like(d["rna_obs"]),
        outdir=f"{outdir}/node",
        **common,
    )

    cfg.solver.ode_adjoint = "recursive"  # the default "forward" cannot train
    cfg.pinn.width_size, cfg.pinn.depth = 8, 1
    cfg.pinn.max_steps, cfg.pinn.lbfgs_polish_steps = 3, 0
    result = run_ude_pipeline(
        cfg,
        **common,
        **d["network"],
        rna_fit_genes=[d["proteins"][i] for i in d["rna_prot_idx"]],
        W_data_mrna=np.ones_like(d["rna_obs"]),
        outdir=f"{outdir}/ude",
    )
    print("UDE loss after 3 steps:", result["loss_components"]["total_loss"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
