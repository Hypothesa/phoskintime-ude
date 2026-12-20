# Inputs

The entry points take prepared arrays. Proteins, kinases and sites must keep one
order across all of them.

| Argument | Shape | Content |
|---|---|---|
| `t`, `t_rna` | \((T,)\), \((T_r,)\) | observation times |
| `P_scaled` | \((N,T)\) | phosphosite series |
| `A_scaled`, `prot_idx_for_A` | \((K_a,T)\), \((K_a,)\) | abundance series and their protein indices |
| `rna_obs_matched`, `rna_model_prot_idx` | \((K_r,T_r)\), \((K_r,)\) | mRNA series and their protein indices |
| `W_data`, `W_data_prot`, `W_data_mrna` | as the data | observation weights |
| `Cg`, `Cl` | \((N,N)\) | site coupling matrices |
| `K_site_kin`, `R` | \((N,M)\), \((M,N)\) | kinase–site and feedback matrices |
| `L_alpha` | \((M,M)\) | kinase-graph Laplacian |
| `site_prot_idx`, `kin_to_prot_idx` | \((N,)\), \((M,)\) | index maps; \(-1\) for a kinase that is not a protein |
| `receptor_mask_prot`, `receptor_mask_kin` | \((K,)\), \((M,)\) | 0/1 masks |
| `k_act_fn`, `s_prod_fn` | \(t\mapsto\mathbb{R}^K\) | forcing functions |

Readers for common file layouts are in [`core.data_io`](../api/core.md); the rate
closures are in `core.derived_rates`. No network data ships with this repository.
The only sample data are the synthetic files in `notebooks/sample_data/`.

## Matrix conventions

- \(C_l\): for two sites of one protein, \((C_l)_{ij}=e^{-|pos_i-pos_j|/\ell}\) with
  length scale \(\ell\); rows are then normalised.
- \(R\): the transpose of `K_site_kin`, rows normalised to sum to one.
- \(L_\alpha = D - A\) of the kinase graph, or zeros.

## Mechanistic starting point

The neural ODE needs \(\theta^\star\), a fitted mechanistic parameter vector. No
mechanistic fitter is included; only the bounds (`core.bounds.create_bounds`).
