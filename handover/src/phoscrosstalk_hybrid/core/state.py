"""
Diffrax-based ODE solver wrapper for the phospho-network model.

Public interface:
    simulate(...)        – primary function
    build_full_A0(...)       – helper to build the full protein abundance matrix

State layout:
    y = [R_rna, S, A, Kdyn, p]    (dim = 3*K + M + N)

    R_rna : mRNA levels for model proteins        shape (K,)
    S     : protein signalling/activation state   shape (K,)
    A     : protein abundance state               shape (K,)
    Kdyn  : kinase activity state                 shape (M,)
    p     : relative phosphosite signal            shape (N,)
"""






import numpy as np


def build_full_A0(K, T, A_scaled, prot_idx_for_A):
    """
    Constructs the full-dimension protein abundance matrix from partial observations.

    Maps the observed protein data (which may only cover a subset of proteins) into the
    full model state space K x T. Unobserved proteins are initialized to zero.

    Args:
        K (int): Total number of proteins in the model.
        T (int): Number of time points.
        A_scaled (np.ndarray): Observed protein data (K_obs x T).
        prot_idx_for_A (np.ndarray): Indices mapping observations to the full protein list.

    Returns:
        (np.ndarray): Full abundance matrix (K x T).
    """  # noqa: E501
    A0_full = np.zeros((K, T), dtype=float)
    if A_scaled.size > 0:
        for k, p_idx in enumerate(prot_idx_for_A):
            A0_full[p_idx, :] = A_scaled[k, :]
    return A0_full
