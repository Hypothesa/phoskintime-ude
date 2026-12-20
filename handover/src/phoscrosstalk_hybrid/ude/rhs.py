# SPDX-License-Identifier: MIT
"""
Right-hand side of the universal differential equation::

    dx/dt = f_mech(x, theta, t) + g_phi(x, t)

``f_mech`` is ``core.mechanisms.make_rhs``. The network is passed as the last
element of the ODE ``args`` so that gradients reach it through the solve.
"""

from __future__ import annotations

import jax.numpy as jnp

from phoscrosstalk_hybrid.core.mechanisms import make_rhs


def make_ude_rhs(
        K: int,
        M: int,
        N: int,
        mechanism: str,
        *,
        k_act_fn=None,
        s_prod_fn=None,
        rna_relax: float = 0.1,
        abundance_max: float = 5.0,
):
    """
    Build the UDE right-hand side compatible with diffrax.ODETerm.

    The returned function has signature::

        combined_rhs(t, y, args) -> dy/dt

    where ``args`` is a tuple whose **last element** must be the
    :class:`~phoscrosstalk_hybrid.ude.model.UDEAugmentation` model instance.
    All preceding elements of ``args`` are forwarded unchanged to the
    mechanistic RHS.

    When ``ude_model`` is ``None`` the combined RHS reduces exactly to the
    mechanistic RHS.

    Parameters
    ----------
    K, M, N : int
        Model dimensions (proteins, kinases, phosphosites).
    mechanism : str
        Phosphorylation mechanism key: ``"dist"``, ``"seq"``, or ``"rand"``.
    k_act_fn, s_prod_fn : callable | None
        Derived-rate closures forwarded to the mechanistic RHS factory.
    rna_relax : float
        Forwarded to the mechanistic RHS factory, which does not use it.
    abundance_max : float
        Forwarded to the mechanistic RHS factory, where it scales abundance in
        the phosphorylation flux.

    Returns
    -------
    combined_rhs : callable
        ``(t, y, args) -> dy/dt`` where the LAST element of args is the
        UDEAugmentation model (or None for no-op).
    """
    # Build the mechanistic RHS once at factory time.
    mech_rhs = make_rhs(
        K, M, N, mechanism,
        k_act_fn=k_act_fn,
        s_prod_fn=s_prod_fn,
        rna_relax=rna_relax,
        abundance_max=abundance_max,
    )

    def combined_rhs(t, y, args):
        # args = (*mechanistic_args, ude_model)
        mech_args = args[:-1]
        ude_model = args[-1]

        dy_mech = mech_rhs(t, y, mech_args)

        if ude_model is None:
            return dy_mech

        dy_neural = ude_model(y, t)
        return dy_mech + jnp.asarray(dy_neural, dtype=jnp.float64)

    return combined_rhs
