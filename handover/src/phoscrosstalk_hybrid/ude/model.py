# SPDX-License-Identifier: MIT
"""
Neural correction term g_phi of the universal differential equation.

Maps ``(x, t)`` to a vector of shape ``(state_dim,)``. The state layout is
``x = [R_rna (K), S (K), A (K), Kdyn (M), p (N)]``, ``state_dim = 3K + M + N``.

    g_phi(x, t) = clip(MLP([x, t]) * tanh(s), -10, 10)

``s`` is a learned vector of per-state gates. ``t`` is the raw solver time; it
is not normalised.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

# Activation map — all supported string keys.
_ACTIVATIONS = {
    "tanh": jax.nn.tanh,
    "relu": jax.nn.relu,
    "gelu": jax.nn.gelu,
    "silu": jax.nn.silu,
    "softplus": jax.nn.softplus,
    "elu": jax.nn.elu,
}

# Hard cap for the PINN output magnitude.  Residual terms larger than this
# are treated as implausible.
_UDE_OUTPUT_CLAMP: float = 10.0


class UDEAugmentation(eqx.Module):
    """
    Gated, clamped MLP correction added to the mechanistic right-hand side.

    Parameters
    ----------
    state_dim : int
        ODE state dimension ``3*K + M + N``.
    width_size : int
        Hidden layer width.
    depth : int
        Number of hidden layers.
    activation : str
        Activation name; see ``_ACTIVATIONS``.
    key : jax.Array
        PRNG key for initialisation.
    output_clamp : float
        Accepted but not used: the clamp is always ``_UDE_OUTPUT_CLAMP``.
    """

    mlp: eqx.nn.MLP
    output_scale: jax.Array  # (state_dim,) learnable per-dimension scale

    def __init__(
            self,
            state_dim: int,
            width_size: int,
            depth: int,
            activation: str,
            key: jax.Array,
            output_clamp: float = _UDE_OUTPUT_CLAMP,
    ) -> None:
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"UDEAugmentation: unknown activation {activation!r}. "
                f"Supported: {sorted(_ACTIVATIONS)}"
            )
        act_fn = _ACTIVATIONS[activation]
        mlp_key, scale_key = jax.random.split(key)
        # Input: ODE state plus time.
        self.mlp = eqx.nn.MLP(
            in_size=state_dim + 1,
            out_size=state_dim,
            width_size=width_size,
            depth=depth,
            activation=act_fn,
            final_activation=lambda x: x,
            use_bias=True,
            use_final_bias=True,
            dtype=jnp.float64,
            key=mlp_key,
        )
        # Gates start near zero, so the correction starts near zero.
        # Small Gaussian noise breaks symmetry while keeping initialisation small.
        self.output_scale = (
                jax.random.normal(scale_key, (state_dim,), dtype=jnp.float64) * 0.01
        )

    def __call__(self, x: jax.Array, t: jax.Array) -> jax.Array:
        """
        Return the correction at state ``x`` (shape ``(state_dim,)``) and time ``t``.
        """
        t_scalar = jnp.asarray(t, dtype=jnp.float64).reshape(())
        x_f64 = jnp.asarray(x, dtype=jnp.float64)
        features = jnp.concatenate([x_f64, t_scalar[None]])  # (state_dim + 1,)
        raw = self.mlp(features)  # (state_dim,)
        # Gate by a learned scale and clamp to prevent dominance
        scaled = raw * jnp.tanh(self.output_scale)
        return jnp.clip(scaled, -_UDE_OUTPUT_CLAMP, _UDE_OUTPUT_CLAMP)
