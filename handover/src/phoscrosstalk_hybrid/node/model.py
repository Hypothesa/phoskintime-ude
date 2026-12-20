"""
Latent-rate networks and the forward simulation that uses them.

The networks return replacements for the two externally derived rate vectors of
the mechanistic model, ``k_act(t)`` and ``s_prod(t)``.  The mechanistic
equations in :mod:`phoscrosstalk_hybrid.core.mechanisms` are unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from phoscrosstalk_hybrid.core.mechanisms import make_rhs

#: A rate closure ``fn(t) -> (K,)``.
RateFn = Callable[[jax.Array], jax.Array]

# Small constant added after softplus to guarantee strictly positive neural rates.
_EPS: float = 1e-8

# ---------------------------------------------------------------------------
# Equinox module definitions
# ---------------------------------------------------------------------------

class LatentRateMLP(eqx.Module):
    """
    Small MLP that maps a biological feature vector to one K-vector rate.

    The output is strictly positive via softplus(raw * out_scale) + eps.
    """

    mlp: eqx.nn.MLP
    out_scale: jax.Array

    def __init__(
            self,
            in_size: int,
            K: int,
            width: int,
            depth: int,
            key: jax.Array,
    ) -> None:
        self.mlp = eqx.nn.MLP(
            in_size=in_size,
            out_size=K,
            width_size=width,
            depth=depth,
            activation=jax.nn.softplus,
            final_activation=lambda x: x,
            use_bias=True,
            use_final_bias=True,
            dtype=jnp.float64,
            scan=True,
            key=key,
        )
        self.out_scale = jnp.ones(K, dtype=jnp.float64)

    def __call__(self, features: jax.Array) -> jax.Array:
        raw = self.mlp(features)
        return jax.nn.softplus(raw * self.out_scale) + jnp.asarray(
            _EPS, dtype=jnp.float64
        )


class NeuralRateGenerator(eqx.Module):
    """
    Two independent MLPs for k_hat_act(t) and s_hat_prod(t).

    Input feature vector:
        [normalised_time, k_act_init(t), s_prod_init(t)]
    shape:
        (1 + K + K,)
    """

    k_act_net: LatentRateMLP
    s_prod_net: LatentRateMLP

    def __init__(self, K: int, width: int, depth: int, key: jax.Array) -> None:
        in_size = 1 + K + K
        k_key, s_key = jax.random.split(key)
        self.k_act_net = LatentRateMLP(in_size, K, width, depth, k_key)
        self.s_prod_net = LatentRateMLP(in_size, K, width, depth, s_key)

    def __call__(self, features: jax.Array):
        k_hat = self.k_act_net(features)
        s_hat = self.s_prod_net(features)
        return k_hat, s_hat

    def latent_activations(self, features: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the final hidden-layer activations of k_act_net and s_prod_net.

        Runs *features* through all hidden layers (with softplus activation applied
        between them) but stops before the final linear output projection.  The
        returned arrays have shape ``(width,)`` and can be used to visualise what
        the network has learned at each time point.

        Note: relies on ``eqx.nn.MLP.layers`` being an indexable sequence of
        ``eqx.nn.Linear`` layers (equinox >= 0.10).  If the MLP was built with
        ``scan=True`` the layers are batched but the sequence interface is still
        supported.

        Returns
        -------
        k_hidden : jax.Array, shape (width,)
            Final hidden-layer activations from the k_act MLP.
        s_hidden : jax.Array, shape (width,)
            Final hidden-layer activations from the s_prod MLP.
        """

        def _last_hidden(latent_mlp: LatentRateMLP, x: jax.Array) -> jax.Array:
            # All linear layers except the final output projection.
            for layer in latent_mlp.mlp.layers[:-1]:
                x = jax.nn.softplus(layer(x))
            return x

        k_hidden = _last_hidden(self.k_act_net, features)
        s_hidden = _last_hidden(self.s_prod_net, features)
        return k_hidden, s_hidden


class JointNeuralMechanisticModel(eqx.Module):
    """
    Joint trainable model: neural rate generator plus mechanistic theta.

    theta is kept in the existing PhosCrosstalk parameterisation.  Do not apply
    softplus to the full theta vector because the flattened theta contains both
    log-rates and raw gamma parameters.
    """

    neural: NeuralRateGenerator
    theta: jax.Array

    def __init__(
            self,
            K: int,
            width: int,
            depth: int,
            theta_best: np.ndarray,
            key: jax.Array,
    ) -> None:
        self.neural = NeuralRateGenerator(K=K, width=width, depth=depth, key=key)
        self.theta = jnp.asarray(theta_best, dtype=jnp.float64)

    def latent_activations(self, features: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Delegate to the wrapped NeuralRateGenerator.latent_activations()."""
        return self.neural.latent_activations(features)

# ---------------------------------------------------------------------------
# Rate closures
# ---------------------------------------------------------------------------

def make_neural_rate_fns(
        model: eqx.Module,
        *,
        t_max_j: jax.Array,
        k_act_init_fn: RateFn,
        s_prod_init_fn: RateFn,
) -> tuple[RateFn, RateFn]:
    """
    Wrap *model* as ``k_hat(t)`` and ``s_hat(t)`` closures for ``make_rhs``.

    Both closures evaluate the whole model on
    ``[clip(t / t_max, 0, 1), k_act_init(t), s_prod_init(t)]``.  The two priors
    are clipped to be non-negative here, inside the ODE solve.
    """

    def _k_hat_fn(t):
        t_norm = jnp.clip(t / t_max_j, 0.0, 1.0)
        k_prior = jnp.clip(k_act_init_fn(t), 0.0, None)
        s_prior = jnp.clip(s_prod_init_fn(t), 0.0, None)
        features = jnp.concatenate(
            [jnp.asarray([t_norm], dtype=jnp.float64), k_prior, s_prior]
        )
        k_hat, _ = model(features)
        return k_hat

    def _s_hat_fn(t):
        t_norm = jnp.clip(t / t_max_j, 0.0, 1.0)
        k_prior = jnp.clip(k_act_init_fn(t), 0.0, None)
        s_prior = jnp.clip(s_prod_init_fn(t), 0.0, None)
        features = jnp.concatenate(
            [jnp.asarray([t_norm], dtype=jnp.float64), k_prior, s_prior]
        )
        _, s_hat = model(features)
        return s_hat

    return _k_hat_fn, _s_hat_fn

# ---------------------------------------------------------------------------
# Dense simulation
# ---------------------------------------------------------------------------

def _neural_simulate_dense(
        *,
        model,
        K: int,
        M: int,
        N: int,
        mechanism: str,
        theta_j: jax.Array,
        y0_j: jax.Array,
        t0_val: float,
        t_dense: np.ndarray,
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
        t_max: float,
        k_act_init_fn,
        s_prod_init_fn,
        rtol: float,
        atol: float,
        dt0: float,
        max_steps: int,
        rna_relax: float,
        abundance_max: float,
) -> dict:
    """Run the neural ODE over a time grid and return solution arrays."""
    t_max_j = jnp.asarray(t_max, dtype=jnp.float64)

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

    t_dense_j = jnp.asarray(t_dense, dtype=jnp.float64)
    t1_val = float(t_dense[-1])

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

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs_fn),
        diffrax.Tsit5(),
        t0=t0_val,
        t1=t1_val,
        dt0=dt0,
        y0=y0_j,
        args=ode_static_args,
        saveat=diffrax.SaveAt(ts=t_dense_j),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps,
        throw=False,
    )

    xs = np.asarray(sol.ys)
    R_sim = np.clip(xs[:, :K].T, 0.0, None)
    P_sim = np.clip(xs[:, 3 * K + M:].T, 0.0, None)
    A_sim = np.clip(xs[:, 2 * K: 3 * K].T, 0.0, abundance_max)
    return {"P_sim": P_sim, "A_sim": A_sim, "R_sim": R_sim, "xs": xs}
