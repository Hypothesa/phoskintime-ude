"""The neural correction: one log-multiplier per selected reaction."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class Correction(eqx.Module):
    """``g(x, t) = bound * tanh(MLP([x / x_scale, t / t_scale]))``.

    A selected reaction's rate is multiplied by ``exp(g)``, so it stays positive and
    changes by at most ``exp(bound)``. The last layer starts at zero: before training
    the corrected model *is* the fitted model.
    """

    mlp: eqx.nn.MLP
    x_scale: tuple[float, ...] = eqx.field(static=True)
    t_scale: float = eqx.field(static=True)
    bound: float = eqx.field(static=True)

    def __init__(
        self,
        x_scale: tuple[float, ...],
        t_scale: float,
        n_reactions: int,
        *,
        width: int = 32,
        depth: int = 2,
        bound: float = 3.0,
        key: jax.Array,
    ):
        mlp = eqx.nn.MLP(len(x_scale) + 1, n_reactions, width, depth, activation=jnp.tanh, key=key)
        last = mlp.layers[-1]
        self.mlp = eqx.tree_at(
            lambda m: (m.layers[-1].weight, m.layers[-1].bias),
            mlp,
            (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)),
        )
        self.x_scale = tuple(float(v) for v in x_scale)
        self.t_scale = float(t_scale)
        self.bound = float(bound)

    @classmethod
    def from_settings(
        cls, settings: dict, x_scale: tuple[float, ...], t_scale: float, n_reactions: int
    ) -> Correction:
        """The untrained network a fit with these settings starts from."""
        return cls(
            x_scale,
            t_scale,
            n_reactions,
            width=settings["width"],
            depth=settings["depth"],
            bound=settings["bound"],
            key=jax.random.PRNGKey(settings["seed"]),
        )

    def __call__(self, t: jax.Array, x: jax.Array) -> jax.Array:
        features = jnp.concatenate(
            [x / jnp.asarray(self.x_scale), jnp.atleast_1d(t / self.t_scale)]
        )
        return self.bound * jnp.tanh(self.mlp(features))
