# Neural latent-rate ODE

The two forcing functions of the [mechanistic model](mechanistic.md) are replaced by
networks; every other equation is unchanged:

\[
\dot x = f_{\text{mech}}\bigl(x,\theta,t;\;\hat k_\phi(t),\,\hat s_\phi(t)\bigr).
\]

The networks do not read the state \(x\). They are learned **time-dependent
forcings**, anchored to the data-derived rates, rather than a learned vector field[^node].

## Architecture

\[
z(t)=\Bigl(\operatorname{clip}(t/t_{\max},0,1),\;[k_{\text{act}}(t)]^{\ge0},\;[s_{\text{prod}}(t)]^{\ge0}\Bigr)\in\mathbb{R}^{1+2K}
\]

\[
\hat k_\phi(t)=\operatorname{softplus}\bigl(\mathrm{MLP}_{\phi_k}(z(t))\odot\omega_k\bigr)+10^{-8},
\qquad
\hat s_\phi(t)=\operatorname{softplus}\bigl(\mathrm{MLP}_{\phi_s}(z(t))\odot\omega_s\bigr)+10^{-8}.
\]

Here \([\cdot]^{\ge0}=\max(\cdot,0)\). Each MLP has `depth` hidden layers of `width`
units with softplus activation and a linear output layer; \(\omega\in\mathbb{R}^K\)
is trainable and starts at one. The size depends on \(K\), so trained weights cannot
move to another protein set.

## Two training modes

=== "Frozen parameters"

    \[\min_{\phi}\; \mathcal{L}_{\text{data}} + \mathcal{L}_{\text{rate}}\]

    \(\theta=\theta^\star\), the result of a mechanistic fit that you supply.

=== "Joint refinement"

    \[\min_{\phi,\theta}\; \mathcal{L}_{\text{data}} + \mathcal{L}_{\text{rate}}
      + \lambda_\theta\,\mathcal{L}_\theta + \lambda_x\,\mathcal{L}_x\]

    \(\theta\) starts at \(\theta^\star\) and is clipped to its bounds inside the loss.

## Loss

Let \(P, A, R\) be the simulated states clipped to \([0,\infty)\), \([0,A_{\max}]\)
and \([0,20]\), and \(W^{(\cdot)}\) the observation weights. Then

\[
\mathcal{L}_{\text{data}} =
\frac{w_p}{NT}\sum W^{p}\odot(P-P^{\text{obs}})^2
+\frac{w_a}{|A^{\text{obs}}|}\sum W^{a}\odot(A-A^{\text{obs}})^2
+\frac{w_r}{|R^{\text{obs}}|}\sum W^{r}\odot(R-R^{\text{obs}})^2,
\]

\[
\mathcal{L}_{\text{rate}} =
\frac{\lambda_k}{KT}\bigl\lVert \hat k_\phi - k_{\text{act}}\bigr\rVert^2
+\frac{\lambda_s}{KT}\bigl\lVert \hat s_\phi - s_{\text{prod}}\bigr\rVert^2,
\]

\[
\mathcal{L}_\theta=\frac{\lVert\theta-\theta^\star\rVert^2}{\dim\theta},
\qquad
\mathcal{L}_x=\operatorname{mean}\bigl(x(t)-x_{\text{mech}}(t;\theta^\star)\bigr)^2 .
\]

The reference trajectory \(x_{\text{mech}}\) is solved once, before training, with
\(\theta^\star\) and the data-derived rates.

| Weight | Key | Default |
|---|---|---|
| \(w_p, w_a, w_r\) | `data_weight_phospho`, `_abundance`, `_mrna` | 1 |
| \(\lambda_k,\lambda_s\) | `prior_weight_k_act`, `prior_weight_s_prod` | 1 |
| \(\lambda_\theta\) | `prior_weight_theta` | 10 |
| \(\lambda_x\) | `prior_weight_traj` | 0.1 |

If the solve fails or the loss is not finite, the loss is the constant \(10^6\),
whose gradient carries no information.

## Optimisation

1. **First stage.** An Optax optimiser (AdaBelief by default) with global-norm
   gradient clipping, a constant learning rate and a fixed number of steps.
   Non-finite gradient entries are set to zero.
2. **Optional polish.** L-BFGS, run in chunks.

The only randomness is the network initialisation from `seed`.

[^node]: Chen et al. (2018); see [References](../references.md).
