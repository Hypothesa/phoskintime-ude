# Universal differential equation

A network is added to the whole mechanistic vector field[^ude]:

\[
\boxed{\dot x = f_{\text{mech}}(x,\theta,t) + g_\phi(x,t)}
\]

## The correction term

\[
g_\phi(x,t)=\operatorname{clip}\Bigl(\mathrm{MLP}_\phi\bigl([x,t]\bigr)\odot\tanh(\eta),\;-10,\;10\Bigr)
\]

- \(\mathrm{MLP}_\phi:\mathbb{R}^{d+1}\to\mathbb{R}^{d}\), \(d=3K+M+N\), with `depth`
  hidden layers of width `width_size` and `tanh` activation by default.
- \(\eta\in\mathbb{R}^d\) is a trainable gate, initialised as \(0.01\,\mathcal N(0,1)\),
  so the correction starts near zero.
- The clamp bounds each component: \(\lVert g_\phi\rVert_\infty\le 10\).
- \(t\) enters in raw data units; it is not normalised.

No constraint keeps the corrected states positive or inside \([0,1]\).

## Loss

\[
\mathcal{L}(\theta,\phi)=w_1 f_1+w_2 f_2+w_3 f_3+w_4 f_4+\lambda_g\,\Omega(\phi)
\]

with row-standardised residuals \(\tilde r_{ij}=(\hat y_{ij}-y_{ij})/s_i\), where
\(s_i\) is the standard deviation over time of observed row \(i\) (1 if nearly zero):

\[
f_1=\frac{1}{NT}\sum W^p\odot\tilde r_p^{\,2},\qquad\qquad
f_2=\frac{1}{|A^{\text{obs}}|}\sum W^a\odot\tilde r_A^{\,2},
\]

\[
f_4=\frac{1}{|R^{\text{obs}}|}\sum W^r\odot\tilde r_R^{\,2},
\]

\[
f_3=\frac{1}{\dim\theta}\Bigl(\lambda_2\lVert\theta\rVert^2+\lambda_{\text{net}}\,\alpha^{\top}L_\alpha\,\alpha\Bigr).
\]

The neural penalty has two forms:

=== "`residual_l2` (default)"

    \[\Omega=\frac1T\sum_{j=1}^{T}\bigl\lVert g_\phi(x(t_j),0)\bigr\rVert_2^2\]

    The time input is fixed at zero, while the ODE uses the true time.

=== "`param_l2`"

    \[\Omega=\frac{\lVert\phi\rVert_2^2+\lVert\eta\rVert_2^2}{\#\{\phi,\eta\}}\]

A failed or non-finite solve gives the constant \(10^3\).

## Training

```mermaid
flowchart LR
  I["θ₀ = (ℓ+u)/2, φ from seed"] --> A["Adam on (θ, φ)"]
  A --> T["θ = ℓ + (u−ℓ)·σ(z)"]
  T --> L["L-BFGS on (z, φ)"]
  L --> C["clip θ, dense re-simulation, export"]
```

**Adam** runs for a fixed number of steps with global-norm clipping and no schedule or
early stopping. **L-BFGS** then works in unconstrained coordinates

\[
z=\operatorname{logit}\Bigl(\operatorname{clip}\tfrac{\theta-\ell}{u-\ell}\Bigr),\qquad
\theta=\ell+(u-\ell)\,\sigma(z),
\]

so the box \([\ell,u]\) holds by construction.

## Identifiability

\(\theta\) and \(g_\phi\) are fitted together. Any part of the mechanistic field that
\(g_\phi\) can represent may be absorbed by it, so a good fit does not identify
\(\theta\), and the split depends on \(\lambda_g\). Treat large corrections as
hypotheses about missing structure, not as evidence.

[^ude]: Rackauckas et al. (2020); see [References](../references.md).
