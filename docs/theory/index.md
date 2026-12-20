# Problem and notation

A signalling network has \(K\) proteins, \(M\) kinases and \(N\) phosphosites. The
state is

\[
x = \bigl(R,\; S,\; A,\; K^{\text{dyn}},\; p\bigr)\in\mathbb{R}^{3K+M+N}
\]

| Block | Size | Meaning |
|---|---|---|
| \(R\) | \(K\) | latent mRNA level |
| \(S\) | \(K\) | protein signalling state |
| \(A\) | \(K\) | protein abundance |
| \(K^{\text{dyn}}\) | \(M\) | kinase activity |
| \(p\) | \(N\) | relative phosphosite signal |

Observations are time series of \(p\) (and, where available, of \(A\) and \(R\)) at
times \(t_1 < \dots < t_T\).

## Fitting as constrained optimisation

Both models solve

\[
\min_{\vartheta}\; \mathcal{L}\bigl(x_\vartheta(t_1),\dots,x_\vartheta(t_T);\,\vartheta\bigr)
\quad\text{subject to}\quad
\dot x_\vartheta = f_\vartheta(x_\vartheta,t),\qquad x_\vartheta(t_1)=x_0 .
\]

The constraint is enforced by numerical integration: gradients are those of the
discretised solve, obtained by reverse-mode differentiation with recursive
checkpointing. This is what separates these models from a physics-informed neural
network, which approximates \(x\) by a network and penalises
\(\lVert \dot x - f(x,t)\rVert\) at collocation points[^pinn].

## Initial state

\(R(t_1)\) is the first mRNA value clipped to \([0,10]\) (1 if unavailable),
\(S=0\), \(K^{\text{dyn}}=0\), \(A\) the first abundance value clipped to the
abundance range (0 if unobserved) and \(p\) the first phosphosite value clipped to
\(\ge 0\).

[^pinn]: Raissi, Perdikaris and Karniadakis (2019); see [References](../references.md).
