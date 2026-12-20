# phoskintime-ude

[![PyPI](https://img.shields.io/pypi/v/phoskintime-ude.svg)](https://pypi.org/project/phoskintime-ude/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25448816.svg)](https://doi.org/10.5281/zenodo.25448816)

**Find what a fitted [PhosKinTime](https://github.com/bibymaths/phoskintime) model misses.**

You have a model that PhosKinTime has fitted. Where does it still disagree with the
data, and which reaction is the likely place? `phoskintime-ude` answers that without
touching a single fitted parameter.

\[
v_r(x, t) \;=\; v_r^{\text{fitted}}(x, t;\theta^\star)\cdot e^{\,g_r(x,t)},
\qquad \theta^\star \text{ frozen}
\]

A small neural network \(g\) multiplies the reaction rates. Only its weights are
trained. Reactions that need a large \(g\) are where the mechanism falls short.

```mermaid
flowchart LR
  P[PhosKinTime fit] --> E["export petab"]
  E --> C{"parity: JAX model = fitted model?"}
  C -- yes --> T["train g, parameters frozen"]
  C -- no --> S[stop]
  T --> R[ranked reactions]
  R --> M[propose a mechanism change]
  M --> P
```

- [Quick start](quickstart.md)
- [Method](method.md)
- [Interpreting results](interpreting.md), before you trust a ranking

!!! warning "Not validated on real data"
    Tests use a small synthetic model. A planted error is recovered there; nothing is
    known yet about performance on real data or large models.

## Cite

Mishra, A. *phoskintime-ude*. Zenodo.
[doi:10.5281/zenodo.25448816](https://doi.org/10.5281/zenodo.25448816) (all versions).
