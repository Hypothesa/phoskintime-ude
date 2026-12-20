# Verification

Golden tests in `handover/tests/` compare the reference implementation with arrays
produced by the code before the refactor:

- loss and every component at fixed parameters;
- one training step from a fixed seed;
- the simulated trajectory;
- the mechanistic right-hand side for `dist`, `seq` and `rand`.

A comparison passes when

\[
|y_{\text{new}}-y_{\text{gold}}|\le \text{atol}+\text{rtol}\,|y_{\text{gold}}|
\]

with \(\text{rtol}=10^{-8}\), \(\text{atol}=10^{-11}\) (L-BFGS case:
\(10^{-5}\), \(10^{-8}\)). Spread was measured on one CPU and one JAX version.

```bash
uv run pytest handover/tests -o addopts=""
```

!!! warning "What this does not show"
    Passing means behaviour is unchanged. It is not scientific validation: no training
    on experimental measurements, no GPU run, and the notebooks were not executed.
