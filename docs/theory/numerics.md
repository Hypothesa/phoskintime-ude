# Numerical methods

## Integration

Both models use Diffrax with adaptive PID step-size control. A step of size \(h\)
is accepted when the scaled error estimate satisfies

\[
\operatorname{err}=\Bigl\lVert \frac{e}{\text{atol}+\text{rtol}\cdot\max(|x_n|,|x_{n+1}|)}\Bigr\rVert \le 1 .
\]

| | `node` | `ude` |
|---|---|---|
| Solver | Tsit5 (fixed)[^tsit] | `[solver] ode_solver`, default Tsit5 |
| `rtol`, `atol` defaults | \(10^{-5}\), \(10^{-7}\) | \(10^{-8}\), \(10^{-8}\) |
| Adjoint | recursive checkpointing | `[solver] ode_adjoint` |

With piecewise-constant forcing no jump times are passed to the solver; the step
controller resolves the discontinuities.

## Differentiation

Gradients are computed in reverse mode through the discretised solve
(discretise-then-optimise), with checkpointing to bound memory.

## Precision

All computation is in float64.

[^tsit]: Tsitouras (2011); see [References](../references.md).
