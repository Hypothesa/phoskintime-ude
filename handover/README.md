# Hand-over to phoskintime

Two hybrid mechanistic-neural models of phosphorylation time series, as a
specification and a reference implementation.

| File | Content |
|---|---|
| [SPEC.md](SPEC.md) | Mathematics, state layout, loss, training, outputs, assumptions, failure modes, references |
| [INTEGRATION.md](INTEGRATION.md) | Three integration options and what each needs and breaks |
| [PTMWEAVE_NOTES.md](PTMWEAVE_NOTES.md) | Data sources, formats, licences, for ptmweave |
| `src/phoscrosstalk_hybrid/` | `node` (neural ODE), `ude` (universal differential equation), `core` (mechanistic model, inputs) |
| `tests/` | Golden tests and their generator |
| `example.py` | Both models on the synthetic sample data |

The only things used from outside this folder are the four synthetic files in
`../notebooks/sample_data/` (by `example.py` and the golden generator; the tests
themselves read `tests/goldens/inputs.npz`).

## Read before using

- **The former "PINN" is a UDE.** Every training loss integrates the ODE. There
  was no collocation or residual-only loss, so nothing was held back.
- **The UDE does not train with the code's default settings.** Set
  `[solver] ode_adjoint = "recursive"`.
- **`s_prod(t)` is computed from the phosphosite data being fitted**, so a fit is
  not a prediction from independent inputs.
- **The neural ODE starts from a mechanistic fit (`theta_best`) that you must
  supply.** No mechanistic fitter is included.
- The UDE's L-BFGS polish can silently do nothing (SPEC.md, Part 2).

## Dependencies

Versions from `uv.lock`: Python 3.11, numpy 2.2.2, jax and jaxlib 0.8.3, diffrax
0.7.2, equinox 0.13.7, optax 0.2.8, optimistix 0.1.0, lineax 0.1.0. The full set
is in the repository's `pyproject.toml`; the models also use pandas, matplotlib,
seaborn and rich. WeasyPrint is optional (PDF dump of the computation graph).

## Run

From the repository root:

```bash
uv sync --locked --extra dev --python 3.11
uv run pytest handover/tests -o addopts=""
PYTHONPATH=handover/src uv run python handover/example.py example_out
```

With `handover/` copied elsewhere: put `src/` on `PYTHONPATH` and run
`pytest tests`.

## Tests and tolerances

The goldens were generated from the code before the refactor (commit `5baae9b`):
loss and every term at fixed parameters, one training step from a fixed seed, the
simulated trajectory, and the mechanistic right-hand side for `dist`, `seq` and
`rand`.

`|new - golden| <= atol + rtol * |golden|`, with `rtol = 1e-8`, `atol = 1e-11`;
the L-BFGS case uses `rtol = 1e-5`, `atol = 1e-8` because its line search
amplifies rounding. Spread was measured on one CPU and one JAX version only; on
another machine a failure may be numerical rather than a change in behaviour.

## Verified

- The refactored code reproduces the pre-refactor goldens and passes the unit
  tests.
- On the pre-refactor code, the goldens fail when a loss weight, a parameter or a
  constant in the mechanism is perturbed.
- The example runs both models and writes their bundles.

## Not verified

- **Neither model is validated scientifically.** No training on real data was run.
- Not covered by goldens: the neural L-BFGS polish, the Optimistix
  gradient-descent path, the `scan` training loop, optimisers other than Adam and
  SGD, implicit solvers, plots and exact TSV output, runs without mRNA or
  abundance data. The `scan` loop, the neural L-BFGS polish, plots and exports
  were compared once with the old code, not kept as tests.
- Notebooks 12 and 13 were not executed.
- No GPU run.
- Nothing was checked against phoskintime's code.
