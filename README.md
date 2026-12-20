# PhosCrosstalk

Hybrid mechanistic–neural ODE models of phosphorylation dynamics, handed over to
PhosKinTime:

- a **neural latent-rate ODE** (`node`), and
- a **universal differential equation** (`ude`; called "PINN" in earlier versions,
  although every training loss integrates the ODE).

Documentation: `docs/`, built with Zensical. Hand-over package: [handover/](handover/README.md).

## Layout

| Path | Content |
|---|---|
| `handover/` | Specification, integration notes, reference implementation and golden tests |
| `docs/`, `zensical.toml` | Documentation with the mathematics and the API reference |
| `phoscrosstalk/` | Old import paths, re-exporting the reference implementation |
| `notebooks/` | Two demonstration notebooks and synthetic `sample_data/` |
| `tests/` | Unit tests |

## Install and test

The locked `jaxlib` has no wheel for CPython 3.15, so name the version:

```bash
uv sync --locked --extra dev --python 3.11
uv run pytest
```

Documentation:

```bash
uv sync --locked --extra docs --python 3.11
uv run zensical serve
```

## Status

Not validated. The tests check behaviour on small synthetic inputs; no training on
experimental measurements was run for this version.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
