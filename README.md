# PhosCrosstalk

Two hybrid mechanistic-neural ODE models for phosphorylation time series. The models are prepared for hand-over to
[phoskintime](handover/README.md).

This repository was reduced to these parts. The earlier pipeline, app, optimisers
and analyses are in the git history up to commit `5baae9b`.

## What is here

| Path | Content |
|---|---|
| `handover/` | Specification, integration notes and reference implementation (`src/phoscrosstalk_hybrid`) |
| `phoscrosstalk/neuralODE.py`, `phoscrosstalk/pinn/` | Old import paths, re-exporting the reference implementation |
| `notebooks/` | Two demonstration notebooks and synthetic `sample_data/` |
| `tests/`, `handover/tests/` | Unit tests and golden tests |

The model called "PINN" in earlier versions is a universal differential equation:
every training loss integrates the ODE. It is named `ude` in the reference
implementation.

## Install and test

The locked `jaxlib` has no wheel for CPython 3.15, so name the version:

```bash
uv sync --locked --extra dev --python 3.11
uv run pytest
```

## Data

No PTM network data or data curation code is kept here; ptmweave handles that.
The readers in `core/data_io.py` accept the network files the models take as
input. Data derived from PhosphoSitePlus, KEA or PTMcode2 must not be committed.

## Status

Not validated. The tests check behaviour on small synthetic inputs; no full
training on real data was run for this version.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
