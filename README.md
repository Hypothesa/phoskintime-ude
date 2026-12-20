# PhosCrosstalk

Curated PTM network data and two hybrid mechanistic-neural ODE models for
phosphorylation time series. The models are prepared for hand-over to
[phoskintime](handover/README.md).

This repository was reduced to these parts. The earlier pipeline, app, optimisers
and analyses are in the git history up to commit `5baae9b`.

## What is here

| Path | Content |
|---|---|
| `handover/` | Specification, integration notes and reference implementation (`src/phoscrosstalk_hybrid`) |
| `phoscrosstalk/data_curator.py` | Builds `data_curated/` ([docs](docs/curated_data.md)) |
| `phoscrosstalk/data_manifest.py` | Writes and checks the provenance manifest |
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

## Curated data

`data_curated/` is not in git and must stay out: it derives from PhosphoSitePlus,
KEA and PTMcode2, whose terms do not allow redistribution.

```bash
python -m phoscrosstalk.data_curator --help
python -m phoscrosstalk.data_manifest --check
```

## Status

Not validated. The tests check behaviour on small synthetic inputs; no full
training on real data was run for this version.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
