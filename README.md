<p align="center">
  <img src="https://raw.githubusercontent.com/bibymaths/phoskintime-ude/main/docs/assets/brand/logo.svg" alt="phoskintime-ude logo" width="120">
</p>

<h1 align="center">phoskintime-ude</h1>

<p align="center"><b>Find what a fitted PhosKinTime model misses, with every fitted parameter frozen.</b></p>

[![PyPI](https://img.shields.io/pypi/v/phoskintime-ude.svg)](https://pypi.org/project/phoskintime-ude/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25448816.svg)](https://doi.org/10.5281/zenodo.25448816)

[Documentation](https://bibymaths.github.io/phoskintime-ude/) ·
[Quick start](https://bibymaths.github.io/phoskintime-ude/quickstart/) ·
[Changelog](CHANGELOG.md)

A small neural network multiplies the reaction rates of a model that
[PhosKinTime](https://github.com/bibymaths/phoskintime) has fitted,
`v × exp(g(x, t))`. The fitted parameters never change. The reactions that need a large
correction are where the mechanism disagrees with the data. This is a universal
differential equation used as a diagnostic.

## Use

```bash
pip install phoskintime-ude

phoskintime export petab --run results --out petab   # in your PhosKinTime project
phoskintime-ude check petab                          # does JAX reproduce the fit?
phoskintime-ude fit petab --out correction           # train; parameters stay frozen
```

```python
from phoskintime_ude import UDE

ude = UDE.from_petab("petab")
result = ude.fit(steps=500, holdout_times=[240, 960])
print(result.reactions.head())
```

## Status

Version 0.2.0, **not validated on real data**. Tested on a small
synthetic model. Read [Limitations](docs/limitations.md) and
[Interpreting results](docs/interpreting.md) before relying on a ranking.

## Ecosystem

| repository | role |
|---|---|
| [chronosptm](https://github.com/bibymaths/chronosptm) | stores curated PTM time series |
| [ptmweave](https://github.com/bibymaths/ptmweave) | builds the network |
| [KinOpt](https://github.com/bibymaths/KinOpt) / [TFOpt](https://github.com/bibymaths/TFOpt) | weight it |
| [phoskintime](https://github.com/bibymaths/phoskintime) | models and fits it |
| **phoskintime-ude** | finds what the fitted model misses |
| [phoskintime-vis](https://github.com/BioVisForge/phoskintime-vis) | shows it |
| [phoskintime-models](https://github.com/bibymaths/phoskintime-models) | keeps fitted results |

## Development

```bash
uv sync --locked --extra dev
uv run pytest
uv sync --locked --extra docs && uv run zensical serve
```

Earlier hybrid models that lived in this repository are kept under the git tag
`archive/hybrid-models`.

## Citation and licence

Mishra, A. *phoskintime-ude*. Zenodo. [doi:10.5281/zenodo.25448816](https://doi.org/10.5281/zenodo.25448816) (all versions; 0.2.0 is
[doi:10.5281/zenodo.25601154](https://doi.org/10.5281/zenodo.25601154), 0.1.1 is
[doi:10.5281/zenodo.25586457](https://doi.org/10.5281/zenodo.25586457), 0.1.0 is
[doi:10.5281/zenodo.25448817](https://doi.org/10.5281/zenodo.25448817)). See [CITATION.cff](CITATION.cff). BSD 3-Clause, [LICENSE](LICENSE).
