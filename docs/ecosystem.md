# PhosKinTime ecosystem

| repository | role |
|---|---|
| [chronosptm](https://github.com/bibymaths/chronosptm) | stores curated PTM time series |
| [ptmweave](https://github.com/bibymaths/ptmweave) | builds the network |
| [KinOpt](https://github.com/bibymaths/KinOpt) / [TFOpt](https://github.com/bibymaths/TFOpt) | weight it |
| [phoskintime](https://github.com/bibymaths/phoskintime) | models and fits it |
| **phoskintime-ude** ([doi:10.5281/zenodo.25448816](https://doi.org/10.5281/zenodo.25448816)) | finds what the fitted model misses |
| [phoskintime-vis](https://github.com/BioVisForge/phoskintime-vis) | shows it |
| [phoskintime-models](https://github.com/bibymaths/phoskintime-models) | keeps fitted results |

## From PhosKinTime

The hand-over is the PEtab problem of `phoskintime export petab` (tested with
PhosKinTime 0.7.1). Nothing in PhosKinTime has to change, and this package never
writes into a run folder.

## With phoskintime-models

A run bundle (`.pkt.zip`) does not hold the measurements as PEtab, so this package
cannot train from a bundle alone. Export the PEtab problem from the run folder and keep
it with the bundle:

```bash
phoskintime export petab --run <run folder> --out <petab folder>
phoskintime-ude fit <petab folder> --out <correction folder>
```
