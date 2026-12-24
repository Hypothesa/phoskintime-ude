# Changelog
All notable changes are listed here, newest first.

## [Unreleased]

### Added
- `Result.figure(top=10)`: the bar chart `Result.plot` writes, as a matplotlib `Figure`, made without pyplot
  and without changing the backend. `Result.plot` draws through it and writes the same image.
- The docs page "Use it from Python"; a test runs its example.

## [0.1.0] - 2026-12-20
The first release. Not validated on real data.
[doi:10.5281/zenodo.25448817](https://doi.org/10.5281/zenodo.25448817)

### Added
- The package `phoskintime-ude` (import name `phoskintime_ude`, command `phoskintime-ude`).
- A neural correction on the reaction rates of a model already fitted by PhosKinTime, with all fitted parameters
  frozen (a universal differential equation), read from the PEtab problem that `phoskintime export petab` writes.
- A report of which reactions the mechanism gets wrong.
- A parity check against PhosKinTime's own predictions; training is refused if it fails.

### Changed
- The repository was converted into this package. The earlier hybrid models are kept under the git tag
  `archive/hybrid-models`.
