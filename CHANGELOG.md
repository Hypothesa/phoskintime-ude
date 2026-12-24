# Changelog
All notable changes are listed here, newest first.

## [0.2.0] - 2026-12-24
[doi:10.5281/zenodo.25601154](https://doi.org/10.5281/zenodo.25601154)

Runs fitted with an estimated-noise likelihood can be loaded.

### Fixed
- A run fitted with an estimated-noise likelihood (`log_fc_gaussian`) could not be compiled: its PEtab
  `noiseFormula` names the parameter `sigma_<modality>`, which the SBML model does not define (#72). A PEtab parameter
  that an observable or noise formula names but the SBML does not define is now added to the model as a constant with
  its fitted `nominalValue`, like the model's other fitted parameters. A name that is in neither, or such a parameter
  without a `nominalValue`, is refused with an `UnsupportedModel` error that names it.

## [0.1.1] - 2026-12-24
[doi:10.5281/zenodo.25586457](https://doi.org/10.5281/zenodo.25586457)

The Python facade: every part of a result as a DataFrame or a Figure. No change to the method, the defaults
or the outputs.

### Added
- `Result.figure(top=10)`: the bar chart `Result.plot` writes, as a matplotlib `Figure`, made without pyplot
  and without changing the backend. `Result.plot` draws through it and writes the same image.
- `Result.gaps()`, `.corrected()`, `.improvement()` and `.heldout()`: the reactions, the predictions, the summary
  as one row and the held-out rows, as DataFrames.
- `Result.open(folder)`: read back what `Result.save` wrote, without training.
- `UDE.parity(tolerance=1e-4)`: `UDE.check` as a one-row DataFrame.
- `Correction.from_settings`: the untrained network of a fit's settings, used by `UDE.load` and `Result.open`.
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
