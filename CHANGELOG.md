# Changelog
All notable changes are listed here, newest first.

## [Unreleased]
Planned as 0.1.0, the first release. Not validated on real data.

### Added
- The package `phoskintime-ude` (import name `phoskintime_ude`, command `phoskintime-ude`).
- A neural correction on the reaction rates of a model already fitted by PhosKinTime, with all fitted parameters
  frozen (a universal differential equation), read from the PEtab problem that `phoskintime export petab` writes.
- A report of which reactions the mechanism gets wrong.

### Changed
- The repository was converted from PhosCrosstalk. The earlier hybrid models are kept under the git tag
  `archive/hybrid-models`.
