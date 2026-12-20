# Third-party software

Runtime dependencies. They are not bundled: the installer downloads each from the package index, under its own licence.
Licences were read in the installed distributions' metadata and licence files, at the versions shown; other versions
may differ. This is not legal advice.

| package | version checked | licence |
|---|---|---|
| [jax](https://github.com/jax-ml/jax) | 0.12.1 | Apache-2.0 |
| [diffrax](https://github.com/patrick-kidger/diffrax) | 0.7.2 | Apache-2.0 |
| [equinox](https://github.com/patrick-kidger/equinox) | 0.13.8 | Apache-2.0 |
| [optax](https://github.com/google-deepmind/optax) | 0.2.9 | Apache-2.0 |
| [sbmlode](https://github.com/matthiaskoenig/sbmlode) | 0.3.4 | MIT |
| [python-libsbml](https://sbml.org) | 5.22.0 | LGPL-2.1-or-later |
| [numpy](https://numpy.org) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [pandas](https://pandas.pydata.org) | 3.1.2 | BSD-3-Clause |
| [PyYAML](https://pyyaml.org) | 6.0.5 | MIT |

Transitive dependencies (for example `jaxlib`) are not listed here; their licences are unverified.

PhosKinTime is not a dependency: this package reads the files it exports.
