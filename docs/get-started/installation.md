# Installation

Python 3.11 is the version used in CI. The locked `jaxlib` has no wheel for
CPython 3.15, so name the version explicitly.

=== "Models and tests"

    ```bash
    uv sync --locked --extra dev --python 3.11
    uv run pytest
    ```

=== "Documentation"

    ```bash
    uv sync --locked --extra docs --python 3.11
    uv run zensical serve
    ```

=== "Computation-graph PDFs"

    ```bash
    uv sync --locked --extra jaxpr --python 3.11
    ```

The reference implementation is the package `phoscrosstalk_hybrid` under
`handover/src/`. It enables 64-bit floating point in JAX when the mechanistic
model is imported.
