# Contributing to phoskintime-ude

Thanks for helping. Please read the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## No unpublished data
Never put unpublished or restricted data in a commit, an issue, a pull request or a comment, including a model fitted
to such data. Test inputs in `tests/data/` are **synthetic**. Everything in a public repository stays in its history.

## What is welcome
- Documentation, tests and bug fixes: open a pull request.
- A new feature or a change to what is read from the PEtab problem: open an issue first.
- Changes to the mechanistic model, its fitting or its export belong in
  [PhosKinTime](https://github.com/bibymaths/phoskintime). This package keeps the fitted parameters frozen.

## Workflow
1. Fork, then branch from `main`: `git switch -c short-description`.
2. Set up: `uv sync --locked --extra dev` and `uvx pre-commit install`.
3. Make focused commits with clear messages (what and why). Add a test for any behaviour change.
4. Run `uv run --extra dev pytest -q` and `uvx ruff@0.17.8 check`.
5. For documentation changes, run `uv run --locked --extra docs zensical build --strict --clean`.
6. Open a pull request with the template. The checks must pass. Pull requests are squashed on merge.

Loading a model executes code generated from its SBML file: only open model files from a pull request or an issue
after reading them (see [SECURITY.md](SECURITY.md)).

One person maintains this project, so a review can take a while.

## Security
Not here: see [SECURITY.md](SECURITY.md).
