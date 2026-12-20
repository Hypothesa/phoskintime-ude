## What and why
<!-- one paragraph; link the issue: Fixes #123 -->

## How it was checked
<!-- commands you ran and what they showed; tests on synthetic inputs say nothing about real data -->

## Checklist
- [ ] Tests pass locally (`uv run --extra dev pytest -q`), and behaviour changes have a test
- [ ] `uvx ruff@0.17.8 check` passes
- [ ] No unpublished or restricted data, in files or in this text; test inputs are synthetic
- [ ] Fitted parameters stay frozen
- [ ] Docs and changelog updated
- [ ] No secrets, tokens or personal data
