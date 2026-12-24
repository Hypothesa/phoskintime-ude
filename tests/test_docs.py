"""The example on the "Use it from Python" page runs as written."""

import re
import shutil
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[1] / "docs" / "python.md"


def test_python_page_example_runs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from conftest import DATA

    example = re.findall(r"```python\n(.*?)```", PAGE.read_text(), re.S)[0]
    shutil.copytree(DATA, tmp_path / "petab")
    monkeypatch.chdir(tmp_path)
    exec(compile(example, str(PAGE), "exec"), {})
    assert (tmp_path / "correction" / "reactions.tsv").is_file()
