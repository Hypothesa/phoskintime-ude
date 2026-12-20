import shutil
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data" / "synthetic"


@pytest.fixture(scope="session")
def petab_dir() -> Path:
    return DATA


@pytest.fixture
def petab_copy(tmp_path) -> Path:
    """A writable copy of the synthetic problem."""
    return Path(shutil.copytree(DATA, tmp_path / "petab"))


@pytest.fixture(scope="session")
def ude():
    from phoskintime_ude import UDE

    return UDE.from_petab(DATA)
