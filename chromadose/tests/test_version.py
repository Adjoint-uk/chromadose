"""__version__ is read from package metadata, which comes from pyproject.toml."""

import subprocess
import sys
import tomllib
from pathlib import Path

import chromadose

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _pyproject_version() -> str:
    with PYPROJECT.open("rb") as f:
        return str(tomllib.load(f)["project"]["version"])


def test_version_matches_pyproject() -> None:
    assert chromadose.__version__ == _pyproject_version()


def test_cli_version_matches_pyproject() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "chromadose.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"chromadose {_pyproject_version()}"
