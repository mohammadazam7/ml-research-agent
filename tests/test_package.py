import tomllib
from pathlib import Path

import ml_research_agent


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert ml_research_agent.__version__ == version
