from __future__ import annotations

import tomllib
from pathlib import Path


def test_console_scripts_are_declared() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["scripts"] == {
        "decision-memory": "decision_memory.cli:main",
        "decision-memory-mcp": "decision_memory.mcp_stdio:main",
    }
