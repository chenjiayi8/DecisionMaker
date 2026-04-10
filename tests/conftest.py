from __future__ import annotations

import json
from pathlib import Path

import pytest

from decision_memory.service import ingest_sessions


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "decision-memory.db"


@pytest.fixture()
def options_json() -> str:
    return json.dumps(
        [
            {"option_id": "postgres", "label": "Postgres", "features": ["postgres", "server"]},
            {"option_id": "sqlite", "label": "SQLite", "features": ["sqlite", "local", "structured_claims"]},
        ]
    )


@pytest.fixture()
def populated_db(db_path: Path) -> Path:
    ingest_sessions(str(db_path), claude_dir="tests/fixtures", codex_dir="tests/fixtures")
    return db_path
