from __future__ import annotations

import json
from pathlib import Path

import pytest

from decision_memory.extract.llm import ExtractedMemory, ExtractedMemoryBatch
from decision_memory.service import ingest_sessions


class StaticMemoryExtractor:
    def __init__(self, memories=None):
        self.memories = (
            [
                ExtractedMemory(
                    memory_type="decision",
                    statement="Use SQLite as the system of record.",
                    proposal_summary="Use SQLite as the system of record.",
                    user_stance="accepted",
                    refusal_reason=None,
                    user_suggested_alternative=None,
                    evidence_message_indices=[2, 3],
                    confidence=0.9,
                    noise_reason=None,
                )
            ]
            if memories is None
            else memories
        )

    def extract_window(self, window):
        return ExtractedMemoryBatch(memories=self.memories)


@pytest.fixture()
def memory_extractor():
    return StaticMemoryExtractor()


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
def populated_db(db_path: Path, memory_extractor: StaticMemoryExtractor) -> Path:
    ingest_sessions(
        str(db_path),
        claude_dir="tests/fixtures",
        codex_dir="tests/fixtures",
        extractor=memory_extractor,
    )
    return db_path
