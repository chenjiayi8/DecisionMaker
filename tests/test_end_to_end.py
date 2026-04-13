from __future__ import annotations

from decision_memory.service import delegate_query, ingest_sessions, parse_options_json

OPTIONS = parse_options_json(
    '[{"option_id":"postgres","label":"Postgres","features":["postgres","server"]},'
    '{"option_id":"sqlite","label":"SQLite","features":["sqlite","local","structured_claims"]}]'
)


def test_vertical_slice_min(db_path, memory_extractor):
    ingest_sessions(
        str(db_path),
        claude_dir="tests/fixtures",
        codex_dir="tests/fixtures",
        extractor=memory_extractor,
    )
    result = delegate_query(str(db_path), "Which storage should we use for v1?", OPTIONS)
    assert result["recommendation"]["choice"] == "sqlite"
    assert result["recommendation"]["evidence_references"]


def test_end_to_end_returns_none_when_no_supporting_claims(db_path, memory_extractor):
    ingest_sessions(
        str(db_path),
        claude_dir="tests/fixtures",
        codex_dir="tests/fixtures",
        extractor=memory_extractor,
    )
    options = parse_options_json(
        '[{"option_id":"graph","label":"Graph Database","features":["graph","neo4j"]},'
        '{"option_id":"postgres","label":"Postgres","features":["postgres","server"]}]'
    )
    result = delegate_query(str(db_path), "Which storage should we use for v1?", options)
    assert result["recommendation"]["choice"] is None
    assert result["recommendation"]["confidence"] == 0.0
    assert result["recommendation"]["reason"] == "no_supporting_claims"
