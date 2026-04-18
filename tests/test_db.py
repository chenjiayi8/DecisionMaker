from __future__ import annotations

import sqlite3

import pytest

from decision_memory import db
from decision_memory.extract.claims import extract_claims
from decision_memory.extract.phases import PhaseWindow
from decision_memory.ingest import parse_claude_session
from decision_memory.ingest.base import inline_session_file
from decision_memory.models import (
    EvidenceSpan,
    ExtractedClaim,
    ExtractedClaimBundle,
    ProjectIdentity,
    SessionRecord,
)


def _source_id_for(transcript):
    return db.build_source_id(
        transcript.session.source_type,
        transcript.session.session_id,
        db.session_file_hash(transcript.session.session_file),
    )


def _claim(claim_id):
    return ExtractedClaim(
        claim_id=claim_id,
        claim_type="decision",
        subject="frank",
        predicate="decision",
        object="Use raw_sql for exploratory AI queries.",
        normalized_statement="use raw_sql for exploratory ai queries",
        rationale_summary="Use raw_sql for exploratory AI queries.",
        status="active",
        confidence=0.9,
        created_at=None,
        last_supported_at=None,
        extractor_metadata_json='{"extractor":"test"}',
    )


def _session(project_name: str, session_id: str) -> SessionRecord:
    project_path = f"/tmp/worktrees/{project_name}/{session_id}"
    return SessionRecord(
        source_type="claude",
        session_id=session_id,
        session_file="tests/fixtures/claude_session_min.jsonl",
        cwd=project_path,
        identity=ProjectIdentity(
            project_name=project_name,
            project_path=project_path,
            git_root=f"/tmp/repos/{project_name}",
            git_branch="main",
            git_remote=None,
            project_identity_method="test",
        ),
        started_at=None,
        ended_at=None,
    )


def test_schema_creation_and_unique_indexes(db_path):
    db.initialize_database(db_path)
    with db.connect(db_path) as conn:
        indexes = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {"idx_sources_unique", "idx_claims_unique", "idx_spans_unique", "idx_claim_evidence_unique"} <= indexes
        assert db.detect_schema_version(conn) == db.SCHEMA_VERSION


def test_schema_v4_creates_project_name_index(db_path):
    assert db.initialize_database(db_path) == 4
    with db.connect(db_path) as conn:
        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }

    assert "idx_sources_project_name" in indexes


def test_search_claims_can_filter_by_logical_project_without_path_leak(db_path):
    db.initialize_database(db_path)
    decision_session = _session("DecisionMaker", "decision-session")
    other_session = _session("OtherProject", "other-session")
    decision_claim = _claim("claim-decision")
    other_claim = _claim("claim-other")
    decision_claim.normalized_statement = "use sqlite for decisionmaker memory"
    other_claim.normalized_statement = "use sqlite for other project memory"
    decision_bundle = ExtractedClaimBundle(
        claims=[decision_claim],
        spans=[EvidenceSpan("span-decision", "", "assistant", 0, "Use sqlite for DecisionMaker.", None)],
        claim_evidence={"claim-decision": ["span-decision"]},
    )
    other_bundle = ExtractedClaimBundle(
        claims=[other_claim],
        spans=[EvidenceSpan("span-other", "", "assistant", 0, "Use sqlite for OtherProject.", None)],
        claim_evidence={"claim-other": ["span-other"]},
    )

    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(conn, decision_session, decision_bundle)
        db.ingest_claim_bundle(conn, other_session, other_bundle)
        unscoped = db.search_claims(conn, "sqlite")
        decision_results = db.search_claims(conn, "sqlite", project="DecisionMaker")
        missing_results = db.search_claims(conn, "sqlite", project="MissingProject")

    assert {row["claim_id"] for row in unscoped} == {"claim-decision", "claim-other"}
    assert [row["claim_id"] for row in decision_results] == ["claim-decision"]
    assert decision_results[0]["project_name"] == "DecisionMaker"
    assert "project_path" not in decision_results[0]
    assert missing_results == []


def test_search_claims_fallback_filters_by_project_without_path_leak(db_path):
    db.initialize_database(db_path)
    decision_session = _session("DecisionMaker", "fallback-decision-session")
    other_session = _session("OtherProject", "fallback-other-session")
    decision_claim = _claim("claim-fallback-decision")
    other_claim = _claim("claim-fallback-other")
    decision_claim.normalized_statement = "use sqlite fallback for decisionmaker memory"
    other_claim.normalized_statement = "use sqlite fallback for other project memory"
    decision_bundle = ExtractedClaimBundle(
        claims=[decision_claim],
        spans=[EvidenceSpan("span-fallback-decision", "", "assistant", 0, "Use sqlite fallback.", None)],
        claim_evidence={"claim-fallback-decision": ["span-fallback-decision"]},
    )
    other_bundle = ExtractedClaimBundle(
        claims=[other_claim],
        spans=[EvidenceSpan("span-fallback-other", "", "assistant", 0, "Use sqlite fallback.", None)],
        claim_evidence={"claim-fallback-other": ["span-fallback-other"]},
    )

    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(conn, decision_session, decision_bundle)
        db.ingest_claim_bundle(conn, other_session, other_bundle)
        conn.execute("DROP TABLE claims_fts")
        assert conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='claims_fts'"
        ).fetchone() is None

        unscoped = db.search_claims(conn, "sqlite")
        decision_results = db.search_claims(conn, "sqlite", project="DecisionMaker")
        missing_results = db.search_claims(conn, "sqlite", project="MissingProject")

    assert {row["claim_id"] for row in unscoped} == {
        "claim-fallback-decision",
        "claim-fallback-other",
    }
    assert [row["claim_id"] for row in decision_results] == ["claim-fallback-decision"]
    assert decision_results[0]["project_name"] == "DecisionMaker"
    assert "project_path" not in decision_results[0]
    assert missing_results == []


def test_load_candidate_claims_includes_evidence_order_metadata(db_path):
    db.initialize_database(db_path)
    session = _session("DecisionMaker", "resolution-session")
    claim = _claim("claim-resolution")
    claim.claim_type = "refusal"
    claim.normalized_statement = "the user refused runtime only configuration"
    claim.rationale_summary = "Runtime-only configuration was rejected."
    claim.created_at = "2026-04-16T11:23:47.896Z"
    claim.last_supported_at = "2026-04-16T11:23:47.896Z"
    span = EvidenceSpan(
        "span-resolution",
        "",
        "user",
        23,
        "No, DECISION_MEMORY_DB should be configured also when installed",
        "2026-04-16T11:23:47.896Z",
    )
    bundle = ExtractedClaimBundle(
        claims=[claim],
        spans=[span],
        claim_evidence={"claim-resolution": ["span-resolution"]},
    )

    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(conn, session, bundle)
        candidates = db.load_candidate_claims(conn, [])

    expected_source_id = db.build_source_id(
        session.source_type,
        session.session_id,
        db.session_file_hash(session.session_file),
    )
    candidate = candidates[0]
    assert candidate["claim_id"] == "claim-resolution"
    assert candidate["claim_type"] == "refusal"
    assert candidate["source_id"] == expected_source_id
    assert candidate["project_name"] == "DecisionMaker"
    assert candidate["created_at"] == "2026-04-16T11:23:47.896Z"
    assert candidate["last_supported_at"] == "2026-04-16T11:23:47.896Z"
    assert candidate["evidence_references"] == [
        {"claim_id": "claim-resolution", "span_id": "span-resolution", "evidence_role": "support"}
    ]
    assert candidate["evidence"] == [
        {
            "claim_id": "claim-resolution",
            "span_id": "span-resolution",
            "evidence_role": "support",
            "speaker": "user",
            "message_index": 23,
            "timestamp": "2026-04-16T11:23:47.896Z",
            "text": "No, DECISION_MEMORY_DB should be configured also when installed",
            "source_id": expected_source_id,
        }
    ]




def test_upsert_source_uses_explicit_hash_for_inline_session_file(db_path):
    db.initialize_database(db_path)
    session = _session("DecisionMaker", "inline-source")
    explicit_hash = "a" * 64
    session.session_file = inline_session_file(session.source_type, explicit_hash)

    with db.connect(db_path) as conn:
        source_id = db.upsert_source(conn, session, session_file_hash=explicit_hash)
        row = conn.execute("SELECT * FROM sources WHERE source_id = ?", (source_id,)).fetchone()

    assert source_id == db.build_source_id(session.source_type, session.session_id, explicit_hash)
    assert row["session_file"] == session.session_file
    assert row["session_file_hash"] == explicit_hash


def test_ingest_claim_bundle_uses_explicit_hash_for_inline_session_file(db_path):
    db.initialize_database(db_path)
    session = _session("DecisionMaker", "inline-bundle")
    explicit_hash = "b" * 64
    session.session_file = inline_session_file(session.source_type, explicit_hash)
    claim = _claim("inline-claim")
    span = EvidenceSpan("inline-span", "", "assistant", 0, "Use inline sessions.", None)
    bundle = ExtractedClaimBundle(
        claims=[claim],
        spans=[span],
        claim_evidence={"inline-claim": ["inline-span"]},
    )

    with db.connect(db_path) as conn:
        counts = db.ingest_claim_bundle(conn, session, bundle, session_file_hash=explicit_hash)
        source = conn.execute("SELECT * FROM sources").fetchone()
        persisted_span = conn.execute("SELECT * FROM evidence_spans").fetchone()

    expected_source_id = db.build_source_id(session.source_type, session.session_id, explicit_hash)
    assert counts == {"sources": 1, "claims": 1, "spans": 1}
    assert source["source_id"] == expected_source_id
    assert source["session_file"] == session.session_file
    assert source["session_file_hash"] == explicit_hash
    assert persisted_span["source_id"] == expected_source_id

def test_source_persistence_search_and_duplicate_ingest_preserve_row_counts(db_path, memory_extractor):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    bundle = extract_claims(transcript, extractor=memory_extractor)
    with db.connect(db_path) as conn:
        first = db.ingest_claim_bundle(conn, transcript.session, bundle)
        counts_after_first = db.table_counts(conn)
        second = db.ingest_claim_bundle(conn, transcript.session, bundle)
        counts_after_second = db.table_counts(conn)
        results = db.search_claims(conn, "sqlite")
    assert first == second == {"sources": 1, "claims": 1, "spans": 2}
    assert counts_after_first == counts_after_second
    assert results and results[0]["claim_id"]


def test_ingest_claim_bundle_links_multiple_evidence_spans(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    source_id = _source_id_for(transcript)
    claim = _claim("multi-evidence-claim")
    first = EvidenceSpan("span-a", source_id, "assistant", 0, "Use raw_sql for exploratory AI queries.", None)
    second = EvidenceSpan("span-b", source_id, "user", 1, "yes", None)
    bundle = ExtractedClaimBundle(
        claims=[claim],
        spans=[first, second],
        claim_evidence={"multi-evidence-claim": ["span-a", "span-b"]},
    )

    with db.connect(db_path) as conn:
        counts = db.ingest_claim_bundle(conn, transcript.session, bundle)
        links = conn.execute(
            "SELECT span_id FROM claim_evidence WHERE claim_id = ? ORDER BY span_id",
            ("multi-evidence-claim",),
        ).fetchall()

    assert counts == {"sources": 1, "claims": 1, "spans": 2}
    assert [row["span_id"] for row in links] == ["span-a", "span-b"]


def test_ingest_claim_bundle_rejects_extra_mapping_with_unknown_span(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    source_id = _source_id_for(transcript)
    claim = _claim("known-claim")
    span = EvidenceSpan("known-span", source_id, "assistant", 0, "Use raw_sql.", None)
    bundle = ExtractedClaimBundle(
        claims=[claim],
        spans=[span],
        claim_evidence={
            "known-claim": ["known-span"],
            "unknown-claim": ["missing-span"],
        },
    )

    with db.connect(db_path) as conn:
        with pytest.raises(db.ValidationError, match="claim_evidence_references_unknown_span"):
            db.ingest_claim_bundle(conn, transcript.session, bundle)
        assert db.table_counts(conn) == {
            "sources": 0,
            "claims": 0,
            "evidence_spans": 0,
            "claim_evidence": 0,
        }


def test_ingest_claim_bundle_rejects_unknown_claim_mapping_key(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    source_id = _source_id_for(transcript)
    claim = _claim("known-claim")
    span = EvidenceSpan("known-span", source_id, "assistant", 0, "Use raw_sql.", None)
    bundle = ExtractedClaimBundle(
        claims=[claim],
        spans=[span],
        claim_evidence={
            "known-claim": ["known-span"],
            "unknown-claim": ["known-span"],
        },
    )

    with db.connect(db_path) as conn:
        with pytest.raises(db.ValidationError, match="claim_evidence_references_unknown_claim"):
            db.ingest_claim_bundle(conn, transcript.session, bundle)
        assert db.table_counts(conn) == {
            "sources": 0,
            "claims": 0,
            "evidence_spans": 0,
            "claim_evidence": 0,
        }


def test_claim_lifecycle_and_provenance_are_preserved(populated_db):
    with db.connect(populated_db) as conn:
        claim_id = conn.execute("SELECT claim_id FROM claims ORDER BY claim_id LIMIT 1").fetchone()["claim_id"]
        db.update_claim_status(conn, claim_id, "contradicted")
        inspected = db.inspect_claim(conn, claim_id)
    assert inspected["claim"]["status"] == "contradicted"
    assert inspected["evidence"][0]["span_id"]


def _create_v0_database(path):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("CREATE TABLE sources (source_id TEXT PRIMARY KEY, source_type TEXT, session_id TEXT, session_file TEXT, session_file_hash TEXT, cwd TEXT, project_path TEXT, project_name TEXT, git_root TEXT, git_branch TEXT, git_remote TEXT, project_identity_method TEXT, started_at TEXT, ended_at TEXT, raw_metadata_json TEXT)")
    conn.execute("CREATE TABLE claims (claim_id TEXT PRIMARY KEY, source_id TEXT, claim_type TEXT, normalized_statement TEXT, rationale_summary TEXT, status TEXT, confidence REAL, created_at TEXT, last_supported_at TEXT, extractor_metadata_json TEXT)")
    conn.execute("CREATE TABLE evidence_spans (span_id TEXT PRIMARY KEY, source_id TEXT, speaker TEXT, message_index INTEGER, text TEXT, timestamp TEXT, raw_offsets_json TEXT)")
    conn.execute("CREATE TABLE claim_evidence (claim_id TEXT, span_id TEXT, evidence_role TEXT)")
    conn.execute("INSERT INTO sources VALUES ('source-1','claude','s1','tests/fixtures/claude_session_min.jsonl','hash','/tmp/demo','/tmp/demo','demo',NULL,NULL,NULL,'cwd_basename',NULL,NULL,'{}')")
    conn.execute("INSERT INTO claims VALUES ('claim-1','source-1','decision','use sqlite','Use SQLite','active',1.0,NULL,NULL,'{}')")
    conn.execute("INSERT INTO evidence_spans VALUES ('span-1','source-1','user',0,'Use SQLite',NULL,NULL)")
    conn.execute("INSERT INTO claim_evidence VALUES ('claim-1','span-1','support')")
    conn.commit()
    conn.close()


def test_forward_only_upgrade_preserves_row_counts_and_search(db_path):
    _create_v0_database(db_path)
    with db.connect(db_path) as conn:
        assert db.detect_schema_version(conn) == 0
        db.upgrade_database(conn)
        assert db.detect_schema_version(conn) == db.SCHEMA_VERSION == 4
        counts = db.table_counts(conn)
        results = db.search_claims(conn, "sqlite")
    assert counts == {"sources": 1, "claims": 1, "evidence_spans": 1, "claim_evidence": 1}
    assert results[0]["claim_id"] == "claim-1"


def test_rollback_is_unsupported(db_path):
    db.initialize_database(db_path)
    with db.connect(db_path) as conn:
        with pytest.raises(db.RollbackUnsupportedError):
            db.upgrade_database(conn, 0)


def test_schema_v4_preserves_extraction_phases_table(db_path):
    assert db.initialize_database(db_path) == 4
    with db.connect(db_path) as conn:
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='extraction_phases'"
        ).fetchone()
        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }

    assert table is not None
    assert "idx_extraction_phases_unique" in indexes


def test_record_extraction_phase_is_idempotent_including_zero_claims(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    with db.connect(db_path) as conn:
        source_id = db.upsert_source(conn, transcript.session)
        first = db.record_extraction_phase(conn, source_id, phase, claim_count=0)
        second = db.record_extraction_phase(conn, source_id, phase, claim_count=0)
        rows = conn.execute("SELECT * FROM extraction_phases").fetchall()

    assert first == second == phase.phase_window_id(source_id)
    assert len(rows) == 1
    assert rows[0]["phase"] == "design"
    assert rows[0]["phase_start_index"] == 0
    assert rows[0]["phase_end_index"] == 3
    assert rows[0]["claim_count"] == 0


def test_ingest_claim_bundle_records_phase_window_with_zero_claims(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    with db.connect(db_path) as conn:
        counts = db.ingest_claim_bundle(
            conn,
            transcript.session,
            ExtractedClaimBundle([], [], {}),
            phase_window=phase,
        )
        rows = conn.execute("SELECT * FROM extraction_phases").fetchall()

    assert counts == {"sources": 1, "claims": 0, "spans": 0}
    assert len(rows) == 1
    assert rows[0]["phase_window_id"] == phase.phase_window_id(rows[0]["source_id"])
    assert rows[0]["phase"] == "design"
    assert rows[0]["claim_count"] == 0


def test_extraction_phase_lookup_detects_existing_window(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    with db.connect(db_path) as conn:
        source_id = db.upsert_source(conn, transcript.session)
        assert not db.extraction_phase_exists(conn, source_id, phase)
        db.record_extraction_phase(conn, source_id, phase, claim_count=1)
        assert db.extraction_phase_exists(conn, source_id, phase)
