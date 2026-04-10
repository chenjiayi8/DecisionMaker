from __future__ import annotations

import sqlite3

import pytest

from decision_memory import db
from decision_memory.extract.claims import extract_claims
from decision_memory.ingest import parse_claude_session


def test_schema_creation_and_unique_indexes(db_path):
    db.initialize_database(db_path)
    with db.connect(db_path) as conn:
        indexes = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {"idx_sources_unique", "idx_claims_unique", "idx_spans_unique", "idx_claim_evidence_unique"} <= indexes
        assert db.detect_schema_version(conn) == db.SCHEMA_VERSION


def test_source_persistence_search_and_duplicate_ingest_preserve_row_counts(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    claims, spans = extract_claims(transcript)
    with db.connect(db_path) as conn:
        first = db.ingest_claims(conn, transcript.session, claims, spans)
        counts_after_first = db.table_counts(conn)
        second = db.ingest_claims(conn, transcript.session, claims, spans)
        counts_after_second = db.table_counts(conn)
        results = db.search_claims(conn, "sqlite")
    assert first == second == {"sources": 1, "claims": 3, "spans": 3}
    assert counts_after_first == counts_after_second
    assert results and results[0]["claim_id"]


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
        counts = db.table_counts(conn)
        results = db.search_claims(conn, "sqlite")
    assert counts == {"sources": 1, "claims": 1, "evidence_spans": 1, "claim_evidence": 1}
    assert results[0]["claim_id"] == "claim-1"


def test_rollback_is_unsupported(db_path):
    db.initialize_database(db_path)
    with db.connect(db_path) as conn:
        with pytest.raises(db.RollbackUnsupportedError):
            db.upgrade_database(conn, 0)
