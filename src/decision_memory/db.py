from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Protocol

from .models import EvidenceSpan, ExtractedClaim, ExtractedClaimBundle, SessionRecord

CURRENT_SCHEMA_VERSION = 4
SCHEMA_VERSION = CURRENT_SCHEMA_VERSION
ALLOWED_STATUSES = {"active", "superseded", "contradicted", "retracted"}
ALLOWED_TRANSITIONS = {
    "active": {"superseded", "contradicted", "retracted"},
    "superseded": set(),
    "contradicted": set(),
    "retracted": set(),
}


class SchemaError(RuntimeError):
    pass


class ValidationError(ValueError):
    code = "invalid_input"


class MissingEvidenceError(ValueError):
    code = "missing_evidence"


class RollbackUnsupportedError(ValueError):
    code = "rollback_unsupported"


class PhaseWindowLike(Protocol):
    phase: str
    phase_start_index: int
    phase_end_index: int

    def phase_window_id(self, source_id: str) -> str: ...


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _create_v1_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            session_id TEXT NOT NULL,
            session_file TEXT NOT NULL,
            session_file_hash TEXT NOT NULL,
            cwd TEXT NOT NULL,
            project_path TEXT NOT NULL,
            project_name TEXT NOT NULL,
            git_root TEXT,
            git_branch TEXT,
            git_remote TEXT,
            project_identity_method TEXT NOT NULL,
            started_at TEXT,
            ended_at TEXT,
            raw_metadata_json TEXT,
            UNIQUE(source_type, session_id, session_file_hash)
        );
        CREATE TABLE IF NOT EXISTS claims (
            claim_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            claim_type TEXT NOT NULL,
            normalized_statement TEXT NOT NULL,
            rationale_summary TEXT,
            status TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT,
            last_supported_at TEXT,
            extractor_metadata_json TEXT,
            FOREIGN KEY(source_id) REFERENCES sources(source_id)
        );
        CREATE TABLE IF NOT EXISTS evidence_spans (
            span_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            speaker TEXT NOT NULL,
            message_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            timestamp TEXT,
            raw_offsets_json TEXT,
            FOREIGN KEY(source_id) REFERENCES sources(source_id)
        );
        CREATE TABLE IF NOT EXISTS claim_evidence (
            claim_id TEXT NOT NULL,
            span_id TEXT NOT NULL,
            evidence_role TEXT NOT NULL,
            PRIMARY KEY (claim_id, span_id, evidence_role),
            FOREIGN KEY(claim_id) REFERENCES claims(claim_id),
            FOREIGN KEY(span_id) REFERENCES evidence_spans(span_id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_sources_unique ON sources(source_type, session_id, session_file_hash);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_claims_unique ON claims(claim_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_spans_unique ON evidence_spans(span_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_claim_evidence_unique ON claim_evidence(claim_id, span_id, evidence_role);
        """
    )


def _migrate_to_v2(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
            claim_id UNINDEXED,
            normalized_statement,
            rationale_summary
        )
        """
    )
    conn.execute("DELETE FROM claims_fts")
    conn.execute(
        """
        INSERT INTO claims_fts(claim_id, normalized_statement, rationale_summary)
        SELECT claim_id, normalized_statement, COALESCE(rationale_summary, '')
        FROM claims
        """
    )


def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS extraction_phases (
            phase_window_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            phase_start_index INTEGER NOT NULL,
            phase_end_index INTEGER NOT NULL,
            extracted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            claim_count INTEGER NOT NULL,
            FOREIGN KEY(source_id) REFERENCES sources(source_id)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_extraction_phases_unique
        ON extraction_phases(source_id, phase, phase_start_index, phase_end_index);
        """
    )


def _migrate_to_v4(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sources_project_name ON sources(project_name)")


def _get_schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    if not row:
        return 0
    return int(row["value"])


def _set_schema_version(conn: sqlite3.Connection, version: int) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES('schema_version', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(version),),
    )


def init_db(db_path: str | Path) -> int:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        _create_v1_schema(conn)
        version = _get_schema_version(conn)
        if version > CURRENT_SCHEMA_VERSION:
            raise SchemaError("unsupported_future_schema")
        if version < 1:
            _set_schema_version(conn, 1)
            version = 1
        if version < 2:
            _migrate_to_v2(conn)
            _set_schema_version(conn, 2)
            version = 2
        if version < 3:
            _migrate_to_v3(conn)
            _set_schema_version(conn, 3)
            version = 3
        if version < 4:
            _migrate_to_v4(conn)
            _set_schema_version(conn, 4)
            version = 4
        conn.commit()
        return version


def initialize_database(db_path: str | Path, target_version: int | None = None) -> int:
    if target_version is None:
        target_version = CURRENT_SCHEMA_VERSION
    if target_version < CURRENT_SCHEMA_VERSION:
        raise RollbackUnsupportedError("database rollbacks are unsupported")
    if target_version > CURRENT_SCHEMA_VERSION:
        raise ValidationError(f"unsupported schema version {target_version}")
    return init_db(db_path)


def upgrade_database(conn: sqlite3.Connection, target_version: int | None = None) -> int:
    current = detect_schema_version(conn)
    requested = CURRENT_SCHEMA_VERSION if target_version is None else target_version
    if requested < current:
        raise RollbackUnsupportedError("database rollbacks are unsupported")
    if requested > CURRENT_SCHEMA_VERSION:
        raise ValidationError(f"unsupported schema version {requested}")
    _create_v1_schema(conn)
    if current < 1:
        _set_schema_version(conn, 1)
        current = 1
    if current < 2:
        _migrate_to_v2(conn)
        _set_schema_version(conn, 2)
        current = 2
    if current < 3:
        _migrate_to_v3(conn)
        _set_schema_version(conn, 3)
        current = 3
    if current < 4:
        _migrate_to_v4(conn)
        _set_schema_version(conn, 4)
        current = 4
    conn.commit()
    return current


def detect_schema_version(conn: sqlite3.Connection) -> int:
    try:
        return _get_schema_version(conn)
    except sqlite3.OperationalError:
        return 0


def _hash_session_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def session_file_hash(path: str | Path) -> str:
    return _hash_session_file(path)


def build_source_id(source_type: str, session_id: str, file_hash: str) -> str:
    return hashlib.sha1(f"{source_type}:{session_id}:{file_hash}".encode("utf-8")).hexdigest()


def source_id_for_session(session: SessionRecord, file_hash: str | None = None) -> str:
    if file_hash is None:
        file_hash = session_file_hash(session.session_file)
    return build_source_id(
        session.source_type,
        session.session_id,
        file_hash,
    )


def extraction_phase_exists(conn: sqlite3.Connection, source_id: str, phase: PhaseWindowLike) -> bool:
    row = conn.execute(
        """
        SELECT 1 FROM extraction_phases
        WHERE source_id = ? AND phase = ? AND phase_start_index = ? AND phase_end_index = ?
        """,
        (source_id, phase.phase, phase.phase_start_index, phase.phase_end_index),
    ).fetchone()
    return row is not None


def extraction_phase_exists_for_session(
    conn: sqlite3.Connection,
    session: SessionRecord,
    phase: PhaseWindowLike,
) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM extraction_phases
        JOIN sources ON sources.source_id = extraction_phases.source_id
        WHERE sources.source_type = ?
          AND sources.session_id = ?
          AND sources.project_path = ?
          AND sources.project_name = ?
          AND extraction_phases.phase = ?
          AND extraction_phases.phase_start_index = ?
          AND extraction_phases.phase_end_index <= ?
        LIMIT 1
        """,
        (
            session.source_type,
            session.session_id,
            session.identity.project_path,
            session.identity.project_name,
            phase.phase,
            phase.phase_start_index,
            phase.phase_end_index,
        ),
    ).fetchone()
    return row is not None


def record_extraction_phase(
    conn: sqlite3.Connection,
    source_id: str,
    phase: PhaseWindowLike,
    claim_count: int,
) -> str:
    phase_window_id = phase.phase_window_id(source_id)
    conn.execute(
        """
        INSERT OR IGNORE INTO extraction_phases(
            phase_window_id, source_id, phase, phase_start_index, phase_end_index, claim_count
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            phase_window_id,
            source_id,
            phase.phase,
            phase.phase_start_index,
            phase.phase_end_index,
            claim_count,
        ),
    )
    return phase_window_id


def upsert_source(
    conn: sqlite3.Connection,
    session: SessionRecord,
    session_file_hash: str | None = None,
) -> str:
    file_hash = (
        session_file_hash
        if session_file_hash is not None
        else _hash_session_file(session.session_file)
    )
    source_id = source_id_for_session(session, file_hash)
    raw_metadata = {
        "cwd": session.cwd,
        "project_name": session.identity.project_name,
        "project_path": session.identity.project_path,
        "git_root": session.identity.git_root,
        "git_branch": session.identity.git_branch,
    }
    conn.execute(
        """
        INSERT OR IGNORE INTO sources(
            source_id, source_type, session_id, session_file, session_file_hash,
            cwd, project_path, project_name, git_root, git_branch, git_remote,
            project_identity_method, started_at, ended_at, raw_metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_id, session.source_type, session.session_id, session.session_file, file_hash,
            session.cwd, session.identity.project_path, session.identity.project_name,
            session.identity.git_root, session.identity.git_branch, session.identity.git_remote,
            session.identity.project_identity_method, session.started_at, session.ended_at,
            json.dumps(raw_metadata, sort_keys=True),
        ),
    )
    return source_id


def upsert_span(conn: sqlite3.Connection, span: EvidenceSpan) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO evidence_spans(span_id, source_id, speaker, message_index, text, timestamp, raw_offsets_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (span.span_id, span.source_id, span.speaker, span.message_index, span.text, span.timestamp, span.raw_offsets_json),
    )


def upsert_claim(conn: sqlite3.Connection, claim: ExtractedClaim, source_id: str) -> None:
    existing = conn.execute("SELECT normalized_statement, claim_type, source_id FROM claims WHERE claim_id = ?", (claim.claim_id,)).fetchone()
    if existing is not None:
        same_payload = existing["normalized_statement"] == claim.normalized_statement and existing["claim_type"] == claim.claim_type and existing["source_id"] == source_id
        if not same_payload:
            raise ValidationError("claim_payload_drift")
    else:
        conn.execute(
            "INSERT INTO claims(claim_id, source_id, claim_type, normalized_statement, rationale_summary, status, confidence, created_at, last_supported_at, extractor_metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (claim.claim_id, source_id, claim.claim_type, claim.normalized_statement, claim.rationale_summary, claim.status, claim.confidence, claim.created_at, claim.last_supported_at, claim.extractor_metadata_json),
        )
    conn.execute("DELETE FROM claims_fts WHERE claim_id = ?", (claim.claim_id,))
    conn.execute("INSERT INTO claims_fts(claim_id, normalized_statement, rationale_summary) VALUES (?, ?, ?)", (claim.claim_id, claim.normalized_statement, claim.rationale_summary))


def persist_claim(conn: sqlite3.Connection, claim: ExtractedClaim, source_id: str) -> None:
    upsert_claim(conn, claim, source_id)


def persist_span(conn: sqlite3.Connection, span: EvidenceSpan) -> None:
    upsert_span(conn, span)


def link_claim_evidence(conn: sqlite3.Connection, claim_id: str, span_id: str, evidence_role: str = "support") -> None:
    conn.execute("INSERT OR IGNORE INTO claim_evidence(claim_id, span_id, evidence_role) VALUES (?, ?, ?)", (claim_id, span_id, evidence_role))


def search_claims(conn: sqlite3.Connection, query: str, limit: int = 20, project: str | None = None) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValidationError("query must not be empty")
    try:
        rows = conn.execute(
            """
            SELECT c.claim_id, c.claim_type, c.normalized_statement, c.rationale_summary,
                   c.status, c.confidence, s.project_name
            FROM claims_fts f
            JOIN claims c ON c.claim_id = f.claim_id
            JOIN sources s ON s.source_id = c.source_id
            WHERE claims_fts MATCH ?
              AND (? IS NULL OR s.project_name = ?)
            ORDER BY c.claim_id ASC
            LIMIT ?
            """,
            (query, project, project, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = conn.execute(
            """
            SELECT c.claim_id, c.claim_type, c.normalized_statement, c.rationale_summary,
                   c.status, c.confidence, s.project_name
            FROM claims c
            JOIN sources s ON s.source_id = c.source_id
            WHERE lower(c.normalized_statement) LIKE ?
              AND (? IS NULL OR s.project_name = ?)
            ORDER BY c.claim_id ASC
            LIMIT ?
            """,
            (f"%{query.lower()}%", project, project, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def get_claim(conn: sqlite3.Connection, claim_id: str) -> dict | None:
    claim = conn.execute("SELECT claim_id, claim_type, normalized_statement, rationale_summary, status, confidence, created_at, last_supported_at FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
    if claim is None:
        return None
    refs = conn.execute(
        "SELECT ce.claim_id, ce.span_id, ce.evidence_role, es.text FROM claim_evidence ce JOIN evidence_spans es ON es.span_id = ce.span_id WHERE ce.claim_id = ? ORDER BY ce.claim_id ASC, ce.span_id ASC",
        (claim_id,),
    ).fetchall()
    payload = dict(claim)
    payload["evidence"] = [dict(row) for row in refs]
    return payload


def inspect_claim(conn: sqlite3.Connection, claim_id: str) -> dict:
    payload = get_claim(conn, claim_id)
    if payload is None:
        raise MissingEvidenceError(f"claim not found: {claim_id}")
    evidence = payload.pop("evidence", [])
    if not evidence:
        raise MissingEvidenceError(f"claim {claim_id} has no evidence")
    return {"claim": payload, "evidence": evidence}


def load_candidate_claims(conn: sqlite3.Connection, terms: list[str]) -> list[dict]:
    if terms:
        query = " OR ".join(sorted(set(terms)))
        rows = search_claims(conn, query, limit=200)
        claim_ids = [r["claim_id"] for r in rows]
    else:
        claim_ids = [row["claim_id"] for row in conn.execute("SELECT claim_id FROM claims ORDER BY claim_id ASC").fetchall()]
    candidates: list[dict] = []
    for claim_id in claim_ids:
        row = conn.execute(
            """
            SELECT c.claim_id, c.claim_type, c.normalized_statement, c.rationale_summary,
                   c.status, c.confidence, c.source_id, c.created_at, c.last_supported_at,
                   s.project_name
            FROM claims c
            JOIN sources s ON s.source_id = c.source_id
            WHERE c.claim_id = ?
            """,
            (claim_id,),
        ).fetchone()
        if row is None:
            continue
        reference_refs = conn.execute(
            """
            SELECT claim_id, span_id, evidence_role
            FROM claim_evidence
            WHERE claim_id = ?
            ORDER BY span_id ASC
            """,
            (claim_id,),
        ).fetchall()
        refs = conn.execute(
            """
            SELECT ce.claim_id, ce.span_id, ce.evidence_role,
                   es.speaker, es.message_index, es.timestamp, es.text, es.source_id
            FROM claim_evidence ce
            JOIN evidence_spans es ON es.span_id = ce.span_id
            WHERE ce.claim_id = ?
            ORDER BY es.source_id ASC, es.message_index ASC, es.span_id ASC, ce.evidence_role ASC
            """,
            (claim_id,),
        ).fetchall()
        candidates.append({
            "claim_id": row["claim_id"],
            "claim_type": row["claim_type"],
            "normalized_statement": row["normalized_statement"],
            "rationale_summary": row["rationale_summary"],
            "status": row["status"],
            "confidence": row["confidence"],
            "source_id": row["source_id"],
            "project_name": row["project_name"],
            "created_at": row["created_at"],
            "last_supported_at": row["last_supported_at"],
            "evidence_references": [
                {"claim_id": ref["claim_id"], "span_id": ref["span_id"], "evidence_role": ref["evidence_role"]}
                for ref in reference_refs
            ],
            "evidence": [dict(ref) for ref in refs],
        })
    return candidates


def fetch_claims_for_resolution(conn: sqlite3.Connection) -> list[dict]:
    return load_candidate_claims(conn, [])


def update_claim_status(conn: sqlite3.Connection, claim_id: str, status: str) -> None:
    if status not in ALLOWED_STATUSES:
        raise ValidationError("invalid_claim_status")
    row = conn.execute("SELECT status FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
    if row is None:
        raise MissingEvidenceError(f"claim not found: {claim_id}")
    current = row["status"]
    if status != current and status not in ALLOWED_TRANSITIONS.get(current, set()):
        raise ValidationError("invalid_claim_status_transition")
    conn.execute("UPDATE claims SET status = ? WHERE claim_id = ?", (status, claim_id))


def table_count(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
    return int(row["n"])


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        "sources": table_count(conn, "sources"),
        "claims": table_count(conn, "claims"),
        "evidence_spans": table_count(conn, "evidence_spans"),
        "claim_evidence": table_count(conn, "claim_evidence"),
    }


def ingest_claim_bundle(
    conn: sqlite3.Connection,
    session: SessionRecord,
    bundle: ExtractedClaimBundle,
    phase_window: PhaseWindowLike | None = None,
    session_file_hash: str | None = None,
) -> dict[str, int]:
    claim_ids = {claim.claim_id for claim in bundle.claims}
    span_ids = {span.span_id for span in bundle.spans}
    for evidence_span_ids in bundle.claim_evidence.values():
        for span_id in evidence_span_ids:
            if span_id not in span_ids:
                raise ValidationError("claim_evidence_references_unknown_span")
    for claim_id in bundle.claim_evidence:
        if claim_id not in claim_ids:
            raise ValidationError("claim_evidence_references_unknown_claim")

    source_id = upsert_source(conn, session, session_file_hash=session_file_hash)
    for span in bundle.spans:
        upsert_span(conn, EvidenceSpan(span.span_id, source_id, span.speaker, span.message_index, span.text, span.timestamp, span.raw_offsets_json))
    for claim in bundle.claims:
        upsert_claim(conn, claim, source_id)
        for span_id in bundle.claim_evidence.get(claim.claim_id, []):
            link_claim_evidence(conn, claim.claim_id, span_id)
    if phase_window is not None:
        record_extraction_phase(conn, source_id, phase_window, claim_count=len(bundle.claims))
    conn.commit()
    return {"sources": 1, "claims": len(bundle.claims), "spans": len(bundle.spans)}


def ingest_claims(conn: sqlite3.Connection, session: SessionRecord, claims: Iterable[ExtractedClaim], spans: Iterable[EvidenceSpan]) -> dict[str, int]:
    claim_list = list(claims)
    span_list = list(spans)
    claim_evidence = {
        claim.claim_id: [span.span_id]
        for claim, span in zip(claim_list, span_list, strict=False)
    }
    return ingest_claim_bundle(conn, session, ExtractedClaimBundle(claim_list, span_list, claim_evidence))
