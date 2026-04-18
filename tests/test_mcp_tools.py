from __future__ import annotations

import pytest

from decision_memory import db
from decision_memory.mcp_server import (
    tool_delegate_query,
    tool_explain_choice,
    tool_ingest,
    tool_inspect_claim,
    tool_search_claims,
)
from decision_memory.models import (
    EvidenceSpan,
    ExtractedClaim,
    ExtractedClaimBundle,
    ProjectIdentity,
    SessionRecord,
)


def _session_record() -> SessionRecord:
    return SessionRecord(
        source_type="codex",
        session_id="mcp-resolution-session",
        session_file="tests/fixtures/mcp_resolution.jsonl",
        cwd="/tmp/DecisionMaker",
        identity=ProjectIdentity(
            project_name="DecisionMaker",
            project_path="/tmp/DecisionMaker",
            git_root="/tmp/DecisionMaker",
            git_branch="feature/test",
            git_remote=None,
            project_identity_method="test",
        ),
        started_at="2026-04-16T10:00:00.000Z",
        ended_at=None,
    )


def _claim(
    claim_id: str,
    claim_type: str,
    statement: str,
    timestamp: str,
) -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_type=claim_type,
        subject="decision-memory",
        predicate="configuration",
        object=statement,
        normalized_statement=statement,
        rationale_summary=statement,
        status="active",
        confidence=0.97,
        created_at=timestamp,
        last_supported_at=timestamp,
        extractor_metadata_json='{"extractor":"test"}',
    )


def _db_config_options_json() -> str:
    return (
        '[{"option_id":"a","label":"Runtime env only",'
        '"features":["Require DECISION_MEMORY_DB only in MCP client runtime env"]},'
        '{"option_id":"b","label":"Installed local config",'
        '"features":["Configure DECISION_MEMORY_DB during installation setup-local",'
        '"Let MCP runtime read shared local config"]}]'
    )


def test_mcp_handlers_return_stable_fields(populated_db, options_json):
    search = tool_search_claims(str(populated_db), "sqlite")
    assert set(search.keys()) == {"claims"}
    inspect = tool_inspect_claim(str(populated_db), search["claims"][0]["claim_id"])
    assert set(inspect.keys()) == {"claim", "evidence"}
    delegate = tool_delegate_query(str(populated_db), "Which storage should we use?", options_json)
    assert set(delegate.keys()) == {"rewrite", "recommendation"}
    explain = tool_explain_choice(str(populated_db), "Which storage should we use?", options_json)
    assert set(explain.keys()) == {
        "choice",
        "confidence",
        "reason",
        "explanation",
        "evidence_references",
        "evidence_total",
        "evidence_truncated",
    }


def test_mcp_search_claims_accepts_project_filter(populated_db):
    search = tool_search_claims(str(populated_db), "sqlite", project="DecisionMaker")

    assert set(search.keys()) == {"claims"}
    for claim in search["claims"]:
        assert claim["project_name"] == "DecisionMaker"


def test_mcp_handlers_surface_deterministic_error_codes(populated_db, options_json):
    with pytest.raises(db.MissingEvidenceError) as missing:
        tool_inspect_claim(str(populated_db), "missing")
    assert missing.value.code == "missing_evidence"
    with pytest.raises(db.ValidationError) as invalid:
        tool_delegate_query(str(populated_db), "", options_json)
    assert invalid.value.code == "invalid_input"


def test_mcp_ingest_tool_returns_compact_single_session_fields(db_path, memory_extractor):
    result = tool_ingest(
        str(db_path),
        filepath="tests/fixtures/codex_session_min.jsonl",
        extractor=memory_extractor,
    )

    assert set(result.keys()) == {
        "sources",
        "claims",
        "spans",
        "issue_count",
        "issues_omitted",
        "log_path",
        "source_type",
        "session_id",
        "session_file",
        "phase",
        "skipped",
    }
    assert result["source_type"] == "codex"
    assert result["claims"] == 1
    assert result["issue_count"] == 0
    assert result["phase"] == "design"
    assert result["skipped"] is False


def test_mcp_ingest_tool_surfaces_validation_errors(db_path, memory_extractor):
    with pytest.raises(db.ValidationError) as invalid:
        tool_ingest(
            str(db_path),
            filepath="tests/fixtures/codex_session_min.jsonl",
            content="{}",
            extractor=memory_extractor,
        )

    assert invalid.value.code == "invalid_input"
    assert "exactly one of filepath or content is required" in str(invalid.value)


def test_mcp_delegate_and_explain_respect_later_user_refusal_override(db_path):
    db.initialize_database(db_path)
    session = _session_record()
    session_file = db_path.parent / "mcp_resolution.jsonl"
    session_file.write_text("{}\n", encoding="utf-8")
    session.session_file = str(session_file)
    claims = [
        _claim(
            "claim-runtime-original",
            "decision",
            "the design proposed decision memory db only in mcp runtime configuration",
            "2026-04-16T11:05:10.198Z",
        ),
        _claim(
            "claim-runtime-refused",
            "refusal",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            "2026-04-16T11:23:47.896Z",
        ),
        _claim(
            "claim-install-decision",
            "decision",
            "the user wants decision memory db to be configured during installation as well not only at mcp runtime",
            "2026-04-16T11:23:47.896Z",
        ),
        _claim(
            "claim-installed-env",
            "decision",
            "use a env file under the app owned installed local folder as the production configuration source",
            "2026-04-16T12:00:48.806Z",
        ),
    ]
    spans = [
        EvidenceSpan(
            "span-runtime-original",
            "",
            "assistant",
            16,
            "The MCP server can require DECISION_MEMORY_DB in runtime env.",
            "2026-04-16T11:05:10.198Z",
        ),
        EvidenceSpan(
            "span-runtime-refused",
            "",
            "user",
            23,
            "No, DECISION_MEMORY_DB should be configured also when installed",
            "2026-04-16T11:23:47.896Z",
        ),
        EvidenceSpan(
            "span-install-decision",
            "",
            "user",
            23,
            "No, DECISION_MEMORY_DB should be configured also when installed",
            "2026-04-16T11:23:47.896Z",
        ),
        EvidenceSpan(
            "span-installed-env",
            "",
            "user",
            27,
            "use .env under installed folder",
            "2026-04-16T12:00:48.806Z",
        ),
    ]
    bundle = ExtractedClaimBundle(
        claims=claims,
        spans=spans,
        claim_evidence={
            "claim-runtime-original": ["span-runtime-original"],
            "claim-runtime-refused": ["span-runtime-refused"],
            "claim-install-decision": ["span-install-decision"],
            "claim-installed-env": ["span-installed-env"],
        },
    )
    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(conn, session, bundle)

    delegate = tool_delegate_query(
        str(db_path),
        "Which local production configuration direction should DecisionMemory prefer?",
        _db_config_options_json(),
    )
    explain = tool_explain_choice(
        str(db_path),
        "Which local production configuration direction should DecisionMemory prefer?",
        _db_config_options_json(),
    )

    assert delegate["recommendation"]["choice"] == "b"
    assert explain["choice"] == "b"
    assert "installed local config" in explain["explanation"].lower()
    assert "vetoed" in explain["explanation"].lower()
    assert explain["evidence_total"] >= len(explain["evidence_references"])
    assert isinstance(explain["evidence_total"], int)
    assert isinstance(explain["evidence_truncated"], bool)
    considered = {
        item["option_id"]: item for item in delegate["recommendation"]["considered_options"]
    }
    assert considered["a"]["vetoed"] is True
    assert considered["a"]["veto_reason"] == "later_user_refusal"
    assert considered["a"]["veto_evidence_references"] == [
        {
            "claim_id": "claim-runtime-refused",
            "span_id": "span-runtime-refused",
            "evidence_role": "oppose",
        }
    ]


def test_mcp_delegate_and_explain_return_compact_evidence(db_path):
    db.initialize_database(db_path)
    session = _session_record()
    session_file = db_path.parent / "mcp_compact_resolution.jsonl"
    session_file.write_text("{}\n", encoding="utf-8")
    session.session_file = str(session_file)
    claims = [
        _claim(
            f"claim-sqlite-{index}",
            "decision",
            f"the user prefers sqlite local storage evidence item {index}",
            f"2026-04-16T00:00:{index:02d}.000Z",
        )
        for index in range(8)
    ]
    spans = [
        EvidenceSpan(
            f"span-sqlite-{index}",
            "",
            "user",
            index,
            f"sqlite local evidence item {index}",
            f"2026-04-16T00:00:{index:02d}.000Z",
        )
        for index in range(8)
    ]
    bundle = ExtractedClaimBundle(
        claims=claims,
        spans=spans,
        claim_evidence={
            f"claim-sqlite-{index}": [f"span-sqlite-{index}"] for index in range(8)
        },
    )
    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(conn, session, bundle)

    options_json = '[{"option_id":"a","label":"SQLite Local","features":["sqlite","local"]}]'
    delegate = tool_delegate_query(str(db_path), "Which sqlite local storage should we use?", options_json)
    explain = tool_explain_choice(str(db_path), "Which sqlite local storage should we use?", options_json)

    recommendation = delegate["recommendation"]
    assert recommendation["choice"] == "a"
    assert len(recommendation["evidence_references"]) == 5
    assert recommendation["evidence_total"] == 8
    assert recommendation["evidence_truncated"] is True
    assert len(explain["evidence_references"]) == 5
    assert explain["evidence_total"] == 8
    assert explain["evidence_truncated"] is True


def test_create_server_uses_fastmcp(populated_db):
    from decision_memory.mcp_server import create_server

    app = create_server(str(populated_db))
    assert app is not None
    assert app.name == "Decision Memory MCP"
