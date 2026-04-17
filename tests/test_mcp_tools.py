from __future__ import annotations

import pytest

from decision_memory import db
from decision_memory.mcp_server import (
    tool_delegate_query,
    tool_explain_choice,
    tool_inspect_claim,
    tool_search_claims,
)


def test_mcp_handlers_return_stable_fields(populated_db, options_json):
    search = tool_search_claims(str(populated_db), "sqlite")
    assert set(search.keys()) == {"claims"}
    inspect = tool_inspect_claim(str(populated_db), search["claims"][0]["claim_id"])
    assert set(inspect.keys()) == {"claim", "evidence"}
    delegate = tool_delegate_query(str(populated_db), "Which storage should we use?", options_json)
    assert set(delegate.keys()) == {"rewrite", "recommendation"}
    explain = tool_explain_choice(str(populated_db), "Which storage should we use?", options_json)
    assert set(explain.keys()) == {"choice", "confidence", "reason", "evidence_references"}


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



def test_create_server_uses_fastmcp(populated_db):
    from decision_memory.mcp_server import create_server
    app = create_server(str(populated_db))
    assert app is not None
    assert app.name == "Decision Memory MCP"
