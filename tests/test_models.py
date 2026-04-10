from decision_memory.models import EvidenceSpan, ProjectIdentity, QueryOption, SessionRecord


def test_core_models_hold_identity_and_query_fields():
    identity = ProjectIdentity(
        project_name="GrowattNLSupportAssistAI",
        project_path="/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI",
        git_root="/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI",
        git_branch="main",
        git_remote=None,
        project_identity_method="git_repo_name",
    )
    session = SessionRecord(
        source_type="claude",
        session_id="session-1",
        session_file="/tmp/session.jsonl",
        cwd=identity.project_path,
        identity=identity,
        started_at="2026-04-10T09:00:00Z",
        ended_at=None,
    )
    option = QueryOption(option_id="a", label="SQLite + structured claims", features=["sqlite", "structured_claims"])
    span = EvidenceSpan(span_id="span-1", source_id="source-1", speaker="user", message_index=0, text="Use SQLite.", timestamp="2026-04-10T09:01:00Z")
    assert session.identity.project_name == "GrowattNLSupportAssistAI"
    assert option.features == ["sqlite", "structured_claims"]
    assert span.speaker == "user"
