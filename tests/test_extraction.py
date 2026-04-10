from decision_memory.extract.claims import extract_claims
from decision_memory.ingest import parse_claude_session


def test_authority_rules_require_user_statement_or_explicit_acceptance():
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    claims, _spans = extract_claims(transcript)
    normalized = {claim.normalized_statement: claim for claim in claims}
    assert "i prefer precision over recall for extracted memory" in normalized
    assert "we should use sqlite as the system of record" in normalized
    assert normalized["we should use sqlite as the system of record"].subject == "accepted_assistant_proposal"


def test_extract_claims_handles_capitalized_prefer_and_use(tmp_path):
    fixture = tmp_path / "casey.jsonl"
    fixture.write_text(
        "\n".join(
            [
                '{"type":"user","message":{"role":"user","content":"Prefer SQLite for local tools."},"timestamp":"2026-04-09T07:28:10.819Z","cwd":"/tmp/demo","sessionId":"s1"}',
                '{"type":"assistant","message":{"role":"assistant","content":"Use SQLite as the system of record."},"timestamp":"2026-04-09T07:28:20.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
                '{"type":"user","message":{"role":"user","content":"Yes, that works."},"timestamp":"2026-04-09T07:28:30.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
            ]
        )
    )

    transcript = parse_claude_session(fixture)
    claims, _spans = extract_claims(transcript)
    by_statement = {claim.normalized_statement: claim for claim in claims}

    assert by_statement["prefer sqlite for local tools"].object == "SQLite for local tools"
    assert by_statement["use sqlite as the system of record"].object == "SQLite as the system of record"
