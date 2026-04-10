from decision_memory.extract.claims import extract_claims
from decision_memory.ingest import parse_claude_session


def _write_claude_fixture(path, messages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, text in enumerate(messages):
        rows.append(
            '{"type":"user","message":{"role":"user","content":"%s"},"timestamp":"2026-04-09T07:28:%02d.000Z","cwd":"/tmp/demo","sessionId":"s1"}'
            % (text, 10 + index)
        )
    path.write_text("\n".join(rows))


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


def test_extract_claims_skips_non_declarative_user_questions(tmp_path):
    fixture = tmp_path / "questions.jsonl"
    _write_claude_fixture(
        fixture,
        [
            "Which storage should we use for v1?",
            "I prefer SQLite for local tools.",
        ],
    )

    transcript = parse_claude_session(fixture)
    claims, _spans = extract_claims(transcript)
    statements = {claim.normalized_statement for claim in claims}

    assert "which storage should we use for v1" not in statements
    assert statements == {"i prefer sqlite for local tools"}


def test_extract_claims_uses_content_identity_for_span_ids(tmp_path):
    content = (
        '{"type":"user","message":{"role":"user","content":"I prefer SQLite for local tools."},'
        '"timestamp":"2026-04-09T07:28:10.000Z","cwd":"/tmp/demo","sessionId":"s1"}'
    )
    first = tmp_path / "one.jsonl"
    second = tmp_path / "nested" / "two.jsonl"
    second.parent.mkdir()
    first.write_text(content)
    second.write_text(content)

    _claims_a, spans_a = extract_claims(parse_claude_session(first))
    _claims_b, spans_b = extract_claims(parse_claude_session(second))

    assert [span.source_id for span in spans_a] == [span.source_id for span in spans_b]
    assert [span.span_id for span in spans_a] == [span.span_id for span in spans_b]


def test_extract_claims_redacts_common_sensitive_values(tmp_path):
    fixture = tmp_path / "secrets.jsonl"
    _write_claude_fixture(
        fixture,
        ["I prefer token=super-secret-value and contact frank@example.com for local tests."],
    )

    claims, spans = extract_claims(parse_claude_session(fixture))

    assert "super-secret-value" not in spans[0].text
    assert "frank@example.com" not in spans[0].text
    assert "token=[REDACTED]" in spans[0].text
    assert "[REDACTED_EMAIL]" in spans[0].text
    assert "super secret value" not in claims[0].normalized_statement
