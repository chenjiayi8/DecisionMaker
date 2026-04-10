from pathlib import Path

from decision_memory.ingest import parse_claude_session, parse_codex_session


def test_claude_and_codex_sessions_normalize_into_one_transcript_shape():
    claude = parse_claude_session(Path("tests/fixtures/claude_session_min.jsonl"))
    codex = parse_codex_session(Path("tests/fixtures/codex_session_min.jsonl"))
    assert [message.speaker for message in claude.messages] == ["user", "assistant", "user"]
    assert [message.speaker for message in codex.messages] == ["user", "assistant", "user"]
    assert claude.messages[1].text == "We should use SQLite as the system of record."
    assert codex.messages[1].text == "We should use SQLite as the system of record."


def test_malformed_rows_and_unknown_events_are_recorded_without_aborting(tmp_path: Path):
    path = tmp_path / "claude_bad.jsonl"
    path.write_text("\n".join([
        '{"type":"user","message":{"role":"user","content":"I prefer SQLite."},"timestamp":"2026-04-09T07:28:10.819Z","cwd":"/tmp/demo","sessionId":"s1"}',
        '{not-json}',
        '{"type":"mystery","payload":42}',
        '{"type":"assistant","message":{"role":"assistant","content":"Use SQLite."},"timestamp":"2026-04-09T07:28:20.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
    ]))
    transcript = parse_claude_session(path)
    assert len(transcript.messages) == 2
    assert any("ignored unknown row type" in issue for issue in transcript.issues)
    assert any("Expecting property name enclosed in double quotes" in issue for issue in transcript.issues)
