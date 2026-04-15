from pathlib import Path

from decision_memory.ingest import parse_claude_session, parse_codex_session


def test_claude_and_codex_sessions_normalize_into_one_transcript_shape():
    claude = parse_claude_session(Path("tests/fixtures/claude_session_min.jsonl"))
    codex = parse_codex_session(Path("tests/fixtures/codex_session_min.jsonl"))
    assert [message.speaker for message in claude.messages] == [
        "user",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [message.speaker for message in codex.messages] == [
        "user",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert claude.messages[0].text.startswith("$brainstorming")
    assert codex.messages[0].text.startswith("$brainstorming")
    assert claude.messages[2].text == "We should use SQLite as the system of record."
    assert codex.messages[2].text == "We should use SQLite as the system of record."
    assert "Spec written" in claude.messages[-1].text
    assert "writing-plans" in codex.messages[-1].text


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


def test_empty_tool_only_messages_are_silently_skipped(tmp_path: Path):
    claude_path = tmp_path / "claude_tool_only.jsonl"
    claude_path.write_text("\n".join([
        '{"type":"user","message":{"role":"user","content":"$brainstorming pick storage."},"timestamp":"2026-04-09T07:28:00.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
        '{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"private reasoning"}]},"timestamp":"2026-04-09T07:28:01.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
        '{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","name":"Read","input":{"file_path":"README.md"}}]},"timestamp":"2026-04-09T07:28:02.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
        '{"type":"assistant","message":{"role":"assistant","content":"Spec written."},"timestamp":"2026-04-09T07:28:03.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
    ]))
    codex_path = tmp_path / "codex_tool_only.jsonl"
    codex_path.write_text("\n".join([
        '{"timestamp":"2026-04-10T09:27:00.000Z","type":"session_meta","payload":{"id":"c1","cwd":"/tmp/demo"}}',
        '{"timestamp":"2026-04-10T09:27:01.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"$brainstorming pick storage."}]}}',
        '{"timestamp":"2026-04-10T09:27:02.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"function_call","name":"read_file"}]}}',
        '{"timestamp":"2026-04-10T09:27:03.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Spec written."}]}}',
    ]))

    claude = parse_claude_session(claude_path)
    codex = parse_codex_session(codex_path)

    assert [message.text for message in claude.messages] == [
        "$brainstorming pick storage.",
        "Spec written.",
    ]
    assert [message.text for message in codex.messages] == [
        "$brainstorming pick storage.",
        "Spec written.",
    ]
    assert claude.issues == []
    assert codex.issues == []


def test_empty_text_messages_are_recorded_as_issues(tmp_path: Path):
    claude_path = tmp_path / "claude_empty_text.jsonl"
    claude_path.write_text("\n".join([
        '{"type":"user","message":{"role":"user","content":"   "},"timestamp":"2026-04-09T07:28:00.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
        '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":""}]},"timestamp":"2026-04-09T07:28:01.000Z","cwd":"/tmp/demo","sessionId":"s1"}',
    ]))
    codex_path = tmp_path / "codex_empty_text.jsonl"
    codex_path.write_text("\n".join([
        '{"timestamp":"2026-04-10T09:27:00.000Z","type":"session_meta","payload":{"id":"c1","cwd":"/tmp/demo"}}',
        '{"timestamp":"2026-04-10T09:27:01.000Z","type":"response_item","payload":{"type":"message","role":"user","content":"   "}}',
        '{"timestamp":"2026-04-10T09:27:02.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":""}]}}',
    ]))

    claude = parse_claude_session(claude_path)
    codex = parse_codex_session(codex_path)

    assert claude.messages == []
    assert codex.messages == []
    assert len(claude.issues) == 2
    assert len(codex.issues) == 2
    assert all("skipped empty message content" in issue for issue in claude.issues)
    assert all("skipped empty response_item content" in issue for issue in codex.issues)
