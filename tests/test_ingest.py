from pathlib import Path

import pytest

from decision_memory import db
from decision_memory.discovery import (
    describe_session_from_rows,
    detect_source_type_from_rows,
    iter_jsonl,
    iter_jsonl_content,
    read_session_metadata_from_rows,
)
from decision_memory.ingest import (
    parse_claude_session,
    parse_claude_session_content,
    parse_claude_session_rows,
    parse_codex_session,
    parse_codex_session_content,
    parse_codex_session_rows,
)
from decision_memory.ingest.base import inline_session_file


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



def test_iter_jsonl_content_matches_path_row_validation(tmp_path: Path):
    content = "\n".join([
        "",
        '{"ok": true}',
        "{not-json}",
        '["not", "object"]',
        '{"type": "response_item"}',
        "",
    ])
    path = tmp_path / "rows.jsonl"
    path.write_text(content, encoding="utf-8")

    assert list(iter_jsonl_content(content)) == list(iter_jsonl(path)) == [
        (2, {"ok": True}, None),
        (3, None, "json decode error: Expecting property name enclosed in double quotes"),
        (4, None, "row is not an object"),
        (5, {"type": "response_item"}, None),
    ]


def test_detect_source_type_from_rows_accepts_codex_claude_and_rejects_unknown_or_mixed():
    codex_rows = list(iter_jsonl_content('{"type":"session_meta","payload":{"cwd":"/tmp/demo"}}'))
    claude_rows = list(iter_jsonl_content(
        '{"type":"user","message":{"content":"hi"},"cwd":"/tmp/demo","sessionId":"s1"}'
    ))

    assert detect_source_type_from_rows(codex_rows) == "codex"
    assert detect_source_type_from_rows(claude_rows) == "claude"

    with pytest.raises(db.ValidationError, match="could not detect session source_type"):
        detect_source_type_from_rows([{"type": "other"}])
    with pytest.raises(db.ValidationError, match="ambiguous session source_type"):
        detect_source_type_from_rows([*codex_rows, *claude_rows])


def test_metadata_and_describe_session_from_rows_preserve_path_wrapper_behavior():
    path = Path("tests/fixtures/codex_session_min.jsonl")
    rows = list(iter_jsonl(path))

    metadata = read_session_metadata_from_rows(rows, "codex", path)
    session = describe_session_from_rows(rows, "codex", path)

    assert metadata["session_id"] == "019d76b7-15e8-7043-ae65-bfda562e4143"
    assert metadata["cwd"] == "/home/frank"
    assert session.session_file == str(path)
    assert session.source_type == "codex"
    assert session.session_id == metadata["session_id"]


def test_content_and_row_parsers_use_inline_session_files_and_preserve_messages():
    claude_content = Path("tests/fixtures/claude_session_min.jsonl").read_text(encoding="utf-8")
    codex_content = Path("tests/fixtures/codex_session_min.jsonl").read_text(encoding="utf-8")

    claude = parse_claude_session_content(claude_content)
    codex = parse_codex_session_content(codex_content)
    claude_rows = parse_claude_session_rows(
        iter_jsonl_content(claude_content),
        inline_session_file("claude", "manual-hash"),
    )
    codex_rows = parse_codex_session_rows(
        iter_jsonl_content(codex_content),
        inline_session_file("codex", "manual-hash"),
    )

    assert claude.session.session_file.startswith("inline://decision-memory-mcp/claude/")
    assert codex.session.session_file.startswith("inline://decision-memory-mcp/codex/")
    assert claude.session.session_file.endswith(".jsonl")
    assert codex.session.session_file.endswith(".jsonl")
    assert [message.text for message in claude.messages] == [
        message.text for message in claude_rows.messages
    ]
    assert [message.text for message in codex.messages] == [
        message.text for message in codex_rows.messages
    ]
    assert claude_rows.session.session_file == inline_session_file("claude", "manual-hash")
    assert codex_rows.session.session_file == inline_session_file("codex", "manual-hash")
