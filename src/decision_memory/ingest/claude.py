from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from decision_memory.discovery import RowInput, iter_jsonl, iter_jsonl_content
from decision_memory.ingest.base import (
    append_issue,
    build_transcript_from_rows,
    coerce_text,
    inline_session_file,
    is_expected_non_text_content,
)
from decision_memory.models import Transcript, TranscriptMessage

SUPPORTED_TYPES = {"user", "assistant"}


def parse_claude_session_rows(rows: Iterable[RowInput], session_file: Path | str) -> Transcript:
    row_list = list(rows)
    transcript = build_transcript_from_rows(row_list, "claude", session_file)
    for item in row_list:
        if isinstance(item, dict):
            line_number = 0
            row = item
            error = None
        else:
            line_number, row, error = item
        if error:
            append_issue(transcript, session_file, line_number, error)
            continue
        assert row is not None
        row_type = row.get("type")
        if row_type not in SUPPORTED_TYPES:
            if row_type not in {"file-history-snapshot", "last-prompt", "system"}:
                append_issue(transcript, session_file, line_number, f"ignored unknown row type {row_type!r}")
            continue
        if row.get("isMeta"):
            continue
        message = row.get("message") or {}
        content = message.get("content")
        text = coerce_text(content)
        if not text:
            if not is_expected_non_text_content(content):
                append_issue(transcript, session_file, line_number, "skipped empty message content")
            continue
        transcript.messages.append(
            TranscriptMessage(
                speaker=message.get("role") or row_type,
                text=text,
                message_index=len(transcript.messages),
                timestamp=row.get("timestamp"),
                raw_type=row_type,
                metadata={"line_number": line_number},
            )
        )
    return transcript


def parse_claude_session_content(
    content: str,
    session_file: Path | str | None = None,
) -> Transcript:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if session_file is None:
        session_file = inline_session_file("claude", content_hash)
    return parse_claude_session_rows(iter_jsonl_content(content), session_file)


def parse_claude_session(path: Path | str) -> Transcript:
    path = Path(path)
    return parse_claude_session_rows(iter_jsonl(path), path)
