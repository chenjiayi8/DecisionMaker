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

SUPPORTED_ROLES = {"user", "assistant"}


def parse_codex_session_rows(rows: Iterable[RowInput], session_file: Path | str) -> Transcript:
    row_list = list(rows)
    transcript = build_transcript_from_rows(row_list, "codex", session_file)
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
        if row.get("type") != "response_item":
            continue
        payload = row.get("payload") or {}
        if payload.get("type") != "message":
            continue
        role = payload.get("role")
        if role not in SUPPORTED_ROLES:
            continue
        content = payload.get("content")
        text = coerce_text(content)
        if not text:
            if not is_expected_non_text_content(content):
                append_issue(transcript, session_file, line_number, "skipped empty response_item content")
            continue
        transcript.messages.append(
            TranscriptMessage(
                speaker=role,
                text=text,
                message_index=len(transcript.messages),
                timestamp=row.get("timestamp"),
                raw_type="response_item",
                metadata={"line_number": line_number},
            )
        )
    return transcript


def parse_codex_session_content(
    content: str,
    session_file: Path | str | None = None,
) -> Transcript:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if session_file is None:
        session_file = inline_session_file("codex", content_hash)
    return parse_codex_session_rows(iter_jsonl_content(content), session_file)


def parse_codex_session(path: Path | str) -> Transcript:
    path = Path(path)
    return parse_codex_session_rows(iter_jsonl(path), path)
