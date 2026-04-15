from __future__ import annotations

from pathlib import Path

from decision_memory.discovery import iter_jsonl
from decision_memory.ingest.base import (
    append_issue,
    build_transcript,
    coerce_text,
    is_expected_non_text_content,
)
from decision_memory.models import Transcript, TranscriptMessage

SUPPORTED_TYPES = {"user", "assistant"}


def parse_claude_session(path: Path | str) -> Transcript:
    path = Path(path)
    transcript = build_transcript(path, "claude")
    for line_number, row, error in iter_jsonl(path):
        if error:
            append_issue(transcript, path, line_number, error)
            continue
        assert row is not None
        row_type = row.get("type")
        if row_type not in SUPPORTED_TYPES:
            if row_type not in {"file-history-snapshot", "last-prompt", "system"}:
                append_issue(transcript, path, line_number, f"ignored unknown row type {row_type!r}")
            continue
        if row.get("isMeta"):
            continue
        message = row.get("message") or {}
        content = message.get("content")
        text = coerce_text(content)
        if not text:
            if not is_expected_non_text_content(content):
                append_issue(transcript, path, line_number, "skipped empty message content")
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
