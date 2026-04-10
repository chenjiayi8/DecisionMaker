from __future__ import annotations

from pathlib import Path

from decision_memory.discovery import iter_jsonl
from decision_memory.ingest.base import append_issue, build_transcript, coerce_text
from decision_memory.models import Transcript, TranscriptMessage

SUPPORTED_ROLES = {"user", "assistant"}


def parse_codex_session(path: Path | str) -> Transcript:
    path = Path(path)
    transcript = build_transcript(path, "codex")
    for line_number, row, error in iter_jsonl(path):
        if error:
            append_issue(transcript, path, line_number, error)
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
        text = coerce_text(payload.get("content"))
        if not text:
            append_issue(transcript, path, line_number, "skipped empty response_item content")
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
