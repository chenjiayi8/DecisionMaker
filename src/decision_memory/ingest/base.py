from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from decision_memory.discovery import RowInput, describe_session, describe_session_from_rows
from decision_memory.models import Transcript

TEXT_PART_TYPES = {"text", "input_text", "output_text"}


def is_expected_non_text_content(content: Any) -> bool:
    if isinstance(content, list):
        if not content:
            return False
        saw_structured_part = False
        for item in content:
            if isinstance(item, str):
                return False
            if not isinstance(item, dict):
                return False
            saw_structured_part = True
            if item.get("type") in TEXT_PART_TYPES or "text" in item or "content" in item:
                return False
        return saw_structured_part
    if isinstance(content, dict):
        if not content:
            return False
        return (
            content.get("type") not in TEXT_PART_TYPES
            and "text" not in content
            and "content" not in content
        )
    return False


def coerce_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
                continue
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in TEXT_PART_TYPES and isinstance(item.get("text"), str):
                if item["text"].strip():
                    parts.append(item["text"].strip())
                continue
            if isinstance(item.get("content"), str) and item.get("content", "").strip():
                parts.append(item["content"].strip())
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        for key in ("text", "content"):
            value = content.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def inline_session_file(source_type: str, content_hash: str) -> str:
    return f"inline://decision-memory-mcp/{source_type}/{content_hash}.jsonl"


def build_transcript(path: Path, source_type: str) -> Transcript:
    session = describe_session(path, source_type)
    return Transcript(session=session, messages=[], issues=[])


def build_transcript_from_rows(
    rows: Iterable[RowInput],
    source_type: str,
    session_file: Path | str,
) -> Transcript:
    session = describe_session_from_rows(rows, source_type, session_file)
    return Transcript(session=session, messages=[], issues=[])


def append_issue(transcript: Transcript, path: Path | str, line_number: int, message: str) -> None:
    transcript.issues.append(f"{path}:{line_number}: {message}")
