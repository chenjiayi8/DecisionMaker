from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeAlias

from decision_memory.db import ValidationError
from decision_memory.models import ProjectIdentity, SessionRecord

JsonlRow: TypeAlias = tuple[int, dict | None, str | None]
RowInput: TypeAlias = JsonlRow | dict


def _iter_jsonl_lines(lines: Iterable[str]) -> Iterator[JsonlRow]:
    for line_number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            yield line_number, None, f"json decode error: {exc.msg}"
            continue
        if not isinstance(row, dict):
            yield line_number, None, "row is not an object"
            continue
        yield line_number, row, None


def iter_jsonl_content(content: str) -> Iterator[JsonlRow]:
    yield from _iter_jsonl_lines(content.splitlines())


def iter_jsonl(path: Path) -> Iterator[JsonlRow]:
    with path.open(encoding="utf-8") as handle:
        yield from _iter_jsonl_lines(handle)


def _row_dicts(rows: Iterable[RowInput]) -> Iterator[dict]:
    for item in rows:
        if isinstance(item, dict):
            yield item
            continue
        _line_number, row, error = item
        if error or row is None:
            continue
        yield row


def detect_source_type_from_rows(rows: Iterable[RowInput]) -> str:
    saw_codex = False
    saw_claude = False
    for row in _row_dicts(rows):
        row_type = row.get("type")
        if row_type in {"session_meta", "response_item"}:
            saw_codex = True
        if row_type in {"user", "assistant"} and (
            "message" in row or "cwd" in row or "sessionId" in row
        ):
            saw_claude = True
        if saw_codex and saw_claude:
            raise ValidationError("ambiguous session source_type; pass source_type explicitly")
    if saw_codex:
        return "codex"
    if saw_claude:
        return "claude"
    raise ValidationError("could not detect session source_type; pass source_type explicitly")


def _detect_git_root(cwd: str) -> str | None:
    path = Path(cwd)
    if not path.exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def derive_project_identity(
    cwd: str,
    git_root: str | None,
    git_branch: str | None,
    git_remote: str | None,
) -> ProjectIdentity:
    project_path = str(Path(cwd))
    detected_git_root = git_root or _detect_git_root(project_path)
    if detected_git_root:
        return ProjectIdentity(
            project_name=Path(detected_git_root).name,
            project_path=project_path,
            git_root=detected_git_root,
            git_branch=git_branch,
            git_remote=git_remote,
            project_identity_method="git_repo_name",
        )
    return ProjectIdentity(
        project_name=Path(project_path).name or project_path,
        project_path=project_path,
        git_root=None,
        git_branch=git_branch,
        git_remote=git_remote,
        project_identity_method="cwd_basename",
    )


def _session_file_stem(session_file: Path | str) -> str:
    return Path(str(session_file)).stem


def read_session_metadata_from_rows(
    rows: Iterable[RowInput],
    source_type: str,
    session_file: Path | str,
) -> dict:
    session_file_stem = _session_file_stem(session_file)
    for row in _row_dicts(rows):
        if source_type == "codex" and row.get("type") == "session_meta":
            payload = row.get("payload") or {}
            cwd = payload.get("cwd")
            if not cwd:
                continue
            return {
                "session_id": payload.get("id") or session_file_stem,
                "started_at": payload.get("timestamp") or row.get("timestamp"),
                "cwd": cwd,
                "git_branch": payload.get("gitBranch"),
                "git_remote": payload.get("gitRemote"),
                "git_root": payload.get("gitRoot"),
            }
        if source_type == "claude" and row.get("cwd"):
            return {
                "session_id": row.get("sessionId") or session_file_stem,
                "started_at": row.get("timestamp"),
                "cwd": row["cwd"],
                "git_branch": row.get("gitBranch"),
                "git_remote": row.get("gitRemote"),
                "git_root": row.get("gitRoot"),
            }
    raise ValueError(f"No usable metadata row found in {session_file}")


def read_session_metadata(path: Path, source_type: str) -> dict:
    return read_session_metadata_from_rows(iter_jsonl(path), source_type, path)


def discover_session_files(*, claude_dir: str | None = None, codex_dir: str | None = None) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for source_type, base in (("claude", claude_dir), ("codex", codex_dir)):
        if not base:
            continue
        root = Path(base)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.jsonl")):
            if path.is_file():
                try:
                    read_session_metadata(path, source_type)
                except ValueError:
                    continue
                found.append((source_type, path))
    return found


def describe_session_from_rows(
    rows: Iterable[RowInput],
    source_type: str,
    session_file: Path | str,
) -> SessionRecord:
    metadata = read_session_metadata_from_rows(rows, source_type, session_file)
    identity = derive_project_identity(
        cwd=metadata["cwd"],
        git_root=metadata.get("git_root"),
        git_branch=metadata.get("git_branch"),
        git_remote=metadata.get("git_remote"),
    )
    return SessionRecord(
        source_type=source_type,
        session_id=metadata["session_id"],
        session_file=str(session_file),
        cwd=metadata["cwd"],
        identity=identity,
        started_at=metadata.get("started_at"),
        ended_at=None,
    )


def describe_session(path: Path, source_type: str) -> SessionRecord:
    return describe_session_from_rows(iter_jsonl(path), source_type, path)


def discover_sessions(claude_dir: Path | None, codex_dir: Path | None) -> list[SessionRecord]:
    records: list[SessionRecord] = []
    pairs = discover_session_files(
        claude_dir=str(claude_dir) if claude_dir else None,
        codex_dir=str(codex_dir) if codex_dir else None,
    )
    for source_type, path in pairs:
        records.append(describe_session(path, source_type))
    return records
