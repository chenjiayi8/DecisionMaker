from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Iterator

from decision_memory.models import ProjectIdentity, SessionRecord


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict | None, str | None]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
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


def _detect_git_root(cwd: str) -> str | None:
    path = Path(cwd)
    if not path.exists():
        return None
    proc = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"], check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def derive_project_identity(cwd: str, git_root: str | None, git_branch: str | None, git_remote: str | None) -> ProjectIdentity:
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


def read_session_metadata(path: Path, source_type: str) -> dict:
    for _line, row, error in iter_jsonl(path):
        if error:
            continue
        assert row is not None
        if source_type == "codex" and row.get("type") == "session_meta":
            payload = row.get("payload") or {}
            cwd = payload.get("cwd")
            if not cwd:
                continue
            return {
                "session_id": payload.get("id") or path.stem,
                "started_at": payload.get("timestamp") or row.get("timestamp"),
                "cwd": cwd,
                "git_branch": payload.get("gitBranch"),
                "git_remote": payload.get("gitRemote"),
                "git_root": payload.get("gitRoot"),
            }
        if source_type == "claude" and row.get("cwd"):
            return {
                "session_id": row.get("sessionId") or path.stem,
                "started_at": row.get("timestamp"),
                "cwd": row["cwd"],
                "git_branch": row.get("gitBranch"),
                "git_remote": row.get("gitRemote"),
                "git_root": row.get("gitRoot"),
            }
    raise ValueError(f"No usable metadata row found in {path}")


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


def describe_session(path: Path, source_type: str) -> SessionRecord:
    metadata = read_session_metadata(path, source_type)
    identity = derive_project_identity(
        cwd=metadata["cwd"],
        git_root=metadata.get("git_root"),
        git_branch=metadata.get("git_branch"),
        git_remote=metadata.get("git_remote"),
    )
    return SessionRecord(
        source_type=source_type,
        session_id=metadata["session_id"],
        session_file=str(path),
        cwd=metadata["cwd"],
        identity=identity,
        started_at=metadata.get("started_at"),
        ended_at=None,
    )


def discover_sessions(claude_dir: Path | None, codex_dir: Path | None) -> list[SessionRecord]:
    records: list[SessionRecord] = []
    pairs = discover_session_files(
        claude_dir=str(claude_dir) if claude_dir else None,
        codex_dir=str(codex_dir) if codex_dir else None,
    )
    for source_type, path in pairs:
        records.append(describe_session(path, source_type))
    return records
