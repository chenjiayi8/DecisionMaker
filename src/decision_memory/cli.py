from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TextIO

from . import config, db
from .discovery import discover_session_files
from .ingest_logging import default_ingest_log_path
from .service import (
    delegate_query,
    discover_sessions,
    explain_choice,
    ingest_sessions,
    inspect_claim,
    parse_options_json,
    search_claims,
)

ProgressCallback = Callable[[int, int], None]


def _default_codex_sessions_dir() -> str:
    return str(Path.home() / ".codex" / "sessions")


def _default_claude_projects_dir() -> str:
    return str(Path.home() / ".claude" / "projects")


def _resolve_cli_session_dirs(args: argparse.Namespace) -> tuple[str, str]:
    claude_dir = (
        _default_claude_projects_dir() if args.claude_dir is None else args.claude_dir
    )
    codex_dir = (
        _default_codex_sessions_dir() if args.codex_dir is None else args.codex_dir
    )
    return claude_dir, codex_dir


def _discovery_summary_payload(
    source_types: Iterable[str],
    *,
    session_count: int,
    claude_dir: str,
    codex_dir: str,
) -> dict:
    source_counts = {"claude": 0, "codex": 0}
    for source_type in source_types:
        if source_type in source_counts:
            source_counts[source_type] += 1

    return {
        "session_count": session_count,
        "source_counts": source_counts,
        "source_dirs": {
            "claude": claude_dir,
            "codex": codex_dir,
        },
    }


def _summarize_discovered_sessions(
    sessions: list[dict],
    *,
    claude_dir: str,
    codex_dir: str,
    include_sessions: bool = False,
) -> dict:
    payload = _discovery_summary_payload(
        (session.get("source_type", "") for session in sessions),
        session_count=len(sessions),
        claude_dir=claude_dir,
        codex_dir=codex_dir,
    )
    if include_sessions:
        payload["sessions"] = sessions
    return payload


def _summarize_discovered_session_files(
    session_files: list[tuple[str, Path]],
    *,
    claude_dir: str,
    codex_dir: str,
) -> dict:
    return _discovery_summary_payload(
        (source_type for source_type, _path in session_files),
        session_count=len(session_files),
        claude_dir=claude_dir,
        codex_dir=codex_dir,
    )


def _render_progress_bar(
    current: int,
    total: int,
    *,
    stream: TextIO,
    label: str = "Ingesting sessions",
    width: int = 30,
) -> None:
    if total <= 0:
        return
    bounded_current = min(max(current, 0), total)
    filled = int(width * bounded_current / total)
    bar = "#" * filled + "-" * (width - filled)
    percent = bounded_current / total * 100
    stream.write(f"\r{label}  {bounded_current}/{total} [{bar}] {percent:5.1f}%")
    if bounded_current >= total:
        stream.write("\n")
    stream.flush()


class _ProgressReporter:
    def __init__(self, stream: TextIO):
        self._stream = stream
        self._active_line = False

    def update(self, current: int, total: int) -> None:
        if total <= 0:
            return
        bounded_current = min(max(current, 0), total)
        self._active_line = True
        try:
            _render_progress_bar(current, total, stream=self._stream)
        except (OSError, ValueError):
            return
        self._active_line = bounded_current < total

    def finish(self) -> None:
        if not self._active_line:
            return
        try:
            self._stream.write("\n")
            self._stream.flush()
        except (OSError, ValueError):
            return
        finally:
            self._active_line = False


def _progress_reporter_for_stream(stream: TextIO) -> _ProgressReporter | None:
    if not stream.isatty():
        return None

    return _ProgressReporter(stream)


def _progress_callback_for_stream(stream: TextIO) -> ProgressCallback | None:
    reporter = _progress_reporter_for_stream(stream)
    if reporter is None:
        return None

    return reporter.update


def _warning_callback_for_stream(
    stream: TextIO,
    progress_reporter: _ProgressReporter | None = None,
) -> Callable[[str], None]:
    def warn(message: str) -> None:
        if progress_reporter is not None:
            progress_reporter.finish()
        try:
            stream.write(f"warning: {message}\n")
            stream.flush()
        except (OSError, ValueError):
            return

    return warn


def _summarize_ingest_cli_result(result: dict, *, include_issues: bool = False) -> dict:
    issues = result.get("issues") or []
    payload = dict(result)
    payload["issue_count"] = len(issues)
    payload["log_path"] = str(default_ingest_log_path())
    if not include_issues:
        payload.pop("issues", None)
        payload["issues_omitted"] = len(issues)
    return payload


def _count_by(conn: db.sqlite3.Connection, table: str, column: str) -> dict[str, int]:
    rows = conn.execute(
        f"""
        SELECT {column} AS value, COUNT(*) AS total
        FROM {table}
        GROUP BY {column}
        ORDER BY {column} ASC
        """
    ).fetchall()
    return {row["value"]: int(row["total"]) for row in rows}


def _database_status(db_path: Path) -> dict:
    with db.connect(db_path) as conn:
        return {
            "db_path": str(db_path),
            "schema_version": db.detect_schema_version(conn),
            "sessions": {
                "total": db.table_count(conn, "sources"),
                "by_source_type": _count_by(conn, "sources", "source_type"),
                "by_project": _count_by(conn, "sources", "project_name"),
            },
            "claims": {
                "total": db.table_count(conn, "claims"),
                "by_status": _count_by(conn, "claims", "status"),
                "by_type": _count_by(conn, "claims", "claim_type"),
            },
            "evidence_spans": {"total": db.table_count(conn, "evidence_spans")},
            "claim_evidence_links": {"total": db.table_count(conn, "claim_evidence")},
            "extraction_phases": {"total": db.table_count(conn, "extraction_phases")},
        }


def _add_db_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        help=(
            "SQLite database path. Omit to use DECISION_MEMORY_DB from the app "
            "configuration created by setup-local."
        ),
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-memory",
        description="Manage local, evidence-backed decision memory for agent sessions.",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        title="commands",
        metavar="command",
    )
    setup_local = subparsers.add_parser(
        "setup-local",
        help="create local config, provider settings, and the default SQLite database",
        description="Create local config, provider settings, and the default SQLite database.",
    )
    setup_local.add_argument(
        "--non-interactive",
        action="store_true",
        help="accept default paths/provider values without prompting",
    )
    init_db = subparsers.add_parser(
        "init-db",
        help="initialize or upgrade a decision-memory SQLite database",
        description="Initialize or upgrade a decision-memory SQLite database.",
    )
    _add_db_argument(init_db)
    discover = subparsers.add_parser(
        "discover-sessions",
        help="count discoverable Claude and Codex session files before ingest",
        description="Count discoverable Claude and Codex session files before ingest.",
    )
    discover.add_argument(
        "--claude-dir",
        help="Claude projects directory to scan; defaults to ~/.claude/projects",
    )
    discover.add_argument(
        "--codex-dir",
        help="Codex sessions directory to scan; defaults to ~/.codex/sessions",
    )
    discover.add_argument(
        "--include-sessions",
        action="store_true",
        help="include every discovered session record in addition to compact counts",
    )
    ingest = subparsers.add_parser(
        "ingest",
        help="extract claims from local Claude/Codex sessions into SQLite",
        description="Extract claims from local Claude/Codex sessions into SQLite.",
    )
    _add_db_argument(ingest)
    ingest.add_argument(
        "--claude-dir",
        help="Claude projects directory to ingest; defaults to ~/.claude/projects",
    )
    ingest.add_argument(
        "--codex-dir",
        help="Codex sessions directory to ingest; defaults to ~/.codex/sessions",
    )
    ingest.add_argument(
        "--include-issues",
        action="store_true",
        help="include full issue strings in stdout instead of compact counts",
    )
    status = subparsers.add_parser(
        "status",
        help="show database statistics for ingested sessions and claims",
        description="Show database statistics for ingested sessions and claims.",
    )
    _add_db_argument(status)
    search = subparsers.add_parser(
        "search-claims",
        help="search local claims using full-text matching",
        description="Search local claims using full-text matching.",
    )
    _add_db_argument(search)
    search.add_argument("--query", required=True, help="Text to search in stored claims")
    search.add_argument(
        "--limit",
        type=int,
        default=20,
        help="maximum number of matching claims to return (default: 20)",
    )
    search.add_argument(
        "--project",
        help="Short logical project name to search, for example DecisionMaker",
    )
    inspect = subparsers.add_parser(
        "inspect-claim",
        help="show one claim with its supporting evidence spans",
        description="Show one claim with its supporting evidence spans.",
    )
    _add_db_argument(inspect)
    inspect.add_argument(
        "--claim-id",
        required=True,
        help="claim identifier to inspect",
    )
    delegate = subparsers.add_parser(
        "delegate-query",
        help="rank supplied options against local memory evidence",
        description="Rank supplied options against local memory evidence.",
    )
    _add_db_argument(delegate)
    delegate.add_argument("--question", required=True, help="decision question to answer")
    delegate.add_argument(
        "--options-json",
        required=True,
        help="JSON list of options, each with option_id, label, and features",
    )
    explain = subparsers.add_parser(
        "explain-choice",
        help="return the chosen option plus concise evidence references",
        description="Return the chosen option plus concise evidence references.",
    )
    _add_db_argument(explain)
    explain.add_argument("--question", required=True, help="decision question to answer")
    explain.add_argument(
        "--options-json",
        required=True,
        help="JSON list of options, each with option_id, label, and features",
    )
    return parser


def run_command(args: argparse.Namespace) -> dict:
    if args.command == "setup-local":
        result = config.setup_local(interactive=not args.non_interactive)
        return {
            "app_dir": str(result.app_dir),
            "env_path": str(result.env_path),
            "db_path": str(result.db_path),
            "schema_version": result.schema_version,
        }
    if args.command == "init-db":
        db_path = config.resolve_db_path(args.db, must_exist=False)
        return {"schema_version": db.initialize_database(db_path)}
    if args.command == "discover-sessions":
        claude_dir, codex_dir = _resolve_cli_session_dirs(args)
        if not args.include_sessions:
            session_files = discover_session_files(
                claude_dir=claude_dir,
                codex_dir=codex_dir,
            )
            return _summarize_discovered_session_files(
                session_files,
                claude_dir=claude_dir,
                codex_dir=codex_dir,
            )
        sessions = discover_sessions(claude_dir=claude_dir, codex_dir=codex_dir)
        return _summarize_discovered_sessions(
            sessions,
            claude_dir=claude_dir,
            codex_dir=codex_dir,
            include_sessions=args.include_sessions,
        )
    if args.command == "ingest":
        db_path = config.resolve_db_path(args.db, must_exist=False)
        claude_dir, codex_dir = _resolve_cli_session_dirs(args)
        progress_reporter = _progress_reporter_for_stream(sys.stderr)
        try:
            result = ingest_sessions(
                db_path,
                claude_dir=claude_dir,
                codex_dir=codex_dir,
                progress_callback=(
                    progress_reporter.update if progress_reporter is not None else None
                ),
                warning_callback=_warning_callback_for_stream(sys.stderr, progress_reporter),
            )
            return _summarize_ingest_cli_result(
                result,
                include_issues=args.include_issues,
            )
        finally:
            if progress_reporter is not None:
                progress_reporter.finish()
    if args.command == "status":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return _database_status(db_path)
    if args.command == "search-claims":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return search_claims(db_path, args.query, args.limit, project=args.project)
    if args.command == "inspect-claim":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return inspect_claim(db_path, args.claim_id)
    if args.command == "delegate-query":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return delegate_query(db_path, args.question, parse_options_json(args.options_json))
    if args.command == "explain-choice":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return explain_choice(db_path, args.question, parse_options_json(args.options_json))
    raise db.ValidationError(f"unsupported command {args.command}")


def main(argv: list[str] | None = None) -> int:
    config.load_environment()
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = run_command(args)
    except db.MissingEvidenceError as exc:
        print(json.dumps({"error_code": exc.code, "message": str(exc)}, sort_keys=True))
        return 3
    except db.ValidationError as exc:
        print(json.dumps({"error_code": exc.code, "message": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
