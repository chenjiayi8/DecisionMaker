from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config, db
from .service import (
    delegate_query,
    discover_sessions,
    explain_choice,
    ingest_sessions,
    inspect_claim,
    parse_options_json,
    search_claims,
)


def _default_codex_sessions_dir() -> str:
    return str(Path.home() / ".codex" / "sessions")


def _default_claude_projects_dir() -> str:
    return str(Path.home() / ".claude" / "projects")


def _resolve_cli_session_dirs(args: argparse.Namespace) -> tuple[str, str]:
    claude_dir = args.claude_dir or _default_claude_projects_dir()
    codex_dir = args.codex_dir or _default_codex_sessions_dir()
    return claude_dir, codex_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="decision-memory")
    subparsers = parser.add_subparsers(dest="command", required=True)
    setup_local = subparsers.add_parser("setup-local")
    setup_local.add_argument("--non-interactive", action="store_true")
    init_db = subparsers.add_parser("init-db")
    init_db.add_argument("--db")
    discover = subparsers.add_parser("discover-sessions")
    discover.add_argument("--claude-dir")
    discover.add_argument("--codex-dir")
    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--db")
    ingest.add_argument("--claude-dir")
    ingest.add_argument("--codex-dir")
    search = subparsers.add_parser("search-claims")
    search.add_argument("--db")
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=20)
    inspect = subparsers.add_parser("inspect-claim")
    inspect.add_argument("--db")
    inspect.add_argument("--claim-id", required=True)
    delegate = subparsers.add_parser("delegate-query")
    delegate.add_argument("--db")
    delegate.add_argument("--question", required=True)
    delegate.add_argument("--options-json", required=True)
    explain = subparsers.add_parser("explain-choice")
    explain.add_argument("--db")
    explain.add_argument("--question", required=True)
    explain.add_argument("--options-json", required=True)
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
        return {"sessions": discover_sessions(claude_dir=claude_dir, codex_dir=codex_dir)}
    if args.command == "ingest":
        db_path = config.resolve_db_path(args.db, must_exist=False)
        claude_dir, codex_dir = _resolve_cli_session_dirs(args)
        return ingest_sessions(db_path, claude_dir=claude_dir, codex_dir=codex_dir)
    if args.command == "search-claims":
        db_path = config.resolve_db_path(args.db, must_exist=True)
        return search_claims(db_path, args.query, args.limit)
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
