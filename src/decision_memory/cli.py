from __future__ import annotations

import argparse
import json

from . import db
from .service import (
    delegate_query,
    discover_sessions,
    explain_choice,
    ingest_sessions,
    inspect_claim,
    parse_options_json,
    search_claims,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="decision-memory")
    subparsers = parser.add_subparsers(dest="command", required=True)
    init_db = subparsers.add_parser("init-db")
    init_db.add_argument("--db", required=True)
    discover = subparsers.add_parser("discover-sessions")
    discover.add_argument("--claude-dir")
    discover.add_argument("--codex-dir")
    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("--db", required=True)
    ingest.add_argument("--claude-dir")
    ingest.add_argument("--codex-dir")
    search = subparsers.add_parser("search-claims")
    search.add_argument("--db", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--limit", type=int, default=20)
    inspect = subparsers.add_parser("inspect-claim")
    inspect.add_argument("--db", required=True)
    inspect.add_argument("--claim-id", required=True)
    delegate = subparsers.add_parser("delegate-query")
    delegate.add_argument("--db", required=True)
    delegate.add_argument("--question", required=True)
    delegate.add_argument("--options-json", required=True)
    explain = subparsers.add_parser("explain-choice")
    explain.add_argument("--db", required=True)
    explain.add_argument("--question", required=True)
    explain.add_argument("--options-json", required=True)
    return parser


def run_command(args: argparse.Namespace) -> dict:
    if args.command == "init-db":
        return {"schema_version": db.initialize_database(args.db)}
    if args.command == "discover-sessions":
        return {"sessions": discover_sessions(claude_dir=args.claude_dir, codex_dir=args.codex_dir)}
    if args.command == "ingest":
        return ingest_sessions(args.db, claude_dir=args.claude_dir, codex_dir=args.codex_dir)
    if args.command == "search-claims":
        return search_claims(args.db, args.query, args.limit)
    if args.command == "inspect-claim":
        return inspect_claim(args.db, args.claim_id)
    if args.command == "delegate-query":
        return delegate_query(args.db, args.question, parse_options_json(args.options_json))
    if args.command == "explain-choice":
        return explain_choice(args.db, args.question, parse_options_json(args.options_json))
    raise db.ValidationError(f"unsupported command {args.command}")


def main(argv: list[str] | None = None) -> int:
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
