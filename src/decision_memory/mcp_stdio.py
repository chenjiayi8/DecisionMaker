from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config, db
from .mcp_server import create_server


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="decision-memory-mcp")
    parser.add_argument("--db", help="Path to an initialized Decision Memory SQLite database")
    return parser


def build_server(db_path: str | Path | None = None):
    resolved_db = config.resolve_db_path(db_path, must_exist=True)
    return create_server(str(resolved_db))


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config.load_environment()
        server = build_server(args.db)
        server.run()
    except (db.ValidationError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
