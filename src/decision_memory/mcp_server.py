from __future__ import annotations

from .service import (
    delegate_query,
    explain_choice,
    ingest_single_session,
    inspect_claim,
    parse_options_json,
    search_claims,
)

try:
    from mcp.server import FastMCP
except ImportError:  # pragma: no cover
    FastMCP = None


def tool_search_claims(
    db_path: str,
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> dict:
    """Search claims, optionally scoped by short logical project name.

    If the user asks about a specific repository/project, pass the short
    logical project name via project; do not use filesystem paths because
    worktrees share memory.
    """
    return search_claims(db_path, query, limit, project=project)


def tool_inspect_claim(db_path: str, claim_id: str) -> dict:
    return inspect_claim(db_path, claim_id)


def tool_delegate_query(db_path: str, question: str, options_json: str) -> dict:
    return delegate_query(db_path, question, parse_options_json(options_json))


def tool_explain_choice(db_path: str, question: str, options_json: str) -> dict:
    return explain_choice(db_path, question, parse_options_json(options_json))


def tool_ingest(
    db_path: str,
    filepath: str | None = None,
    content: str | None = None,
    source_type: str | None = None,
    extractor=None,
) -> dict:
    """Ingest one Claude or Codex JSONL session from a filepath or inline content."""
    return ingest_single_session(
        db_path,
        filepath=filepath,
        content=content,
        source_type=source_type,
        extractor=extractor,
    )


def create_server(db_path: str):
    if FastMCP is None:
        raise RuntimeError("mcp dependency is required to run the MCP server")
    app = FastMCP(
        "Decision Memory MCP",
        instructions="Return evidence-backed answers that cite persisted claim and span identifiers.",
    )

    @app.tool()
    def search_claims_tool(
        query: str,
        limit: int = 20,
        project: str | None = None,
    ) -> dict:
        """Search persisted decision-memory claims.

        If the user asks about a specific repository/project, pass the short
        logical project name via project, for example "DecisionMaker". Do not use
        filesystem paths as project identity; worktrees for the same project
        should share the same project memory.
        """
        return tool_search_claims(db_path, query, limit, project=project)

    @app.tool()
    def ingest_tool(
        filepath: str | None = None,
        content: str | None = None,
        source_type: str | None = None,
    ) -> dict:
        """Ingest one Claude or Codex JSONL session.

        Provide exactly one of filepath or content. source_type may be "claude"
        or "codex"; omit it to auto-detect the JSONL session format. This tool
        may call the configured extraction provider, unlike query-only read tools.
        """
        return tool_ingest(
            db_path,
            filepath=filepath,
            content=content,
            source_type=source_type,
        )

    @app.tool()
    def inspect_claim_tool(claim_id: str) -> dict:
        return tool_inspect_claim(db_path, claim_id)

    @app.tool()
    def delegate_query_tool(question: str, options_json: str) -> dict:
        return tool_delegate_query(db_path, question, options_json)

    @app.tool()
    def explain_choice_tool(question: str, options_json: str) -> dict:
        return tool_explain_choice(db_path, question, options_json)

    return app
