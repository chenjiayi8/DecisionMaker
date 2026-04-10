# Decision Memory MCP

Local, evidence-backed decision memory for Claude/Codex sessions.

## Capabilities (v1)

- Discover Claude and Codex session JSONL files
- Derive stable project identity from `cwd` (git-root basename preferred)
- Normalize transcripts and extract conservative claims
- Persist sources/claims/evidence in SQLite with deterministic IDs
- Resolve option queries with grounded evidence references
- Expose shared logic through CLI and MCP tool wrappers

## Privacy

Decision Memory stores evidence snippets locally in SQLite. The extractor redacts common secrets and email addresses before persistence, but real session logs can still contain sensitive context; keep database files local and delete them when no longer needed.
