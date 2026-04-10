# Decision Memory MCP

Local, evidence-backed decision memory for Claude/Codex sessions.

## Capabilities (v1)

- Discover Claude and Codex session JSONL files
- Derive stable project identity from `cwd` (git-root basename preferred)
- Normalize transcripts and extract conservative claims
- Persist sources/claims/evidence in SQLite with deterministic IDs
- Resolve option queries with grounded evidence references
- Expose shared logic through CLI and MCP tool wrappers
