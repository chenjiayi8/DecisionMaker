# Parallel Ingest and Logical Project-Scoped Search Design

Date: 2026-04-17
Status: Draft approved in brainstorming; awaiting written-spec review
Location: `.codex/docs/plans/2026-04-17-parallel-ingest-project-search-design.md`

## Problem

`decision-memory ingest` is slow on large local transcript stores because the current pipeline processes eligible sessions one at a time. The expensive part is LLM-backed claim extraction. A single bad extraction result can also interrupt an ingest run, which is painful when scanning thousands of sessions.

At the same time, once ingest becomes practical for large stores, `search-claims` needs to search the intended logical project memory. The current search path is text-only and searches every claim in the configured database.

## Goals

- Make `decision-memory ingest` use up to 5 workers by default.
- Keep SQLite writes single-threaded to avoid lock contention and preserve existing idempotency behavior.
- Treat per-session extraction failures as recoverable issues, not fatal run errors.
- Add persistent structured logs and immediate stderr warnings for failed/problem sessions.
- Add logical project-scoped search to both CLI and MCP search surfaces.
- Keep public project identity short and logical: use project name only, not filesystem paths.
- Preserve current behavior when no project selector is provided.

## Non-Goals

- No new dependency.
- No public `--workers` CLI flag in this iteration.
- No concurrent SQLite writes.
- No public `project_path` argument or project path in search results.
- No same-name/different-project disambiguation. The product assumption is that project names are unique logical memory keys.
- No project scoping for `delegate-query` or `explain-choice` in this iteration.

## Current Behavior Summary

### Ingest

Current service flow in `src/decision_memory/service.py` is sequential:

1. Discover session files.
2. Parse each transcript.
3. Detect design phase.
4. Skip already-extracted phase windows.
5. Extract claims.
6. Persist bundle to SQLite.
7. Update progress.

### Search

Current search path is:

```text
cli search-claims --query ...
  -> service.search_claims(db_path, query, limit)
  -> db.search_claims(conn, query, limit)
  -> claims_fts JOIN claims
```

Ingest already stores project identity in `sources.project_name`, but `search-claims` does not currently join or filter by `sources`.

## Design: Parallel Ingest

Use a bounded extraction pipeline with `max_workers=5` by default.

The main thread remains responsible for:

1. Discovering session files.
2. Parsing each transcript.
3. Detecting the design phase window.
4. Checking whether that phase was already extracted.
5. Submitting eligible extraction work to a thread pool.
6. Persisting completed bundles to SQLite.
7. Rendering progress and returning final JSON.

Worker threads are responsible only for the expensive extraction step:

```text
extract_claims(phase_transcript, extractor=..., phase_window=...)
```

SQLite writes stay on the main thread through the existing `db.ingest_claim_bundle()` path. This preserves the current DB safety model while parallelizing the API-bound work.

### Progress Semantics

The progress bar continues to mean:

```text
processed discovered sessions / total discovered sessions
```

A session counts as processed when it is skipped, succeeds, or fails with a recorded non-fatal issue. Final progress must reach the discovered total.

### Extractor Thread Safety

Production extraction should avoid unsafe shared mutable extractor state across threads. The implementation may create an extractor per worker or protect shared injected extractors with a lock. Tests should use deterministic fake extractors and explicit worker counts so they do not rely on timing.

## Design: Failure Isolation and Logging

Per-session extraction failures do not abort the whole ingest run. They are converted into issues, logged, and the main run continues.

Examples of recoverable per-session failures:

- Malformed provider structured output for one session/window.
- Invalid evidence indices for one session.
- Provider timeout for one session.
- Unexpected exception inside extraction for one session.

Unrecoverable setup errors still abort:

- Missing provider configuration before extraction can run.
- DB initialization or migration failure.
- Invalid CLI arguments.
- Discovery/setup failures that prevent the ingest run from starting.

### Final JSON Issues

The final ingest JSON keeps the existing shape and records short issue summaries:

```json
{
  "sources": 12,
  "claims": 34,
  "spans": 56,
  "issues": [
    "ingest failed for /path/session.jsonl: OpenAI memory extraction failed: ..."
  ]
}
```

### Persistent JSONL Log

Write structured ingest investigation events to:

```text
~/.local/share/decision-memory/logs/ingest.jsonl
```

Each warning/error event should include:

- `timestamp`
- `level`
- `event`
- `source_type`
- `session_file`
- `session_id`
- `project_name`
- `phase`
- `phase_start_index`
- `phase_end_index`
- `error_type`
- `error_message`
- `traceback`

### stderr Logging

Print only failures and warnings to stderr. Do not print success logs for every session.

If a compact progress line is active, finish or clear it before printing the warning, then let progress rendering continue. This prevents unreadable progress/warning interleaving.

## Design: Logical Project-Scoped Search

Add a short logical project selector to CLI and MCP search. Do not expose or require filesystem paths.

### CLI

```bash
decision-memory search-claims --query sqlite
decision-memory search-claims --query sqlite --project DecisionMaker
```

Rules:

- No `--project`: preserve current all-claims search.
- `--project DecisionMaker`: search claims whose source has `sources.project_name = 'DecisionMaker'`.
- Same project name across main checkout, feature worktrees, and moved folders is intentionally treated as the same logical project memory.
- Product assumption: there will be no same-name-but-different-project collision.
- Results include `project_name`, not `project_path`.

Example result row:

```json
{
  "claim_id": "...",
  "claim_type": "decision",
  "normalized_statement": "...",
  "rationale_summary": "...",
  "status": "active",
  "confidence": 0.95,
  "project_name": "DecisionMaker"
}
```

### MCP

Update the MCP search tool signature to accept the same logical selector:

```python
search_claims_tool(
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> dict
```

Add a tool docstring/hint:

```text
Search persisted decision-memory claims. If the user asks about a specific repository or project, pass the short logical project name via project, for example "DecisionMaker". Do not use filesystem paths as project identity; worktrees for the same project should share the same project memory.
```

### DB/Service Shape

Thread `project` through:

```text
CLI/MCP
  -> service.search_claims(db_path, query, limit, project=None)
  -> db.search_claims(conn, query, limit, project=None)
```

DB query joins through `sources`:

```text
claims_fts
  JOIN claims ON claims.claim_id = claims_fts.claim_id
  JOIN sources ON sources.source_id = claims.source_id
```

and applies `sources.project_name = ?` only when `project` is provided.

Add an index for project lookup:

```sql
CREATE INDEX IF NOT EXISTS idx_sources_project_name ON sources(project_name);
```

## Testing Plan

### Ingest Concurrency

- Default ingest uses worker count `5` at the service boundary.
- Tests can force `max_workers=1` or `max_workers=2` for determinism.
- One failed extraction task does not prevent another eligible session from succeeding.
- Final counts include successful persisted bundles only.
- Final `issues` includes the failed session summary.
- Progress callback fires for skipped, succeeded, and failed sessions and reaches the discovered total.
- Existing duplicate phase/idempotency tests continue to pass.
- SQLite writes remain on the main-thread persistence path.

### Logging

- Failed extraction writes one structured JSONL event to the ingest log.
- stderr receives a human-readable warning for failures/warnings only.
- Successful sessions do not produce per-session stderr noise.
- Progress and warning output do not corrupt each other.

### Project-Scoped Search

- Unscoped CLI search returns current all-project results.
- `--project DecisionMaker` returns only claims from sources with `project_name = 'DecisionMaker'`.
- Search results include `project_name` and omit `project_path`.
- MCP `search_claims_tool(query, project='DecisionMaker')` uses the same filter.
- MCP tool hint documents project usage and the no-path worktree rule.

## Open Decisions

None. The design assumes project names are unique logical memory keys and paths are internal implementation detail only.
