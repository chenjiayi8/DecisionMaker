# CLI Default Ingest Directories and Progress Bar Design

## Summary

`decision-memory ingest` should work as a direct local command without requiring users to remember the Codex and Claude session folder flags. The CLI will default to the canonical local session folders, while still allowing explicit overrides. Interactive users should also see a compact progress bar on stderr so long ingests do not look stalled.

## Goals

- Make `decision-memory ingest` scan local Codex and Claude sessions by default.
- Make `decision-memory discover-sessions` use the same CLI defaults so users can preview what ingest will scan.
- Keep `--codex-dir` and `--claude-dir` as authoritative overrides.
- Show a compact `current/total` progress bar for interactive terminal ingests.
- Keep final command output machine-readable JSON on stdout.
- Avoid new runtime dependencies.

## Non-Goals

- Do not scan broad roots such as `~/.codex` or `~/.claude` by default.
- Do not add app `.env` settings for session directories in this iteration.
- Do not change service/API default semantics; this is a CLI convenience feature.
- Do not add a third-party progress library such as `tqdm` or `rich`.
- Do not change ingestion extraction rules, phase detection, database schema, or MCP tools.

## Current Behavior

The CLI currently passes `args.claude_dir` and `args.codex_dir` directly into service functions. If both flags are omitted, discovery receives `None` for both sources and scans zero files. The final JSON is valid but misleading for normal use:

```json
{"claims": 0, "issues": [], "sources": 0, "spans": 0}
```

Users can work around this by passing explicit folders:

```bash
decision-memory ingest --codex-dir ~/.codex/sessions --claude-dir ~/.claude/projects
```

The desired behavior is that the direct command does the expected local scan.

## Chosen Approach

Use a CLI-only defaulting and progress layer.

The service functions remain explicit: callers that pass no directories still scan no directories. The CLI will resolve omitted source flags before calling those functions. This keeps the change focused on direct command usage, which is the intended user path for ingest.

## CLI Default Session Folders

When the user omits source directory flags, the CLI will use these canonical folders:

```text
~/.codex/sessions
~/.claude/projects
```

The broader roots are intentionally not defaults:

```text
~/.codex
~/.claude
```

Those roots can contain plugin, cache, test, debug, or other JSONL files that are not normal session transcripts.

The existing override flags remain authoritative:

```bash
decision-memory ingest --codex-dir /custom/codex/sessions
decision-memory ingest --claude-dir /custom/claude/projects
decision-memory discover-sessions --codex-dir /custom/codex/sessions
decision-memory discover-sessions --claude-dir /custom/claude/projects
```

If only one flag is provided, the CLI should use that explicit folder for the provided source and the canonical default for the omitted source. This preserves the direct-command expectation while still allowing partial overrides.

If a canonical folder is missing, discovery silently skips it, matching current behavior for nonexistent explicit folders. If both folders are missing or no valid sessions are found, the command returns the existing empty result shape rather than failing.

## Progress Bar Behavior

`decision-memory ingest` will show a compact progress bar on stderr only for interactive terminal use.

Progress is enabled when:

```python
sys.stderr.isatty()
```

Progress is disabled when stderr is redirected, captured, piped, or run in non-interactive test/CI contexts.

The final command result remains JSON on stdout, unchanged.

Example progress display:

```text
Ingesting sessions  50/3000 [###---------------------------]   1.7%
```

The progress bar updates in place using carriage returns. At completion it prints the final completed state followed by a newline:

```text
Ingesting sessions  3000/3000 [##############################] 100.0%
```

No bar is needed when zero sessions are discovered; the final JSON is enough.

Progress count semantics:

- Denominator: number of discovered valid session files.
- Numerator: increments after each discovered session file is processed.
- The numerator increments regardless of whether a session has no design phase, was already ingested, produced zero claims, produced claims, or produced parse issues.

This means the bar answers: “How far through the session files am I?” It is not a count of extracted claims or LLM calls.

## Component Design

### `src/decision_memory/cli.py`

Add CLI helpers for direct command behavior:

- Resolve default Codex folder to `Path.home() / ".codex" / "sessions"` when `--codex-dir` is omitted.
- Resolve default Claude folder to `Path.home() / ".claude" / "projects"` when `--claude-dir` is omitted.
- Apply this resolution to `discover-sessions` and `ingest` only.
- Detect progress eligibility with `sys.stderr.isatty()`.
- Create a tiny stderr progress renderer for `ingest`.

The CLI can pass a progress callback into a small service hook if needed, but service functions must keep their existing no-directory behavior unless called with resolved directories by the CLI.

### `src/decision_memory/service.py`

Prefer a minimal refactor that avoids duplicating ingestion logic:

- Add an optional callback parameter to `ingest_sessions`, such as `progress_callback: Callable[[int, int], None] | None = None`.
- Materialize discovered session files once so the total is known.
- Call the callback after each session file is processed.
- Keep the default value `None`, preserving current service behavior for non-CLI callers.

This is not a service defaulting change; it is only a progress hook. If implementation can keep the hook private to CLI without duplicating logic, that is also acceptable.

### `src/decision_memory/discovery.py`

No defaulting is required in discovery. It can continue scanning only explicit directories it receives.

### README

Update CLI usage documentation to state that direct ingest scans:

```text
~/.codex/sessions
~/.claude/projects
```

Also document that custom folders can still be passed with `--codex-dir` and `--claude-dir`, and that interactive ingests show a terminal progress bar while stdout remains JSON.

## Error Handling

- Missing default folders are skipped without error.
- Invalid session JSONL files remain skipped or reported according to existing parser behavior.
- Progress rendering must be best-effort and must not affect ingestion results.
- Existing `ValidationError` and `MissingEvidenceError` CLI JSON error handling remains unchanged.
- If an exception occurs during ingest, the progress line should not corrupt stdout because progress is on stderr.

## Testing Plan

Add or update tests for:

1. `decision-memory discover-sessions` with no source flags uses `~/.codex/sessions` and `~/.claude/projects` from the CLI layer.
2. `decision-memory ingest` with no source flags uses the same canonical defaults from the CLI layer.
3. Explicit `--codex-dir` and `--claude-dir` override the corresponding defaults.
4. Providing only one source flag still defaults the omitted source to its canonical folder.
5. `ingest_sessions` service behavior remains unchanged when called directly with no source dirs.
6. No progress is emitted when stderr is not a TTY.
7. Progress is emitted to stderr when stderr is a TTY.
8. Progress output uses `current/total` semantics and reaches the total after all discovered session files are processed.
9. Final stdout remains valid JSON and keeps the existing result keys: `claims`, `issues`, `sources`, and `spans`.
10. README documents direct ingest defaults, override flags, and stderr-only interactive progress.

## Acceptance Criteria

- `decision-memory discover-sessions` finds local sessions on a typical machine without source flags.
- `decision-memory ingest` scans local sessions on a typical machine without source flags.
- `decision-memory ingest --codex-dir X --claude-dir Y` still scans exactly the requested locations.
- Interactive ingests show a compact progress bar like `50/3000` on stderr.
- Scripted use can still parse stdout as JSON without filtering progress text.
- No new dependencies are introduced.
