# Parallel Ingest and Logical Project Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `decision-memory ingest` run LLM extraction with 5 workers by default while isolating per-session failures, and add logical project-scoped `search-claims` to CLI and MCP.

**Architecture:** Keep parsing, phase detection, idempotency checks, SQLite writes, progress, and final aggregation in the main thread. Run only claim extraction in a bounded `ThreadPoolExecutor`; failed futures become per-session issues and log events. Add a public `project` selector that maps only to `sources.project_name`, never exposes filesystem paths, and threads through CLI, service, DB, and MCP.

**Tech Stack:** Python 3.12, stdlib `concurrent.futures`, stdlib `threading`, SQLite/FTS5, pytest, existing `mcp` FastMCP surface.

---

## Source Spec

Approved design: `.codex/docs/plans/2026-04-17-parallel-ingest-project-search-design.md`

## File Structure

- Modify `src/decision_memory/db.py`
  - Bump schema from 3 to 4.
  - Add `idx_sources_project_name` migration.
  - Extend `search_claims()` with optional `project` filter.
  - Join `sources` for all search result rows and return `project_name` only.
- Modify `src/decision_memory/service.py`
  - Add `max_workers=5`, `warning_callback`, and `log_path` parameters to `ingest_sessions()`.
  - Preflight OpenAI configuration once when no extractor is injected.
  - Submit extraction jobs to a thread pool and persist completed bundles on the main thread.
  - Convert per-session extraction failures into issues, structured log events, and stderr warnings.
  - Thread optional `project` through `search_claims()`.
- Create `src/decision_memory/ingest_logging.py`
  - Own JSONL ingest event logging and default log path resolution.
  - Keep logging best-effort so logging failures do not break ingest.
- Modify `src/decision_memory/cli.py`
  - Add `search-claims --project`.
  - Pass `project` to service search.
  - Add warning callback support that coexists with compact progress rendering.
- Modify `src/decision_memory/mcp_server.py`
  - Add optional `project` parameter to `tool_search_claims()` and `search_claims_tool()`.
  - Add the MCP tool hint/docstring about logical project names and worktrees. The hint must say: "Do not use filesystem paths as project identity; worktrees for the same project should share the same project memory."
- Modify `README.md`
  - Document default 5-worker ingest, recoverable per-session warnings/log path, and project-scoped search CLI/MCP behavior.
- Modify tests:
  - `tests/test_db.py` for schema v4 and project-filtered search.
  - `tests/test_service.py` for worker failure isolation, progress, logging, and default worker count.
  - `tests/test_cli.py` for CLI `--project` dispatch and stderr warnings.
  - `tests/test_mcp_tools.py` for MCP project filtering.

## Task 1: DB schema v4 and project-filtered search

**Files:**
- Modify: `src/decision_memory/db.py`
- Test: `tests/test_db.py`

- [ ] **Step 1: Write failing DB tests for project-scoped search and schema index**

Add imports near the top of `tests/test_db.py`:

```python
from decision_memory.models import EvidenceSpan, ExtractedClaim, ExtractedClaimBundle, ProjectIdentity, SessionRecord
```

Replace the existing import line that only imports `EvidenceSpan`, `ExtractedClaim`, and `ExtractedClaimBundle` with the line above.

Add this helper after `_claim()`:

```python
def _session(project_name: str, session_id: str) -> SessionRecord:
    identity = ProjectIdentity(
        project_name=project_name,
        project_path=f"/tmp/worktrees/{project_name}/{session_id}",
        git_root=f"/tmp/repos/{project_name}",
        git_branch="main",
        git_remote=None,
        project_identity_method="git_repo_name",
    )
    return SessionRecord(
        source_type="claude",
        session_id=session_id,
        session_file="tests/fixtures/claude_session_min.jsonl",
        cwd=identity.project_path,
        identity=identity,
        started_at=None,
        ended_at=None,
    )
```

Add these tests after `test_schema_v3_creates_extraction_phases_table()` and then rename that existing test in the implementation step to v4:

```python
def test_schema_v4_creates_project_name_index(db_path):
    assert db.initialize_database(db_path) == 4
    with db.connect(db_path) as conn:
        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }

    assert "idx_sources_project_name" in indexes


def test_search_claims_can_filter_by_logical_project_without_path_leak(db_path):
    db.initialize_database(db_path)
    decision_session = _session("DecisionMaker", "decision-session")
    other_session = _session("OtherProject", "other-session")
    decision_source = db.source_id_for_session(decision_session)
    other_source = db.source_id_for_session(other_session)
    decision_claim = _claim("decision-sqlite-claim")
    other_claim = _claim("other-sqlite-claim")
    decision_span = EvidenceSpan(
        "decision-span",
        decision_source,
        "assistant",
        0,
        "Use SQLite as the system of record.",
        None,
    )
    other_span = EvidenceSpan(
        "other-span",
        other_source,
        "assistant",
        0,
        "Use SQLite as the system of record.",
        None,
    )

    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(
            conn,
            decision_session,
            ExtractedClaimBundle(
                [decision_claim],
                [decision_span],
                {decision_claim.claim_id: [decision_span.span_id]},
            ),
        )
        db.ingest_claim_bundle(
            conn,
            other_session,
            ExtractedClaimBundle(
                [other_claim],
                [other_span],
                {other_claim.claim_id: [other_span.span_id]},
            ),
        )
        unscoped = db.search_claims(conn, "sqlite")
        scoped = db.search_claims(conn, "sqlite", project="DecisionMaker")
        missing = db.search_claims(conn, "sqlite", project="MissingProject")

    assert {row["claim_id"] for row in unscoped} == {
        "decision-sqlite-claim",
        "other-sqlite-claim",
    }
    assert [row["claim_id"] for row in scoped] == ["decision-sqlite-claim"]
    assert scoped[0]["project_name"] == "DecisionMaker"
    assert "project_path" not in scoped[0]
    assert missing == []
```

- [ ] **Step 2: Run DB tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest tests/test_db.py::test_schema_v4_creates_project_name_index tests/test_db.py::test_search_claims_can_filter_by_logical_project_without_path_leak -q
```

Expected: FAIL because schema version is still 3, `idx_sources_project_name` does not exist, and `db.search_claims()` does not accept `project`.

- [ ] **Step 3: Implement schema v4 and project-filtered search**

In `src/decision_memory/db.py`, change:

```python
CURRENT_SCHEMA_VERSION = 3
```

to:

```python
CURRENT_SCHEMA_VERSION = 4
```

Add this migration after `_migrate_to_v3()`:

```python
def _migrate_to_v4(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_sources_project_name ON sources(project_name)"
    )
```

In both `init_db()` and `upgrade_database()`, after the v3 migration block, add:

```python
        if version < 4:
            _migrate_to_v4(conn)
            _set_schema_version(conn, 4)
            version = 4
```

For `upgrade_database()`, use the existing `current` variable instead of `version`:

```python
    if current < 4:
        _migrate_to_v4(conn)
        _set_schema_version(conn, 4)
        current = 4
```

Replace `search_claims()` with:

```python
def search_claims(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValidationError("query must not be empty")
    project = project.strip() if project is not None else None
    if project == "":
        project = None

    project_filter = ""
    params: list[object] = [query]
    if project is not None:
        project_filter = " AND s.project_name = ?"
        params.append(project)
    params.append(limit)

    try:
        rows = conn.execute(
            f"""
            SELECT
                c.claim_id,
                c.claim_type,
                c.normalized_statement,
                c.rationale_summary,
                c.status,
                c.confidence,
                s.project_name
            FROM claims_fts f
            JOIN claims c ON c.claim_id = f.claim_id
            JOIN sources s ON s.source_id = c.source_id
            WHERE claims_fts MATCH ?{project_filter}
            ORDER BY c.claim_id ASC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
    except sqlite3.OperationalError:
        fallback_params: list[object] = [f"%{query.lower()}%"]
        if project is not None:
            fallback_params.append(project)
        fallback_params.append(limit)
        rows = conn.execute(
            f"""
            SELECT
                c.claim_id,
                c.claim_type,
                c.normalized_statement,
                c.rationale_summary,
                c.status,
                c.confidence,
                s.project_name
            FROM claims c
            JOIN sources s ON s.source_id = c.source_id
            WHERE lower(c.normalized_statement) LIKE ?{project_filter}
            ORDER BY c.claim_id ASC
            LIMIT ?
            """,
            tuple(fallback_params),
        ).fetchall()
    return [dict(row) for row in rows]
```

Update existing schema tests in `tests/test_db.py` that assert `db.SCHEMA_VERSION == 3` to assert `4` instead.

- [ ] **Step 4: Run DB tests and verify pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_db.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit DB project search foundation**

```bash
git add src/decision_memory/db.py tests/test_db.py
git commit -m "Add logical project filtering to claim search" -m "Search now joins sources so callers can scope by the logical project name without exposing filesystem paths. Schema v4 adds an index for project-name filtering while preserving unscoped search behavior.\n\nConstraint: Project paths are worktree-specific and must stay out of the public search API\nConfidence: high\nScope-risk: narrow\nTested: PYTHONPATH=src pytest tests/test_db.py -q"
```

## Task 2: Thread `project` through service, CLI, and MCP

**Files:**
- Modify: `src/decision_memory/service.py`
- Modify: `src/decision_memory/cli.py`
- Modify: `src/decision_memory/mcp_server.py`
- Test: `tests/test_cli.py`
- Test: `tests/test_mcp_tools.py`

- [ ] **Step 1: Write failing CLI and MCP tests**

In `tests/test_cli.py`, add this test near the existing `search-claims` tests:

```python
def test_cli_search_claims_passes_logical_project(monkeypatch, tmp_path, capsys):
    db_path = tmp_path / "decision-memory.db"
    db_path.touch()
    calls = []

    def _fake_search_claims(path, query, limit, project=None):
        calls.append((path, query, limit, project))
        return {"claims": []}

    monkeypatch.setattr(cli, "search_claims", _fake_search_claims)

    assert main(
        [
            "search-claims",
            "--db",
            str(db_path),
            "--query",
            "sqlite",
            "--limit",
            "7",
            "--project",
            "DecisionMaker",
        ]
    ) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {"claims": []}
    assert calls == [(db_path, "sqlite", 7, "DecisionMaker")]
```

In `tests/test_mcp_tools.py`, add this test after `test_mcp_handlers_return_stable_fields()`:

```python
def test_mcp_search_claims_accepts_project_filter(populated_db):
    search = tool_search_claims(str(populated_db), "sqlite", project="DecisionMaker")
    assert set(search.keys()) == {"claims"}
    assert search["claims"] == [] or all(
        claim["project_name"] == "DecisionMaker"
        for claim in search["claims"]
    )
```

The fixture project name may not be `DecisionMaker`; this test proves the MCP helper accepts the argument and returns a stable claims payload. Task 1 already proves DB filtering semantics.

- [ ] **Step 2: Run CLI/MCP tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py::test_cli_search_claims_passes_logical_project tests/test_mcp_tools.py::test_mcp_search_claims_accepts_project_filter -q
```

Expected: FAIL because the parser lacks `--project`, service does not accept `project`, and `tool_search_claims()` does not accept `project`.

- [ ] **Step 3: Implement service, CLI, and MCP project threading**

In `src/decision_memory/service.py`, replace `search_claims()` with:

```python
def search_claims(
    db_path: str,
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> dict[str, Any]:
    with db.connect(db_path) as conn:
        return {"claims": db.search_claims(conn, query, limit, project=project)}
```

In `src/decision_memory/cli.py`, add this parser argument after `search.add_argument("--limit", type=int, default=20)`:

```python
    search.add_argument(
        "--project",
        help="Short logical project name to search, for example DecisionMaker",
    )
```

In `src/decision_memory/cli.py`, change the search dispatch from:

```python
        return search_claims(db_path, args.query, args.limit)
```

to:

```python
        return search_claims(db_path, args.query, args.limit, project=args.project)
```

In `src/decision_memory/mcp_server.py`, replace `tool_search_claims()` with:

```python
def tool_search_claims(
    db_path: str,
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> dict:
    return search_claims(db_path, query, limit, project=project)
```

Replace the MCP tool definition with:

```python
    @app.tool()
    def search_claims_tool(
        query: str,
        limit: int = 20,
        project: str | None = None,
    ) -> dict:
        """Search persisted decision-memory claims.

        If the user asks about a specific repository or project, pass the short
        logical project name via project, for example "DecisionMaker". Do not use
        filesystem paths as project identity; worktrees for the same project
        should share the same project memory.
        """
        return tool_search_claims(db_path, query, limit, project=project)
```

- [ ] **Step 4: Run CLI/MCP tests and verify pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py::test_cli_search_claims_passes_logical_project tests/test_mcp_tools.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit CLI/MCP project selector**

```bash
git add src/decision_memory/service.py src/decision_memory/cli.py src/decision_memory/mcp_server.py tests/test_cli.py tests/test_mcp_tools.py
git commit -m "Expose logical project selection for claim search" -m "The CLI and MCP search surfaces now accept a short project name that maps to stored source project identity. This keeps worktree paths private while letting clients search the intended logical project memory.\n\nConstraint: Public API must not expose project_path because worktrees are not identity\nConfidence: high\nScope-risk: narrow\nTested: PYTHONPATH=src pytest tests/test_cli.py::test_cli_search_claims_passes_logical_project tests/test_mcp_tools.py -q"
```

## Task 3: Add ingest JSONL logging and warning callbacks

**Files:**
- Create: `src/decision_memory/ingest_logging.py`
- Modify: `src/decision_memory/service.py`
- Modify: `src/decision_memory/cli.py`
- Test: `tests/test_service.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing logging tests**

In `tests/test_service.py`, add imports at the top:

```python
from decision_memory.extract.llm import ExtractedMemoryBatch
```

If that import already exists inside a test, keep the local import until the implementation step and then remove only if ruff reports it unused.

Add this extractor class near `_write_claude_session()`:

```python
class FailingExtractor:
    def extract_window(self, window):
        raise db.ValidationError("provider returned unusable structured output")
```

Add this test near the existing ingest failure/idempotency tests:

```python
def test_ingest_sessions_records_worker_failure_issue_warning_and_jsonl_log(tmp_path):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    warnings: list[str] = []
    log_path = tmp_path / "logs" / "ingest.jsonl"

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=FailingExtractor(),
        warning_callback=warnings.append,
        log_path=log_path,
        max_workers=1,
    )

    assert result["sources"] == 0
    assert result["claims"] == 0
    assert result["spans"] == 0
    assert len(result["issues"]) == 1
    assert "design.jsonl" in result["issues"][0]
    assert "provider returned unusable structured output" in result["issues"][0]
    assert warnings == result["issues"]
    event = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert event["level"] == "warning"
    assert event["event"] == "ingest_session_failed"
    assert event["session_file"].endswith("design.jsonl")
    assert event["project_name"] == "demo"
    assert event["phase"] == "design"
    assert event["error_type"] == "ValidationError"
    assert "provider returned unusable structured output" in event["error_message"]
    assert "traceback" in event
```

In `tests/test_cli.py`, add this test near progress tests:

```python
def test_cli_ingest_prints_warnings_to_stderr_without_success_spam(monkeypatch, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    def _fake_ingest(*args, warning_callback=None, progress_callback=None, **kwargs):
        assert warning_callback is not None
        warning_callback("ingest failed for /tmp/session.jsonl: provider timeout")
        if progress_callback is not None:
            progress_callback(1, 1)
        return {"sources": 0, "claims": 0, "spans": 0, "issues": ["ingest failed"]}

    monkeypatch.setattr(cli, "ingest_sessions", _fake_ingest)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    assert "warning: ingest failed for /tmp/session.jsonl: provider timeout" in captured.err
    assert "sources" in captured.out
```

- [ ] **Step 2: Run logging tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_records_worker_failure_issue_warning_and_jsonl_log tests/test_cli.py::test_cli_ingest_prints_warnings_to_stderr_without_success_spam -q
```

Expected: FAIL because `ingest_sessions()` does not accept `warning_callback`, `log_path`, or `max_workers`, and CLI does not pass a warning callback.

- [ ] **Step 3: Create logging helper**

Create `src/decision_memory/ingest_logging.py`:

```python
from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .extract.phases import PhaseWindow
from .models import Transcript


def default_ingest_log_path() -> Path:
    return config.app_dir() / "logs" / "ingest.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def session_failure_event(
    *,
    transcript: Transcript,
    phase: PhaseWindow | None,
    error: BaseException,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "timestamp": _utc_now(),
        "level": "warning",
        "event": "ingest_session_failed",
        "source_type": transcript.session.source_type,
        "session_file": transcript.session.session_file,
        "session_id": transcript.session.session_id,
        "project_name": transcript.session.identity.project_name,
        "phase": phase.phase if phase is not None else None,
        "phase_start_index": phase.phase_start_index if phase is not None else None,
        "phase_end_index": phase.phase_end_index if phase is not None else None,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    return event


def append_jsonl_event(event: dict[str, Any], log_path: str | Path | None = None) -> None:
    path = Path(log_path) if log_path is not None else default_ingest_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    except OSError:
        return
```

- [ ] **Step 4: Add warning callback support to CLI**

In `src/decision_memory/cli.py`, add this function after `_progress_callback_for_stream()`:

```python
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
```

In the ingest dispatch in `run_command()`, change the call to `ingest_sessions()` to include:

```python
                warning_callback=_warning_callback_for_stream(sys.stderr, progress_reporter),
```

The full argument block should be:

```python
            return ingest_sessions(
                db_path,
                claude_dir=claude_dir,
                codex_dir=codex_dir,
                progress_callback=(
                    progress_reporter.update if progress_reporter is not None else None
                ),
                warning_callback=_warning_callback_for_stream(sys.stderr, progress_reporter),
            )
```

- [ ] **Step 5: Add service parameters and failure logging helper without parallelism yet**

In `src/decision_memory/service.py`, add imports:

```python
from .ingest_logging import append_jsonl_event, session_failure_event
```

Update type aliases:

```python
ProgressCallback = Callable[[int, int], None]
WarningCallback = Callable[[str], None]
```

Update `ingest_sessions()` signature to accept the new parameters while leaving the loop sequential for this task:

```python
def ingest_sessions(
    db_path: str,
    *,
    claude_dir: str | None = None,
    codex_dir: str | None = None,
    extractor: MemoryExtractor | None = None,
    progress_callback: ProgressCallback | None = None,
    warning_callback: WarningCallback | None = None,
    log_path: str | Path | None = None,
    max_workers: int = 5,
) -> dict[str, Any]:
```

Inside the extraction/persist block, catch per-session exceptions around `extract_claims()` and `db.ingest_claim_bundle()`:

```python
                try:
                    bundle = extract_claims(phase_transcript, extractor=extractor, phase_window=phase)
                    counts = db.ingest_claim_bundle(conn, transcript.session, bundle, phase_window=phase)
                except Exception as exc:
                    issue = f"ingest failed for {path}: {exc}"
                    totals["issues"].append(issue)
                    append_jsonl_event(
                        session_failure_event(transcript=transcript, phase=phase, error=exc),
                        log_path=log_path,
                    )
                    if warning_callback is not None:
                        warning_callback(issue)
                    continue
```

Keep the existing totals increment after the `try` block:

```python
                totals["sources"] += counts["sources"]
                totals["claims"] += counts["claims"]
                totals["spans"] += counts["spans"]
```

- [ ] **Step 6: Run logging tests and verify pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_records_worker_failure_issue_warning_and_jsonl_log tests/test_cli.py::test_cli_ingest_prints_warnings_to_stderr_without_success_spam -q
```

Expected: PASS.

- [ ] **Step 7: Commit logging foundation**

```bash
git add src/decision_memory/ingest_logging.py src/decision_memory/service.py src/decision_memory/cli.py tests/test_service.py tests/test_cli.py
git commit -m "Record recoverable ingest session failures" -m "Per-session extraction failures now become issues, stderr warnings, and structured JSONL events instead of aborting the whole ingest run. The logging helper is best-effort so diagnostics never become a new failure mode.\n\nConstraint: Operators need enough detail to investigate failed sessions after long ingests\nConfidence: high\nScope-risk: moderate\nTested: PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_records_worker_failure_issue_warning_and_jsonl_log tests/test_cli.py::test_cli_ingest_prints_warnings_to_stderr_without_success_spam -q"
```

## Task 4: Parallelize extraction with 5 default workers

**Files:**
- Modify: `src/decision_memory/service.py`
- Test: `tests/test_service.py`

- [ ] **Step 1: Write failing concurrency tests**

In `tests/test_service.py`, add imports:

```python
import threading
```

Add this class near `FailingExtractor`:

```python
class CountingExecutor:
    seen_max_workers: list[int | None] = []

    def __init__(self, max_workers=None):
        self.max_workers = max_workers
        self.submitted = []
        type(self).seen_max_workers.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future

        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        self.submitted.append(future)
        return future
```

Add these tests:

```python
def test_ingest_sessions_uses_five_workers_by_default(tmp_path, memory_extractor, monkeypatch):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    CountingExecutor.seen_max_workers = []
    monkeypatch.setattr(service, "ThreadPoolExecutor", CountingExecutor)

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=memory_extractor,
    )

    assert result["claims"] == 1
    assert CountingExecutor.seen_max_workers == [5]


def test_ingest_sessions_progress_counts_skipped_success_and_failed_sessions(
    tmp_path,
    memory_extractor,
):
    class SelectiveExtractor:
        def extract_window(self, window):
            if any("provider should fail" in message.text for message in window.messages):
                raise db.ValidationError("provider should fail this session")
            return memory_extractor.extract_window(window)

    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(session_dir / "plain.jsonl", [("user", "ordinary chat")])
    _write_claude_session(
        session_dir / "success.jsonl",
        [
            ("user", "$brainstorming success"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    _write_claude_session(
        session_dir / "failed.jsonl",
        [
            ("user", "$brainstorming failure"),
            ("assistant", "provider should fail"),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    progress_events: list[tuple[int, int]] = []

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=SelectiveExtractor(),
        progress_callback=lambda current, total: progress_events.append((current, total)),
        max_workers=2,
    )

    assert result["claims"] == 1
    assert len(result["issues"]) == 1
    assert "provider should fail this session" in result["issues"][0]
    assert progress_events[-1] == (3, 3)
    assert len(progress_events) == 3
```

- [ ] **Step 2: Run concurrency tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_uses_five_workers_by_default tests/test_service.py::test_ingest_sessions_progress_counts_skipped_success_and_failed_sessions -q
```

Expected: FAIL because service is still sequential and does not use `ThreadPoolExecutor`.

- [ ] **Step 3: Implement extraction job dataclasses and preflight**

In `src/decision_memory/service.py`, add imports:

```python
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from threading import Lock

from .extract.llm import MemoryExtractor, OpenAIExtractor
from .extract.phases import PhaseWindow
from .models import ExtractedClaimBundle, QueryOption, Transcript, to_dict
```

Replace the existing `from .extract.llm import MemoryExtractor` and `from .models import QueryOption, to_dict` imports with the combined imports above.

Add these dataclasses after `_parse_session()`:

```python
@dataclass(slots=True)
class ExtractionJob:
    source_type: str
    path: Path
    transcript: Transcript
    phase: PhaseWindow
    phase_transcript: Transcript


@dataclass(slots=True)
class ExtractionSuccess:
    job: ExtractionJob
    bundle: ExtractedClaimBundle
```

Add helper functions after the dataclasses:

```python
def _validate_extraction_configuration(extractor: MemoryExtractor | None) -> None:
    if extractor is None:
        OpenAIExtractor.from_env()


def _extract_job(
    job: ExtractionJob,
    *,
    extractor: MemoryExtractor | None,
    extractor_lock: Lock | None,
) -> ExtractionSuccess:
    if extractor is not None and extractor_lock is not None:
        with extractor_lock:
            bundle = extract_claims(
                job.phase_transcript,
                extractor=extractor,
                phase_window=job.phase,
            )
    else:
        bundle = extract_claims(job.phase_transcript, extractor=extractor, phase_window=job.phase)
    return ExtractionSuccess(job=job, bundle=bundle)
```

- [ ] **Step 4: Replace `ingest_sessions()` loop with parallel extraction**

Replace the body of `ingest_sessions()` after `session_files` and `total_sessions` are computed with this structure:

```python
    _validate_extraction_configuration(extractor)
    completed_sessions = 0
    extractor_lock = Lock() if extractor is not None else None

    def mark_progress() -> None:
        nonlocal completed_sessions
        completed_sessions += 1
        if progress_callback is not None:
            progress_callback(completed_sessions, total_sessions)

    def record_failure(job: ExtractionJob, error: BaseException) -> None:
        issue = f"ingest failed for {job.path}: {error}"
        totals["issues"].append(issue)
        append_jsonl_event(
            session_failure_event(transcript=job.transcript, phase=job.phase, error=error),
            log_path=log_path,
        )
        if warning_callback is not None:
            warning_callback(issue)

    with db.connect(db_path) as conn:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
            futures: dict[Future[ExtractionSuccess], ExtractionJob] = {}
            for source_type, path in session_files:
                try:
                    transcript = _parse_session(source_type, path)
                    totals["issues"].extend(transcript.issues)
                    phase = detect_design_phase(transcript)
                    if phase is None:
                        mark_progress()
                        continue
                    if db.extraction_phase_exists_for_session(conn, transcript.session, phase):
                        mark_progress()
                        continue
                    phase_transcript = slice_transcript_to_phase(transcript, phase)
                    job = ExtractionJob(source_type, path, transcript, phase, phase_transcript)
                    future = executor.submit(
                        _extract_job,
                        job,
                        extractor=extractor,
                        extractor_lock=extractor_lock,
                    )
                    futures[future] = job
                except Exception as exc:
                    placeholder_phase = None
                    try:
                        transcript_for_log = transcript
                    except UnboundLocalError:
                        raise
                    issue = f"ingest failed for {path}: {exc}"
                    totals["issues"].append(issue)
                    append_jsonl_event(
                        session_failure_event(
                            transcript=transcript_for_log,
                            phase=placeholder_phase,
                            error=exc,
                        ),
                        log_path=log_path,
                    )
                    if warning_callback is not None:
                        warning_callback(issue)
                    mark_progress()

            for future in as_completed(futures):
                job = futures[future]
                try:
                    success = future.result()
                    counts = db.ingest_claim_bundle(
                        conn,
                        success.job.transcript.session,
                        success.bundle,
                        phase_window=success.job.phase,
                    )
                except Exception as exc:
                    record_failure(job, exc)
                else:
                    totals["sources"] += counts["sources"]
                    totals["claims"] += counts["claims"]
                    totals["spans"] += counts["spans"]
                finally:
                    mark_progress()
    return totals
```

Then simplify the parse-exception path so it never references an unbound transcript. Replace that `except Exception as exc:` block inside the submit loop with this narrower block:

```python
                except Exception as exc:
                    issue = f"ingest failed for {path}: {exc}"
                    totals["issues"].append(issue)
                    if warning_callback is not None:
                        warning_callback(issue)
                    mark_progress()
```

This means parse/setup failures still show in final issues/stderr; extraction jobs have full structured JSONL because they have transcript identity.

- [ ] **Step 5: Run concurrency tests and verify pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_uses_five_workers_by_default tests/test_service.py::test_ingest_sessions_progress_counts_skipped_success_and_failed_sessions tests/test_service.py::test_ingest_sessions_records_worker_failure_issue_warning_and_jsonl_log -q
```

Expected: PASS.

- [ ] **Step 6: Run all service tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit parallel ingest**

```bash
git add src/decision_memory/service.py tests/test_service.py
git commit -m "Parallelize ingest extraction without concurrent SQLite writes" -m "Ingest now schedules eligible extraction work through a bounded thread pool with five workers by default while preserving main-thread database persistence. Per-session failures are isolated and progress counts every discovered session exactly once.\n\nConstraint: SQLite writes must remain single-threaded to avoid lock contention\nRejected: Worker-owned DB writes | would require lock retry policy and weakens current idempotency reasoning\nConfidence: high\nScope-risk: moderate\nTested: PYTHONPATH=src pytest tests/test_service.py -q"
```

## Task 5: Update docs and package-facing behavior tests

**Files:**
- Modify: `README.md`
- Modify: `tests/test_ci_workflow.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write failing documentation expectation test**

In `tests/test_ci_workflow.py`, add expected command/docs phrases to the existing documentation smoke test. If the test uses a list of README snippets, add these exact strings:

```python
"decision-memory search-claims --query sqlite --project DecisionMaker",
"Ingest uses up to 5 extraction workers by default",
"~/.local/share/decision-memory/logs/ingest.jsonl",
```

If there is no list, add this test:

```python
def test_readme_documents_parallel_ingest_and_project_search():
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "Ingest uses up to 5 extraction workers by default" in readme
    assert "~/.local/share/decision-memory/logs/ingest.jsonl" in readme
    assert "decision-memory search-claims --query sqlite --project DecisionMaker" in readme
```

- [ ] **Step 2: Run documentation test and verify failure**

Run:

```bash
PYTHONPATH=src pytest tests/test_ci_workflow.py -q
```

Expected: FAIL until README is updated.

- [ ] **Step 3: Update README ingest and search sections**

In `README.md`, after the paragraph that explains the interactive progress bar, add:

```markdown
Ingest uses up to 5 extraction workers by default. Parsing, phase detection,
idempotency checks, SQLite writes, progress accounting, and final aggregation stay
in the main process; only LLM-backed extraction work runs concurrently. A failed
session extraction is recorded as an issue and does not stop the rest of the ingest.
Warnings are printed to stderr, and structured investigation events are appended to
`~/.local/share/decision-memory/logs/ingest.jsonl`.
```

In the query commands section, change the examples to include project-scoped search:

````markdown
Query commands continue to read only local SQLite data after ingestion:

```bash
decision-memory search-claims --query sqlite
decision-memory search-claims --query sqlite --project DecisionMaker
decision-memory inspect-claim --claim-id <claim-id>
decision-memory delegate-query --question "Which storage should I use?" --options-json '[{"option_id":"sqlite","label":"SQLite","features":["sqlite","local"]},{"option_id":"postgres","label":"Postgres","features":["postgres","server"]}]'
decision-memory explain-choice --question "Why sqlite?" --options-json '[{"option_id":"sqlite","label":"SQLite","features":["sqlite","local"]},{"option_id":"postgres","label":"Postgres","features":["postgres","server"]}]'
```

Use `--project <name>` when you want to search one logical project memory. The
project name comes from the stored session project identity and intentionally does
not use filesystem paths, so main checkouts and worktrees for the same project share
the same memory scope.
````

In the MCP usage section, update the tool list entry from:

```markdown
- `search_claims_tool(query, limit=20)`
```

to:

```markdown
- `search_claims_tool(query, limit=20, project=None)` — pass a short logical project name such as `DecisionMaker` when the user asks about one repository/project; do not use worktree filesystem paths as project identity.
```

- [ ] **Step 4: Run documentation and targeted behavior tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_ci_workflow.py tests/test_cli.py tests/test_mcp_tools.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit docs update**

```bash
git add README.md tests/test_ci_workflow.py tests/test_cli.py
git commit -m "Document parallel ingest and logical project search" -m "README now explains the default ingest worker model, recoverable warning logs, and project-scoped claim search for CLI and MCP clients.\n\nConstraint: Project scope is a logical name, not a path, because worktrees share memory\nConfidence: high\nScope-risk: narrow\nTested: PYTHONPATH=src pytest tests/test_ci_workflow.py tests/test_cli.py tests/test_mcp_tools.py -q"
```

## Task 6: Final verification and cleanup

**Files:**
- Verify all modified files.
- No new source files beyond `src/decision_memory/ingest_logging.py`.

- [ ] **Step 1: Run ruff**

Run:

```bash
ruff check .
```

Expected: PASS. If import ordering fails, run `ruff check . --fix`, review the diff, then rerun `ruff check .`.

- [ ] **Step 2: Run full test suite**

Run:

```bash
PYTHONPATH=src pytest -q
```

Expected: PASS.

- [ ] **Step 3: Inspect final diff for public path leaks**

Run:

```bash
git grep -n "project_path" -- src tests README.md
```

Expected: existing internal DB/discovery references are allowed; no CLI flag, MCP argument, README command, or search result assertion should expose public `project_path`.

- [ ] **Step 4: Inspect commit history**

Run:

```bash
git log --oneline --decorate origin/main..HEAD
```

Expected: commits for DB search foundation, CLI/MCP project selector, ingest failure logging, parallel ingest, and docs.

- [ ] **Step 5: Commit any verification-only fixes**

If Step 1 or Step 2 required fixes, commit them:

```bash
git add <fixed-files>
git commit -m "Stabilize parallel ingest project search implementation" -m "Final verification fixes import ordering or test expectations without changing the approved behavior.\n\nConfidence: high\nScope-risk: narrow\nTested: ruff check .; PYTHONPATH=src pytest -q"
```

If no fixes were needed, do not create an empty commit.

- [ ] **Step 6: Report completion evidence**

Prepare a final implementation report with:

- changed files
- simplifications made
- verification commands and outputs
- remaining risks
- PR/branch status

