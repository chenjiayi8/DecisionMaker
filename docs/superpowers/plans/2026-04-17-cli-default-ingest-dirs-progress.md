# CLI Default Ingest Directories and Progress Bar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make direct `decision-memory ingest` and `decision-memory discover-sessions` use canonical Codex/Claude session folders by default, and show a TTY-only stderr progress bar during ingest.

**Architecture:** Keep directory defaulting in the CLI layer only. Add a minimal optional progress callback hook to `service.ingest_sessions()` so the CLI can render progress without duplicating ingestion logic, while direct service callers keep current no-directory behavior. Implement the progress bar with the standard library only and keep final JSON on stdout unchanged.

**Tech Stack:** Python 3.12, argparse CLI, pathlib, sys.stderr TTY detection, pytest, ruff.

---

## Scope Check

The spec covers one cohesive CLI usability improvement: default session folders and progress feedback for direct ingest. It does not require decomposition into independent specs. Implementation should be done in small commits: CLI defaults, service progress hook, CLI progress rendering, docs, final verification.

No new dependencies are introduced; use only the Python standard library for progress rendering. Do not change ingestion extraction rules, phase detection, database schema, MCP tools, or service no-directory discovery behavior.

## File Structure

- Modify `src/decision_memory/cli.py`
  - Add call-time default path helpers for `~/.codex/sessions` and `~/.claude/projects`.
  - Resolve omitted source directory flags for `discover-sessions` and `ingest` only.
  - Add a tiny stderr progress-bar renderer.
  - Enable progress only when `sys.stderr.isatty()` is true.
- Modify `src/decision_memory/service.py`
  - Add an optional `progress_callback` argument to `ingest_sessions()`.
  - Materialize discovered sessions once to know `total`.
  - Notify callback after each discovered session file is processed.
  - Preserve current service behavior when no dirs are passed.
- Modify `tests/test_cli.py`
  - Add CLI default-directory tests.
  - Add CLI override tests.
  - Add non-TTY and TTY progress tests.
- Modify `tests/test_service.py`
  - Add service callback test.
  - Add service no-directory behavior regression test.
- Modify `tests/test_ci_workflow.py`
  - Add README expectations for default folders, override flags, and stderr progress.
- Modify `README.md`
  - Document direct ingest/discover defaults.
  - Document override flags.
  - Document stderr-only interactive progress with stdout JSON preserved.

---

### Task 1: Pin CLI default source-directory behavior

**Files:**
- Modify: `tests/test_cli.py`
- Modify: `src/decision_memory/cli.py`

- [ ] **Step 1: Add CLI default and override tests**

In `tests/test_cli.py`, update the import block from:

```python
import json
from pathlib import Path

import pytest

from decision_memory import config, db
from decision_memory.cli import main
```

to:

```python
import json
from pathlib import Path

import pytest

from decision_memory import cli, config, db
from decision_memory.cli import main
```

Add this helper after `_FakeClient`:

```python
def _copy_fixture_sessions(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = Path(__file__).parent / "fixtures"
    for source in fixtures_dir.glob("*.jsonl"):
        (target_dir / source.name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
```

Add these tests after `_isolated_cli_environment`:

```python
def test_cli_discover_sessions_defaults_to_canonical_session_dirs(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert main(["discover-sessions"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert codex_sessions / "codex_session_min.jsonl" in session_files
    assert claude_projects / "claude_session_min.jsonl" in session_files


def test_cli_discover_sessions_explicit_dirs_override_defaults(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    default_codex_sessions = home / ".codex" / "sessions"
    default_claude_projects = home / ".claude" / "projects"
    explicit_codex_sessions = tmp_path / "explicit-codex"
    explicit_claude_projects = tmp_path / "explicit-claude"
    _copy_fixture_sessions(default_codex_sessions)
    _copy_fixture_sessions(default_claude_projects)
    _copy_fixture_sessions(explicit_codex_sessions)
    _copy_fixture_sessions(explicit_claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert (
        main(
            [
                "discover-sessions",
                "--codex-dir",
                str(explicit_codex_sessions),
                "--claude-dir",
                str(explicit_claude_projects),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert explicit_codex_sessions / "codex_session_min.jsonl" in session_files
    assert explicit_claude_projects / "claude_session_min.jsonl" in session_files
    assert default_codex_sessions / "codex_session_min.jsonl" not in session_files
    assert default_claude_projects / "claude_session_min.jsonl" not in session_files


def test_cli_discover_sessions_partial_override_defaults_only_omitted_source(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    default_codex_sessions = home / ".codex" / "sessions"
    default_claude_projects = home / ".claude" / "projects"
    explicit_codex_sessions = tmp_path / "explicit-codex"
    _copy_fixture_sessions(default_codex_sessions)
    _copy_fixture_sessions(default_claude_projects)
    _copy_fixture_sessions(explicit_codex_sessions)
    monkeypatch.setenv("HOME", str(home))

    assert (
        main(["discover-sessions", "--codex-dir", str(explicit_codex_sessions)])
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert explicit_codex_sessions / "codex_session_min.jsonl" in session_files
    assert default_claude_projects / "claude_session_min.jsonl" in session_files
    assert default_codex_sessions / "codex_session_min.jsonl" not in session_files
```

- [ ] **Step 2: Run the new CLI discovery tests and verify they fail**

Run:

```bash
pytest tests/test_cli.py::test_cli_discover_sessions_defaults_to_canonical_session_dirs tests/test_cli.py::test_cli_discover_sessions_explicit_dirs_override_defaults tests/test_cli.py::test_cli_discover_sessions_partial_override_defaults_only_omitted_source -q
```

Expected result: at least the default and partial override tests fail because omitted dirs still pass through as `None`.

- [ ] **Step 3: Implement CLI-only default path resolution**

In `src/decision_memory/cli.py`, add this import:

```python
from pathlib import Path
```

Add these helpers after the imports and before `_parser()`:

```python
def _default_codex_sessions_dir() -> str:
    return str(Path.home() / ".codex" / "sessions")


def _default_claude_projects_dir() -> str:
    return str(Path.home() / ".claude" / "projects")


def _resolve_cli_session_dirs(args: argparse.Namespace) -> tuple[str, str]:
    claude_dir = args.claude_dir or _default_claude_projects_dir()
    codex_dir = args.codex_dir or _default_codex_sessions_dir()
    return claude_dir, codex_dir
```

Update the `discover-sessions` branch in `run_command()` from:

```python
if args.command == "discover-sessions":
    return {"sessions": discover_sessions(claude_dir=args.claude_dir, codex_dir=args.codex_dir)}
```

to:

```python
if args.command == "discover-sessions":
    claude_dir, codex_dir = _resolve_cli_session_dirs(args)
    return {"sessions": discover_sessions(claude_dir=claude_dir, codex_dir=codex_dir)}
```

Update the `ingest` branch from:

```python
if args.command == "ingest":
    db_path = config.resolve_db_path(args.db, must_exist=False)
    return ingest_sessions(db_path, claude_dir=args.claude_dir, codex_dir=args.codex_dir)
```

to:

```python
if args.command == "ingest":
    db_path = config.resolve_db_path(args.db, must_exist=False)
    claude_dir, codex_dir = _resolve_cli_session_dirs(args)
    return ingest_sessions(db_path, claude_dir=claude_dir, codex_dir=codex_dir)
```

- [ ] **Step 4: Run the CLI default tests and verify they pass**

Run:

```bash
pytest tests/test_cli.py::test_cli_discover_sessions_defaults_to_canonical_session_dirs tests/test_cli.py::test_cli_discover_sessions_explicit_dirs_override_defaults tests/test_cli.py::test_cli_discover_sessions_partial_override_defaults_only_omitted_source -q
```

Expected result: all three tests pass.

- [ ] **Step 5: Commit CLI default directory behavior**

Run:

```bash
git add src/decision_memory/cli.py tests/test_cli.py
git commit -m "Make direct discovery use local session defaults" -m "The CLI now resolves omitted Codex and Claude session directories to the canonical local folders so direct discover-sessions and ingest commands scan expected user data without changing service-level no-directory semantics.\n\nConstraint: User requested Approach A, keeping defaulting in the CLI rather than service/API behavior.\nRejected: Broad ~/.codex and ~/.claude scans | those roots include plugin, cache, test, and debug JSONL files.\nConfidence: high\nScope-risk: narrow\nTested: pytest tests/test_cli.py::test_cli_discover_sessions_defaults_to_canonical_session_dirs tests/test_cli.py::test_cli_discover_sessions_explicit_dirs_override_defaults tests/test_cli.py::test_cli_discover_sessions_partial_override_defaults_only_omitted_source -q"
```

---

### Task 2: Add service progress callback without changing service defaults

**Files:**
- Modify: `tests/test_service.py`
- Modify: `src/decision_memory/service.py`

- [ ] **Step 1: Add service progress and no-default regression tests**

In `tests/test_service.py`, add these tests after `test_ingest_sessions_allows_data_ingest_on_main_branch`:

```python
def test_ingest_sessions_without_dirs_still_scans_no_sources(tmp_path, memory_extractor):
    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        extractor=memory_extractor,
    )

    assert result == {"sources": 0, "claims": 0, "spans": 0, "issues": []}


def test_ingest_sessions_progress_callback_counts_discovered_sessions(
    tmp_path,
    memory_extractor,
):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "a_plain.jsonl",
        [
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
        ],
    )
    _write_claude_session(
        session_dir / "b_design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    progress_events: list[tuple[int, int]] = []

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=memory_extractor,
        progress_callback=lambda current, total: progress_events.append((current, total)),
    )

    assert result["claims"] == 1
    assert progress_events == [(1, 2), (2, 2)]
```

- [ ] **Step 2: Run the service tests and verify callback test fails**

Run:

```bash
pytest tests/test_service.py::test_ingest_sessions_without_dirs_still_scans_no_sources tests/test_service.py::test_ingest_sessions_progress_callback_counts_discovered_sessions -q
```

Expected result: the no-dir regression passes and the callback test fails because `ingest_sessions()` does not accept `progress_callback` yet.

- [ ] **Step 3: Implement the optional service progress callback**

In `src/decision_memory/service.py`, update the imports from:

```python
from typing import Any
```

to:

```python
from collections.abc import Callable
from pathlib import Path
from typing import Any
```

Add this type alias after the imports:

```python
ProgressCallback = Callable[[int, int], None]
```

Update `_parse_session` from:

```python
def _parse_session(source_type: str, path):
```

to:

```python
def _parse_session(source_type: str, path: Path):
```

Update the `ingest_sessions()` signature from:

```python
def ingest_sessions(
    db_path: str,
    *,
    claude_dir: str | None = None,
    codex_dir: str | None = None,
    extractor: MemoryExtractor | None = None,
) -> dict[str, Any]:
```

to:

```python
def ingest_sessions(
    db_path: str,
    *,
    claude_dir: str | None = None,
    codex_dir: str | None = None,
    extractor: MemoryExtractor | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
```

Replace the start of the function body from:

```python
    db.initialize_database(db_path)
    totals = {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    with db.connect(db_path) as conn:
        for source_type, path in discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir):
            transcript = _parse_session(source_type, path)
            totals["issues"].extend(transcript.issues)
            phase = detect_design_phase(transcript)
            if phase is None:
                continue
            if db.extraction_phase_exists_for_session(conn, transcript.session, phase):
                continue
            phase_transcript = slice_transcript_to_phase(transcript, phase)
            bundle = extract_claims(phase_transcript, extractor=extractor, phase_window=phase)
            counts = db.ingest_claim_bundle(conn, transcript.session, bundle, phase_window=phase)
            totals["sources"] += counts["sources"]
            totals["claims"] += counts["claims"]
            totals["spans"] += counts["spans"]
    return totals
```

with:

```python
    db.initialize_database(db_path)
    totals = {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    session_files = discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir)
    total_sessions = len(session_files)
    with db.connect(db_path) as conn:
        for index, (source_type, path) in enumerate(session_files, start=1):
            try:
                transcript = _parse_session(source_type, path)
                totals["issues"].extend(transcript.issues)
                phase = detect_design_phase(transcript)
                if phase is None:
                    continue
                if db.extraction_phase_exists_for_session(conn, transcript.session, phase):
                    continue
                phase_transcript = slice_transcript_to_phase(transcript, phase)
                bundle = extract_claims(phase_transcript, extractor=extractor, phase_window=phase)
                counts = db.ingest_claim_bundle(conn, transcript.session, bundle, phase_window=phase)
                totals["sources"] += counts["sources"]
                totals["claims"] += counts["claims"]
                totals["spans"] += counts["spans"]
            finally:
                if progress_callback is not None:
                    progress_callback(index, total_sessions)
    return totals
```

The `finally` block ensures a discovered session increments the bar even when the loop skips it because it has no design phase or was already recorded. If ingestion raises an exception for a session, stderr progress may show that the session was reached, while stdout remains controlled by existing CLI error handling.

- [ ] **Step 4: Run the service callback tests and verify they pass**

Run:

```bash
pytest tests/test_service.py::test_ingest_sessions_without_dirs_still_scans_no_sources tests/test_service.py::test_ingest_sessions_progress_callback_counts_discovered_sessions -q
```

Expected result: both tests pass.

- [ ] **Step 5: Commit service progress hook**

Run:

```bash
git add src/decision_memory/service.py tests/test_service.py
git commit -m "Expose ingest progress without changing service discovery" -m "The ingest service now accepts an optional progress callback and materializes discovered sessions once to report current/total progress, while direct service calls without directories still scan no sources.\n\nConstraint: Progress is needed for CLI UX, but the user chose CLI-only directory defaults.\nRejected: Moving canonical directory defaults into service | would alter service/API no-directory semantics outside the requested CLI behavior.\nConfidence: high\nScope-risk: narrow\nTested: pytest tests/test_service.py::test_ingest_sessions_without_dirs_still_scans_no_sources tests/test_service.py::test_ingest_sessions_progress_callback_counts_discovered_sessions -q"
```

---

### Task 3: Add TTY-only CLI progress bar

**Files:**
- Modify: `tests/test_cli.py`
- Modify: `src/decision_memory/cli.py`

- [ ] **Step 1: Add CLI progress tests**

In `tests/test_cli.py`, update imports from:

```python
import json
from pathlib import Path
```

to:

```python
import io
import json
from pathlib import Path
```

Add this helper class after `_copy_fixture_sessions`:

```python
class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True
```

Add these tests after the three CLI discovery default tests from Task 1:

```python
def test_cli_ingest_defaults_to_canonical_dirs_without_progress_when_not_tty(
    monkeypatch, tmp_path, capsys
):
    assert main(["setup-local", "--non-interactive"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))
    created_clients = []
    seen_models = []

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert captured.err == ""
    assert payload["sources"] == 2
    assert created_clients == [
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
    ]


def test_cli_ingest_renders_tty_progress_to_stderr(monkeypatch, tmp_path, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))
    progress_stream = _TTYBuffer()
    monkeypatch.setattr(cli.sys, "stderr", progress_stream)
    seen_models = []

    def _fake_openai(**kwargs):
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    progress = progress_stream.getvalue()
    assert payload["sources"] == 2
    assert "\rIngesting sessions" in progress
    assert "1/2" in progress
    assert "2/2" in progress
    assert "100.0%" in progress
    assert progress.endswith("\n")
    assert captured.err == ""
```

- [ ] **Step 2: Run the progress tests and verify they fail**

Run:

```bash
pytest tests/test_cli.py::test_cli_ingest_defaults_to_canonical_dirs_without_progress_when_not_tty tests/test_cli.py::test_cli_ingest_renders_tty_progress_to_stderr -q
```

Expected result: the non-TTY default ingest may pass after Task 1, but the TTY progress test fails because the CLI does not render progress yet.

- [ ] **Step 3: Implement the CLI progress renderer**

In `src/decision_memory/cli.py`, update imports from:

```python
import argparse
import json
from pathlib import Path
```

to:

```python
import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO
```

Add this type alias after imports:

```python
ProgressCallback = Callable[[int, int], None]
```

Add these helpers after `_resolve_cli_session_dirs()`:

```python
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


def _progress_callback_for_stream(stream: TextIO) -> ProgressCallback | None:
    if not stream.isatty():
        return None

    def update(current: int, total: int) -> None:
        _render_progress_bar(current, total, stream=stream)

    return update
```

Update the `ingest` branch in `run_command()` from Task 1 implementation:

```python
if args.command == "ingest":
    db_path = config.resolve_db_path(args.db, must_exist=False)
    claude_dir, codex_dir = _resolve_cli_session_dirs(args)
    return ingest_sessions(db_path, claude_dir=claude_dir, codex_dir=codex_dir)
```

to:

```python
if args.command == "ingest":
    db_path = config.resolve_db_path(args.db, must_exist=False)
    claude_dir, codex_dir = _resolve_cli_session_dirs(args)
    progress_callback = _progress_callback_for_stream(sys.stderr)
    return ingest_sessions(
        db_path,
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        progress_callback=progress_callback,
    )
```

- [ ] **Step 4: Run the progress tests and verify they pass**

Run:

```bash
pytest tests/test_cli.py::test_cli_ingest_defaults_to_canonical_dirs_without_progress_when_not_tty tests/test_cli.py::test_cli_ingest_renders_tty_progress_to_stderr -q
```

Expected result: both tests pass.

- [ ] **Step 5: Commit CLI progress rendering**

Run:

```bash
git add src/decision_memory/cli.py tests/test_cli.py
git commit -m "Show interactive ingest progress on stderr" -m "Direct CLI ingests now attach a TTY-only progress callback that renders current/total session processing to stderr while leaving stdout as final JSON for scripts.\n\nConstraint: The user requested a compact 50/3000-style progress bar, not one line per file.\nRejected: tqdm/rich dependency | a small standard-library renderer is enough and avoids a new runtime dependency.\nConfidence: high\nScope-risk: narrow\nTested: pytest tests/test_cli.py::test_cli_ingest_defaults_to_canonical_dirs_without_progress_when_not_tty tests/test_cli.py::test_cli_ingest_renders_tty_progress_to_stderr -q"
```

---

### Task 4: Document direct ingest defaults and progress

**Files:**
- Modify: `README.md`
- Modify: `tests/test_ci_workflow.py`

- [ ] **Step 1: Add README regression expectations**

In `tests/test_ci_workflow.py`, update the expected string tuple inside `test_readme_documents_local_production_commands()` to include these strings near the existing `"decision-memory ingest"` expectation:

```python
        "~/.codex/sessions",
        "~/.claude/projects",
        "--codex-dir",
        "--claude-dir",
        "progress bar on stderr",
        "stdout remains JSON",
```

- [ ] **Step 2: Run README workflow test and verify it fails**

Run:

```bash
pytest tests/test_ci_workflow.py::test_readme_documents_local_production_commands -q
```

Expected result: fails because README does not yet document the new defaults/progress.

- [ ] **Step 3: Update README CLI usage section**

In `README.md`, replace the paragraph and command block under `## CLI Usage After Setup` that currently begins with:

```markdown
After `decision-memory setup-local`, commands read `DECISION_MEMORY_DB` from the app `.env`, so normal production use does not need `--db`:

```bash
decision-memory ingest
```
```

with this text:

```markdown
After `decision-memory setup-local`, commands read `DECISION_MEMORY_DB` from the app `.env`, so normal production use does not need `--db`.

`decision-memory ingest` scans the canonical local session folders by default:

```text
~/.codex/sessions
~/.claude/projects
```

Run a normal local ingest with:

```bash
decision-memory ingest
```

When run in an interactive terminal, ingest shows a compact progress bar on stderr, for example `50/3000 [###---------------------------]`. The final stdout remains JSON so scripts and pipes can parse command results without filtering progress text.

Override either source folder when needed:

```bash
decision-memory ingest --codex-dir /path/to/codex/sessions --claude-dir /path/to/claude/projects
```

Query commands continue to read only local SQLite data after ingestion:

```bash
decision-memory search-claims --query sqlite
```
```

Keep the existing `inspect-claim`, `delegate-query`, and `explain-choice` examples after this updated block. Do not remove the existing warning about avoiding concurrent ingests.

- [ ] **Step 4: Run README workflow test and verify it passes**

Run:

```bash
pytest tests/test_ci_workflow.py::test_readme_documents_local_production_commands -q
```

Expected result: passes.

- [ ] **Step 5: Commit documentation update**

Run:

```bash
git add README.md tests/test_ci_workflow.py
git commit -m "Document direct ingest defaults and progress" -m "The README now explains that direct ingest scans canonical Codex and Claude session folders, accepts explicit source overrides, and renders interactive progress on stderr while preserving stdout JSON.\n\nConstraint: CLI behavior changes need user-facing documentation and README regression coverage.\nConfidence: high\nScope-risk: narrow\nTested: pytest tests/test_ci_workflow.py::test_readme_documents_local_production_commands -q"
```

---

### Task 5: Full verification and final hygiene

**Files:**
- Verify: all changed files

- [ ] **Step 1: Run targeted tests for changed behavior**

Run:

```bash
pytest tests/test_cli.py tests/test_service.py tests/test_ci_workflow.py -q
```

Expected result: all selected tests pass. If the two known environment-sensitive CLI tests fail because a real `OPENAI_BASE_URL` leaks into test expectations, first inspect `env | grep '^OPENAI_BASE_URL='` and rerun with a clean environment:

```bash
env -u OPENAI_BASE_URL pytest tests/test_cli.py tests/test_service.py tests/test_ci_workflow.py -q
```

If clean-environment rerun passes, record that in the final report and consider a follow-up test-isolation task rather than mixing it into this feature.

- [ ] **Step 2: Run full project verification**

Run:

```bash
python -m pytest -q
ruff check .
git diff --check HEAD~4..HEAD
```

Expected result: pytest passes, ruff reports `All checks passed!`, and `git diff --check` has no output.

If the same environment-sensitive `OPENAI_BASE_URL` issue appears in full pytest, rerun pytest as:

```bash
env -u OPENAI_BASE_URL python -m pytest -q
```

Do not hide unrelated failures. Investigate any other failure before proceeding.

- [ ] **Step 3: Manually smoke test direct discovery without flags**

Run:

```bash
decision-memory discover-sessions | python - <<'PY'
import json
import sys
payload = json.load(sys.stdin)
print(len(payload["sessions"]))
print(payload["sessions"][:2])
PY
```

Expected result on a machine with local sessions: prints a nonzero session count. In an isolated CI-like environment with no local sessions, prints `0` and an empty list without failing.

- [ ] **Step 4: Manually smoke test stdout JSON with no TTY progress**

Run with a temporary database and explicit environment so the output can be parsed:

```bash
tmpdir=$(mktemp -d)
XDG_DATA_HOME="$tmpdir/xdg" decision-memory setup-local --non-interactive >/dev/null
XDG_DATA_HOME="$tmpdir/xdg" decision-memory ingest 2>/tmp/decision-memory-ingest-progress.log | python -m json.tool
cat /tmp/decision-memory-ingest-progress.log
rm -rf "$tmpdir" /tmp/decision-memory-ingest-progress.log
```

Expected result: stdout parses as JSON. Because stderr is redirected, the progress log is empty unless ingestion emits an actual error.

- [ ] **Step 5: Inspect final diff**

Run:

```bash
git status --short
git log --oneline --decorate -5
git diff --stat origin/main...HEAD
git diff origin/main...HEAD -- src/decision_memory/cli.py src/decision_memory/service.py tests/test_cli.py tests/test_service.py tests/test_ci_workflow.py README.md
```

Expected result: only intended files changed, with no accidental build artifacts or local environment files.

- [ ] **Step 6: Prepare final implementation summary**

The final report should include:

- Changed files.
- Confirmation that direct CLI `discover-sessions` and `ingest` default to `~/.codex/sessions` and `~/.claude/projects`.
- Confirmation that explicit source flags override defaults.
- Confirmation that progress is TTY-only stderr and stdout remains JSON.
- Verification commands and results.
- Any remaining risks, including whether pytest needed `env -u OPENAI_BASE_URL` due to the pre-existing environment-sensitive test issue.
