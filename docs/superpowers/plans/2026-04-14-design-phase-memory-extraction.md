# Design-Phase Memory Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restrict v1 LLM memory extraction to detected brainstorming/design phase windows, record processed phase windows, and drop operational/status claims that are not durable user decisions.

**Architecture:** Add a small phase-detection module before artifact filtering, add a schema-v3 `extraction_phases` table for phase-window idempotency, thread phase metadata through claim extraction, and enforce a deterministic durability gate after LLM extraction. Existing transcript parsing, artifact filtering, OpenAI structured extraction, evidence spans, and claim persistence remain the core flow.

**Tech Stack:** Python 3.12, SQLite, dataclasses, existing `decision_memory` package, pytest, ruff.

---

## Current Workspace Note

At the time this plan was written, the working tree also contained an unrelated `.env` CLI fix in:

- `src/decision_memory/cli.py`
- `tests/test_cli.py`

Do not mix that fix into commits for this plan unless the task owner intentionally rebases or splits it first. Commit only files touched by each task.

## File Structure And Responsibilities

- Create `src/decision_memory/extract/phases.py`
  - Owns phase marker matching, `PhaseWindow`, design-window detection, and transcript slicing.
- Modify `src/decision_memory/extract/claims.py`
  - Accepts optional `phase_window` metadata and applies a deterministic durability gate after LLM extraction.
- Modify `src/decision_memory/db.py`
  - Adds schema version 3, creates `extraction_phases`, and exposes phase lookup/recording helpers.
- Modify `src/decision_memory/service.py`
  - Detects design phase windows, skips non-design sessions in v1, skips already-extracted phase windows, and records successful zero-claim phases.
- Modify `tests/test_llm_extraction.py`
  - Adds phase detection tests and durability gate tests.
- Modify `tests/test_db.py`
  - Adds schema-v3 and extraction phase idempotency tests.
- Modify `tests/test_service.py`
  - Adds service-level phase extraction/skip tests.
- Modify `tests/test_real_sessions_smoke.py`
  - Adds real fixture assertions that design phase windows are detected before artifact filtering.
- Modify `tests/fixtures/claude_session_min.jsonl` and `tests/fixtures/codex_session_min.jsonl`
  - Adds synthetic design phase markers so existing ingest/e2e tests still represent v1 extraction behavior.

---

### Task 1: Add Design Phase Detection Module

**Files:**
- Create: `src/decision_memory/extract/phases.py`
- Modify: `tests/test_llm_extraction.py`

- [ ] **Step 1: Add failing phase detection tests**

Append these tests to `tests/test_llm_extraction.py`:

```python
from decision_memory.extract.phases import detect_design_phase, slice_transcript_to_phase


def test_detect_design_phase_from_brainstorming_to_writing_plans():
    transcript = _transcript(
        [
            ("user", "$brainstorming design a decision memory system"),
            ("assistant", "Use SQLite as the system of record."),
            ("user", "yes, SQLite sounds right."),
            ("assistant", "Using `writing-plans` next to create the implementation plan."),
            ("assistant", "I ran tests and the working tree is clean."),
        ]
    )

    phase = detect_design_phase(transcript)

    assert phase is not None
    assert phase.phase == "design"
    assert phase.phase_start_index == 0
    assert phase.phase_end_index == 3
    assert phase.message_indices == [0, 1, 2, 3]


def test_detect_design_phase_reads_markers_inside_skill_metadata_before_artifact_filtering():
    transcript = _transcript(
        [
            ("user", "<skill>\n<name>brainstorming</name>\n</skill>"),
            ("assistant", "We should prefer precision over recall."),
            ("user", "Spec written and ready for review."),
            ("assistant", "Implementation status: tests passed."),
        ]
    )

    phase = detect_design_phase(transcript)

    assert phase is not None
    assert phase.phase_start_index == 0
    assert phase.phase_end_index == 2


def test_detect_design_phase_requires_start_and_end_markers():
    no_start = _transcript(
        [
            ("assistant", "Use SQLite as the system of record."),
            ("user", "Spec written."),
        ]
    )
    no_end = _transcript(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
        ]
    )

    assert detect_design_phase(no_start) is None
    assert detect_design_phase(no_end) is None


def test_slice_transcript_to_design_phase_preserves_original_message_indices():
    transcript = _transcript(
        [
            ("user", "before"),
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
            ("assistant", "Spec written."),
            ("assistant", "after"),
        ]
    )
    phase = detect_design_phase(transcript)

    assert phase is not None
    sliced = slice_transcript_to_phase(transcript, phase)

    assert [message.message_index for message in sliced.messages] == [1, 2, 3]
    assert sliced.session is transcript.session
```

- [ ] **Step 2: Run the new phase tests and verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_llm_extraction.py::test_detect_design_phase_from_brainstorming_to_writing_plans tests/test_llm_extraction.py::test_detect_design_phase_reads_markers_inside_skill_metadata_before_artifact_filtering tests/test_llm_extraction.py::test_detect_design_phase_requires_start_and_end_markers tests/test_llm_extraction.py::test_slice_transcript_to_design_phase_preserves_original_message_indices -q
```

Expected:

```text
ModuleNotFoundError: No module named 'decision_memory.extract.phases'
```

- [ ] **Step 3: Implement `src/decision_memory/extract/phases.py`**

Create `src/decision_memory/extract/phases.py`:

```python
from __future__ import annotations

import re
from dataclasses import dataclass

from decision_memory.models import Transcript, TranscriptMessage, stable_id

START_MARKERS = (
    re.compile(r"\$brainstorming\b", re.IGNORECASE),
    re.compile(r"/brainstorming\b", re.IGNORECASE),
    re.compile(r"/superpowers:brainstorm\b", re.IGNORECASE),
    re.compile(r"superpowers:brainstorming\b", re.IGNORECASE),
    re.compile(r"\busing\b.*\bbrainstorming\b", re.IGNORECASE),
    re.compile(r"<name>\s*brainstorming\s*</name>", re.IGNORECASE),
    re.compile(r"\bLaunching skill:\s*.*brainstorming\b", re.IGNORECASE),
)

END_MARKERS = (
    re.compile(r"\bwrite the design\b", re.IGNORECASE),
    re.compile(r"\bwriting the design\b", re.IGNORECASE),
    re.compile(r"\bdesign doc written\b", re.IGNORECASE),
    re.compile(r"\bSpec written\b", re.IGNORECASE),
    re.compile(r"\bwriting-plans\b", re.IGNORECASE),
    re.compile(r"\bimplementation plan\b", re.IGNORECASE),
    re.compile(r"\bUsing\b.*\bwriting-plans\b.*\bnext\b", re.IGNORECASE),
    re.compile(r"\bLaunching skill:\s*.*writing-plans\b", re.IGNORECASE),
)


@dataclass(slots=True, frozen=True)
class PhaseWindow:
    phase: str
    phase_start_index: int
    phase_end_index: int
    message_indices: list[int]

    def phase_window_id(self, source_id: str) -> str:
        return stable_id(source_id, self.phase, self.phase_start_index, self.phase_end_index)


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _first_start(messages: list[TranscriptMessage]) -> int | None:
    for position, message in enumerate(messages):
        if _matches_any(message.text, START_MARKERS):
            return position
    return None


def _last_end_after(messages: list[TranscriptMessage], start_position: int) -> int | None:
    for position in range(len(messages) - 1, start_position, -1):
        if _matches_any(messages[position].text, END_MARKERS):
            return position
    return None


def detect_design_phase(transcript: Transcript) -> PhaseWindow | None:
    start_position = _first_start(transcript.messages)
    if start_position is None:
        return None
    end_position = _last_end_after(transcript.messages, start_position)
    if end_position is None:
        return None
    phase_messages = transcript.messages[start_position : end_position + 1]
    if not phase_messages:
        return None
    return PhaseWindow(
        phase="design",
        phase_start_index=phase_messages[0].message_index,
        phase_end_index=phase_messages[-1].message_index,
        message_indices=[message.message_index for message in phase_messages],
    )


def slice_transcript_to_phase(transcript: Transcript, phase: PhaseWindow) -> Transcript:
    message_indices = set(phase.message_indices)
    return Transcript(
        session=transcript.session,
        messages=[message for message in transcript.messages if message.message_index in message_indices],
        issues=list(transcript.issues),
    )
```

- [ ] **Step 4: Run phase tests and verify they pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_llm_extraction.py::test_detect_design_phase_from_brainstorming_to_writing_plans tests/test_llm_extraction.py::test_detect_design_phase_reads_markers_inside_skill_metadata_before_artifact_filtering tests/test_llm_extraction.py::test_detect_design_phase_requires_start_and_end_markers tests/test_llm_extraction.py::test_slice_transcript_to_design_phase_preserves_original_message_indices -q
```

Expected:

```text
....
```

- [ ] **Step 5: Run formatting/lint for touched files**

Run:

```bash
PYTHONPATH=src ruff check src/decision_memory/extract/phases.py tests/test_llm_extraction.py
```

Expected:

```text
All checks passed!
```

- [ ] **Step 6: Commit Task 1**

Run:

```bash
git add src/decision_memory/extract/phases.py tests/test_llm_extraction.py
git commit -m "Detect design extraction phase windows" \
  -m "Design decisions are made inside explicit brainstorming workflows, so extraction needs a stable phase window before artifact filtering removes skill metadata." \
  -m "Constraint: Phase detection must inspect full transcript text before operational artifact filtering" \
  -m "Rejected: Whole-session extraction | captures operational assistant status as durable memory" \
  -m "Confidence: high" \
  -m "Scope-risk: narrow" \
  -m "Tested: targeted phase detection tests and ruff on touched files"
```

---

### Task 2: Add Schema-V3 Phase Tracking

**Files:**
- Modify: `src/decision_memory/db.py`
- Modify: `tests/test_db.py`

- [ ] **Step 1: Add failing DB tests**

Append these tests to `tests/test_db.py`:

```python
from decision_memory.extract.phases import PhaseWindow


def test_schema_v3_creates_extraction_phases_table(db_path):
    assert db.initialize_database(db_path) == 3
    with db.connect(db_path) as conn:
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='extraction_phases'"
        ).fetchone()
        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }

    assert table is not None
    assert "idx_extraction_phases_unique" in indexes


def test_record_extraction_phase_is_idempotent_including_zero_claims(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    with db.connect(db_path) as conn:
        source_id = db.upsert_source(conn, transcript.session)
        first = db.record_extraction_phase(conn, source_id, phase, claim_count=0)
        second = db.record_extraction_phase(conn, source_id, phase, claim_count=0)
        rows = conn.execute("SELECT * FROM extraction_phases").fetchall()

    assert first == second == phase.phase_window_id(source_id)
    assert len(rows) == 1
    assert rows[0]["phase"] == "design"
    assert rows[0]["phase_start_index"] == 0
    assert rows[0]["phase_end_index"] == 3
    assert rows[0]["claim_count"] == 0


def test_extraction_phase_lookup_detects_existing_window(db_path):
    db.initialize_database(db_path)
    transcript = parse_claude_session("tests/fixtures/claude_session_min.jsonl")
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    with db.connect(db_path) as conn:
        source_id = db.upsert_source(conn, transcript.session)
        assert not db.extraction_phase_exists(conn, source_id, phase)
        db.record_extraction_phase(conn, source_id, phase, claim_count=1)
        assert db.extraction_phase_exists(conn, source_id, phase)
```

- [ ] **Step 2: Run DB tests and verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_db.py::test_schema_v3_creates_extraction_phases_table tests/test_db.py::test_record_extraction_phase_is_idempotent_including_zero_claims tests/test_db.py::test_extraction_phase_lookup_detects_existing_window -q
```

Expected: failures because schema version is still `2` and phase helpers do not exist.

- [ ] **Step 3: Implement schema-v3 migration and helpers**

Modify `src/decision_memory/db.py`:

```python
from .models import EvidenceSpan, ExtractedClaim, ExtractedClaimBundle, SessionRecord
from .extract.phases import PhaseWindow

CURRENT_SCHEMA_VERSION = 3
SCHEMA_VERSION = CURRENT_SCHEMA_VERSION
```

Add the migration after `_migrate_to_v2`:

```python
def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS extraction_phases (
            phase_window_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            phase TEXT NOT NULL,
            phase_start_index INTEGER NOT NULL,
            phase_end_index INTEGER NOT NULL,
            extracted_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            claim_count INTEGER NOT NULL,
            FOREIGN KEY(source_id) REFERENCES sources(source_id),
            UNIQUE(source_id, phase, phase_start_index, phase_end_index)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_extraction_phases_unique
        ON extraction_phases(source_id, phase, phase_start_index, phase_end_index);
        """
    )
```

In both `init_db()` and `upgrade_database()`, add this after the v2 migration block:

```python
        if version < 3:
            _migrate_to_v3(conn)
            _set_schema_version(conn, 3)
            version = 3
```

For `upgrade_database()`, use `current` instead of `version`:

```python
    if current < 3:
        _migrate_to_v3(conn)
        _set_schema_version(conn, 3)
        current = 3
```

Add helper functions near `upsert_source()`:

```python
def source_id_for_session(session: SessionRecord) -> str:
    return build_source_id(
        session.source_type,
        session.session_id,
        session_file_hash(session.session_file),
    )


def extraction_phase_exists(conn: sqlite3.Connection, source_id: str, phase: PhaseWindow) -> bool:
    row = conn.execute(
        """
        SELECT 1 FROM extraction_phases
        WHERE source_id = ? AND phase = ? AND phase_start_index = ? AND phase_end_index = ?
        """,
        (source_id, phase.phase, phase.phase_start_index, phase.phase_end_index),
    ).fetchone()
    return row is not None


def record_extraction_phase(
    conn: sqlite3.Connection,
    source_id: str,
    phase: PhaseWindow,
    claim_count: int,
) -> str:
    phase_window_id = phase.phase_window_id(source_id)
    conn.execute(
        """
        INSERT OR IGNORE INTO extraction_phases(
            phase_window_id, source_id, phase, phase_start_index, phase_end_index, claim_count
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            phase_window_id,
            source_id,
            phase.phase,
            phase.phase_start_index,
            phase.phase_end_index,
            claim_count,
        ),
    )
    return phase_window_id
```

Update `upsert_source()` to reuse `source_id_for_session(session)`:

```python
def upsert_source(conn: sqlite3.Connection, session: SessionRecord) -> str:
    file_hash = session_file_hash(session.session_file)
    source_id = source_id_for_session(session)
    ...
```

Update `ingest_claim_bundle()` to accept an optional phase window and record it in the same transaction that persists claims and spans:

```python
def ingest_claim_bundle(
    conn: sqlite3.Connection,
    session: SessionRecord,
    bundle: ExtractedClaimBundle,
    phase_window: PhaseWindow | None = None,
) -> dict[str, int]:
    claim_ids = {claim.claim_id for claim in bundle.claims}
    span_ids = {span.span_id for span in bundle.spans}
    for evidence_span_ids in bundle.claim_evidence.values():
        for span_id in evidence_span_ids:
            if span_id not in span_ids:
                raise ValidationError("claim_evidence_references_unknown_span")
    for claim_id in bundle.claim_evidence:
        if claim_id not in claim_ids:
            raise ValidationError("claim_evidence_references_unknown_claim")

    source_id = upsert_source(conn, session)
    for span in bundle.spans:
        upsert_span(
            conn,
            EvidenceSpan(
                span.span_id,
                source_id,
                span.speaker,
                span.message_index,
                span.text,
                span.timestamp,
                span.raw_offsets_json,
            ),
        )
    for claim in bundle.claims:
        upsert_claim(conn, claim, source_id)
        for span_id in bundle.claim_evidence.get(claim.claim_id, []):
            link_claim_evidence(conn, claim.claim_id, span_id)
    if phase_window is not None:
        record_extraction_phase(conn, source_id, phase_window, claim_count=len(bundle.claims))
    conn.commit()
    return {"sources": 1, "claims": len(bundle.claims), "spans": len(bundle.spans)}
```

- [ ] **Step 4: Update v0 upgrade expectation**

In `tests/test_db.py::test_forward_only_upgrade_preserves_row_counts_and_search`, update the version check only if needed. Keep `table_counts()` unchanged so it continues to report the four existing data tables. Add this assertion after `db.upgrade_database(conn)`:

```python
        assert db.detect_schema_version(conn) == db.SCHEMA_VERSION == 3
```

- [ ] **Step 5: Run DB tests and verify they pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_db.py -q
```

Expected:

```text
..........
```

- [ ] **Step 6: Run ruff for DB files**

Run:

```bash
PYTHONPATH=src ruff check src/decision_memory/db.py tests/test_db.py
```

Expected:

```text
All checks passed!
```

- [ ] **Step 7: Commit Task 2**

Run:

```bash
git add src/decision_memory/db.py tests/test_db.py
git commit -m "Track extracted design phase windows" \
  -m "Extraction needs phase-window idempotency so reruns do not repeatedly call the LLM while future phases from the same source remain possible." \
  -m "Constraint: Successful zero-claim design windows must be recorded" \
  -m "Rejected: Session-level processed flag | would block future phase-specific extraction" \
  -m "Confidence: high" \
  -m "Scope-risk: moderate" \
  -m "Tested: tests/test_db.py and ruff on DB files"
```

---

### Task 3: Thread Design Phase Extraction Through Service Ingest

**Files:**
- Modify: `src/decision_memory/service.py`
- Modify: `tests/test_service.py`
- Modify: `tests/fixtures/claude_session_min.jsonl`
- Modify: `tests/fixtures/codex_session_min.jsonl`

- [ ] **Step 1: Update synthetic fixtures with design phase markers**

Replace `tests/fixtures/claude_session_min.jsonl` with:

```jsonl
{"type":"user","message":{"role":"user","content":"$brainstorming design the decision memory v1 storage approach."},"timestamp":"2026-04-09T07:28:00.000Z","cwd":"/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI","sessionId":"9035e9e2-f816-46a9-984c-6e567920ef01","gitBranch":"main"}
{"type":"user","message":{"role":"user","content":"I prefer precision over recall for extracted memory."},"timestamp":"2026-04-09T07:28:10.819Z","cwd":"/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI","sessionId":"9035e9e2-f816-46a9-984c-6e567920ef01","gitBranch":"main"}
{"type":"assistant","message":{"role":"assistant","content":"We should use SQLite as the system of record."},"timestamp":"2026-04-09T07:28:20.000Z","cwd":"/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI","sessionId":"9035e9e2-f816-46a9-984c-6e567920ef01","gitBranch":"main"}
{"type":"user","message":{"role":"user","content":"Yes, SQLite sounds right for v1."},"timestamp":"2026-04-09T07:28:30.000Z","cwd":"/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI","sessionId":"9035e9e2-f816-46a9-984c-6e567920ef01","gitBranch":"main"}
{"type":"assistant","message":{"role":"assistant","content":"Spec written and ready for implementation planning."},"timestamp":"2026-04-09T07:28:40.000Z","cwd":"/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI","sessionId":"9035e9e2-f816-46a9-984c-6e567920ef01","gitBranch":"main"}
```

Replace `tests/fixtures/codex_session_min.jsonl` with:

```jsonl
{"timestamp":"2026-04-10T09:26:54.097Z","type":"session_meta","payload":{"id":"019d76b7-15e8-7043-ae65-bfda562e4143","timestamp":"2026-04-10T09:26:43.448Z","cwd":"/home/frank","gitBranch":null}}
{"timestamp":"2026-04-10T09:27:00.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"$brainstorming design the decision memory v1 storage approach."}]}}
{"timestamp":"2026-04-10T09:27:01.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"I prefer precision over recall for extracted memory."}]}}
{"timestamp":"2026-04-10T09:27:10.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"We should use SQLite as the system of record."}]}}
{"timestamp":"2026-04-10T09:27:20.000Z","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Yes, SQLite sounds right for v1."}]}}
{"timestamp":"2026-04-10T09:27:30.000Z","type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Using `writing-plans` next to create the implementation plan."}]}}
```

- [ ] **Step 2: Add service-level failing tests**

Append these tests to `tests/test_service.py`:

```python
import json


def _write_claude_session(path, messages: list[tuple[str, str]]) -> None:
    rows = []
    for index, (role, text) in enumerate(messages):
        rows.append(
            json.dumps(
                {
                    "type": role,
                    "message": {"role": role, "content": text},
                    "timestamp": f"2026-04-09T07:28:{10 + index:02d}.000Z",
                    "cwd": "/tmp/demo",
                    "sessionId": "service-phase-session",
                }
            )
        )
    path.write_text("\n".join(rows))


def test_ingest_sessions_skips_sessions_without_design_phase(tmp_path, memory_extractor):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "plain.jsonl",
        [
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
        ],
    )

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=memory_extractor,
    )

    assert result["sources"] == 0
    assert result["claims"] == 0
    assert result["spans"] == 0


def test_ingest_sessions_records_zero_claim_design_phase(tmp_path):
    from decision_memory.extract.llm import ExtractedMemoryBatch

    class EmptyExtractor:
        def extract_window(self, window):
            return ExtractedMemoryBatch(memories=[])

    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    db_path = tmp_path / "decision-memory.db"

    result = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=EmptyExtractor())

    assert result["sources"] == 1
    assert result["claims"] == 0
    with db.connect(db_path) as conn:
        row = conn.execute("SELECT phase, claim_count FROM extraction_phases").fetchone()
    assert dict(row) == {"phase": "design", "claim_count": 0}


def test_ingest_sessions_skips_already_recorded_design_phase(tmp_path, memory_extractor):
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
    db_path = tmp_path / "decision-memory.db"

    first = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)
    second = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)

    assert first["claims"] == 1
    assert second["claims"] == 0
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM extraction_phases").fetchone()["n"] == 1
```

- [ ] **Step 3: Run service tests and verify they fail before implementation**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_skips_sessions_without_design_phase tests/test_service.py::test_ingest_sessions_records_zero_claim_design_phase tests/test_service.py::test_ingest_sessions_skips_already_recorded_design_phase -q
```

Expected: failures because `service.ingest_sessions()` does not yet use phase detection or record `extraction_phases`.

- [ ] **Step 4: Implement service phase flow**

Modify imports in `src/decision_memory/service.py`:

```python
from .extract.claims import extract_claims
from .extract.llm import MemoryExtractor
from .extract.phases import detect_design_phase, slice_transcript_to_phase
```

Replace `ingest_sessions()` with this version:

```python
def ingest_sessions(
    db_path: str,
    *,
    claude_dir: str | None = None,
    codex_dir: str | None = None,
    extractor: MemoryExtractor | None = None,
) -> dict[str, Any]:
    db.initialize_database(db_path)
    totals = {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    with db.connect(db_path) as conn:
        for source_type, path in discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir):
            transcript = _parse_session(source_type, path)
            totals["issues"].extend(transcript.issues)
            phase = detect_design_phase(transcript)
            if phase is None:
                continue
            source_id = db.source_id_for_session(transcript.session)
            if db.extraction_phase_exists(conn, source_id, phase):
                continue
            phase_transcript = slice_transcript_to_phase(transcript, phase)
            bundle = extract_claims(phase_transcript, extractor=extractor, phase_window=phase)
            counts = db.ingest_claim_bundle(conn, transcript.session, bundle, phase_window=phase)
            totals["sources"] += counts["sources"]
            totals["claims"] += counts["claims"]
            totals["spans"] += counts["spans"]
    return totals
```

This step requires Task 4 to add `phase_window` to `extract_claims()`. Task 2 already updates `ingest_claim_bundle()` to accept and record `phase_window`. If Task 4 has not been completed yet, do not add `# type: ignore[call-arg]`; instead, implement Task 4 before expecting the full service test pass. The intended order is Task 3 test writing, Task 4 implementation, then Task 3/4 verification together.

- [ ] **Step 5: Commit fixture and service tests only if implementation waits for Task 4**

If Task 4 has not yet been implemented, do not commit a failing service implementation. Commit only the fixture/test setup if desired:

```bash
git add tests/test_service.py tests/fixtures/claude_session_min.jsonl tests/fixtures/codex_session_min.jsonl
git commit -m "Specify design-phase ingest behavior" \
  -m "The service tests now describe v1 behavior: skip non-design sessions, record zero-claim design windows, and avoid rerunning extracted design windows." \
  -m "Constraint: Existing synthetic fixtures must include explicit design phase markers" \
  -m "Confidence: medium" \
  -m "Scope-risk: narrow" \
  -m "Tested: Not passing until service, DB, and extraction implementation tasks are complete"
```

If Task 4 is implemented in the same working slice, skip this commit and commit Tasks 3 and 4 together after verification.

---

### Task 4: Add Phase Metadata And Durability Gate To Claim Extraction

**Files:**
- Modify: `src/decision_memory/extract/claims.py`
- Modify: `tests/test_extraction.py`

- [ ] **Step 1: Add failing durability and metadata tests**

Append these tests to `tests/test_extraction.py`:

```python
from decision_memory.extract.phases import PhaseWindow


def test_extract_claims_drops_transient_operational_status_claims(tmp_path):
    fixture = tmp_path / "status.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "Yes, SQLite sounds right."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="The working tree is clean.",
                user_stance="accepted",
                evidence_message_indices=[3],
                confidence=0.99,
            ),
            ExtractedMemory(
                memory_type="decision",
                statement="Assistant completed and saved the plan.",
                user_stance="accepted",
                evidence_message_indices=[3],
                confidence=0.99,
            ),
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert bundle.claims == []
    assert bundle.spans == []
    assert bundle.claim_evidence == {}


def test_extract_claims_keeps_durable_design_claims_with_phase_metadata(tmp_path):
    fixture = tmp_path / "durable.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "Yes, SQLite sounds right."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use SQLite as the system of record.",
                user_stance="accepted",
                evidence_message_indices=[1, 2],
                confidence=0.95,
            ),
            ExtractedMemory(
                memory_type="preference",
                statement="Prefer precision over recall for personal memory extraction.",
                user_stance="accepted",
                evidence_message_indices=[0, 2],
                confidence=0.91,
            ),
        ]
    )

    bundle = extract_claims(
        parse_claude_session(fixture),
        extractor=FakeExtractor(batch),
        phase_window=phase,
    )

    assert [claim.claim_type for claim in bundle.claims] == ["decision", "preference"]
    metadata = [json.loads(claim.extractor_metadata_json) for claim in bundle.claims]
    assert all(item["phase"] == "design" for item in metadata)
    assert all(item["phase_start_index"] == 0 for item in metadata)
    assert all(item["phase_end_index"] == 3 for item in metadata)
```

- [ ] **Step 2: Run extraction tests and verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_extraction.py::test_extract_claims_drops_transient_operational_status_claims tests/test_extraction.py::test_extract_claims_keeps_durable_design_claims_with_phase_metadata -q
```

Expected: failures because `extract_claims()` has no `phase_window` parameter and no durability gate.

- [ ] **Step 3: Implement durability gate constants in `claims.py`**

In `src/decision_memory/extract/claims.py`, add `PhaseWindow` import:

```python
from .phases import PhaseWindow
```

Add constants near `SKIPPED_MEMORY_TYPES`:

```python
TRANSIENT_OPERATIONAL_PATTERNS = (
    re.compile(r"\bworking tree is clean\b", re.IGNORECASE),
    re.compile(r"\bnot yet a git repository\b", re.IGNORECASE),
    re.compile(r"\btests? (?:passed|failed|passing|failing)\b", re.IGNORECASE),
    re.compile(r"\bfile .+ updated successfully\b", re.IGNORECASE),
    re.compile(r"\b(?:searched|checked|found) .+ no remaining references\b", re.IGNORECASE),
    re.compile(r"\bassistant (?:completed|saved|wrote|moved|copied|renamed|searched|checked|ran|created|updated)\b", re.IGNORECASE),
    re.compile(r"\b(?:copied|moved|renamed|created|updated|saved|wrote) .+\b", re.IGNORECASE),
)

DURABLE_OVERRIDE_PATTERNS = (
    re.compile(r"\buse .+ as the system of record\b", re.IGNORECASE),
    re.compile(r"\bprefer .+\b", re.IGNORECASE),
    re.compile(r"\bkeep .+ under .+\b", re.IGNORECASE),
    re.compile(r"\ballow .+\b", re.IGNORECASE),
    re.compile(r"\bGit-first project identity\b", re.IGNORECASE),
)
```

- [ ] **Step 4: Add phase metadata and durability helper functions**

Replace `_metadata_json()` with:

```python
def _metadata_json(
    memory: SanitizedMemory,
    evidence_message_indices: list[int],
    phase_window: PhaseWindow | None,
) -> str:
    metadata = {
        "extractor": "openai_structured",
        "proposal_summary": memory.proposal_summary,
        "user_stance": memory.user_stance,
        "refusal_reason": memory.refusal_reason,
        "user_suggested_alternative": memory.user_suggested_alternative,
        "evidence_message_indices": evidence_message_indices,
        "noise_reason": memory.noise_reason,
    }
    if phase_window is not None:
        metadata.update(
            {
                "phase": phase_window.phase,
                "phase_start_index": phase_window.phase_start_index,
                "phase_end_index": phase_window.phase_end_index,
            }
        )
    return json.dumps(metadata, sort_keys=True)
```

Add:

```python
def _is_transient_operational_memory(memory: SanitizedMemory) -> bool:
    text = " ".join(
        part
        for part in [
            memory.statement,
            memory.proposal_summary,
            memory.refusal_reason,
            memory.user_suggested_alternative,
        ]
        if part
    )
    if not text.strip():
        return True
    if any(pattern.search(text) for pattern in DURABLE_OVERRIDE_PATTERNS):
        return False
    return any(pattern.search(text) for pattern in TRANSIENT_OPERATIONAL_PATTERNS)
```

- [ ] **Step 5: Thread `phase_window` through claim creation**

Change `_claim_for_aggregate()` signature:

```python
def _claim_for_aggregate(
    transcript: Transcript,
    key: tuple[str, str],
    aggregate: ClaimAggregate,
    spans_by_id: dict[str, EvidenceSpan],
    phase_window: PhaseWindow | None,
) -> ExtractedClaim:
```

Change the metadata call inside it:

```python
        extractor_metadata_json=_metadata_json(aggregate.memory, evidence_message_indices, phase_window),
```

Change `extract_claims()` signature:

```python
def extract_claims(
    transcript: Transcript,
    *,
    extractor: MemoryExtractor | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    phase_window: PhaseWindow | None = None,
) -> ExtractedClaimBundle:
```

Inside the memory loop, after `sanitized_memory = _sanitize_memory(memory)`, add:

```python
            if _is_transient_operational_memory(sanitized_memory):
                continue
```

Change the `_claim_for_aggregate()` call:

```python
        claim = _claim_for_aggregate(transcript, key, aggregate, spans_by_id, phase_window)
```

- [ ] **Step 6: Run extraction tests and verify they pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_extraction.py -q
```

Expected:

```text
........
```

- [ ] **Step 7: Run service tests from Task 3 after Task 4 implementation**

Run:

```bash
PYTHONPATH=src pytest tests/test_service.py::test_ingest_sessions_skips_sessions_without_design_phase tests/test_service.py::test_ingest_sessions_records_zero_claim_design_phase tests/test_service.py::test_ingest_sessions_skips_already_recorded_design_phase -q
```

Expected after Task 3 service implementation and Task 4 claim changes:

```text
...
```

- [ ] **Step 8: Commit Tasks 3 and 4 together if not already committed**

Run:

```bash
git add src/decision_memory/service.py src/decision_memory/extract/claims.py tests/test_service.py tests/test_extraction.py tests/fixtures/claude_session_min.jsonl tests/fixtures/codex_session_min.jsonl
git commit -m "Restrict ingest to design phase memory" \
  -m "The ingest path now uses explicit brainstorming-to-design markers as the v1 extraction source and drops assistant operational status reports after LLM extraction." \
  -m "Constraint: Non-design phases are intentionally deferred" \
  -m "Constraint: Successful zero-claim design phases are recorded as processed" \
  -m "Rejected: Prompt-only filtering | observed high-confidence stale operational claims" \
  -m "Confidence: medium" \
  -m "Scope-risk: moderate" \
  -m "Tested: tests/test_extraction.py and targeted service phase tests"
```

---

### Task 5: Add Real-Session Smoke Coverage For Phase Detection

**Files:**
- Modify: `tests/test_real_sessions_smoke.py`

- [ ] **Step 1: Add failing real-session phase detection test**

Append this test to `tests/test_real_sessions_smoke.py`:

```python
def test_real_sessions_detect_design_phase_before_artifact_filtering():
    from decision_memory.extract.phases import detect_design_phase, slice_transcript_to_phase

    codex_phase = detect_design_phase(parse_codex_session(CODEX_REAL))
    claude_phase = detect_design_phase(parse_claude_session(CLAUDE_REAL))

    assert codex_phase is not None
    assert claude_phase is not None
    assert codex_phase.phase == "design"
    assert claude_phase.phase == "design"

    codex_text = "\n".join(message.text for message in slice_transcript_to_phase(parse_codex_session(CODEX_REAL), codex_phase).messages).lower()
    assert "brainstorm" in codex_text
    assert "writing-plans" in codex_text or "implementation plan" in codex_text
```

- [ ] **Step 2: Run real-session smoke test**

Run:

```bash
PYTHONPATH=src pytest tests/test_real_sessions_smoke.py::test_real_sessions_detect_design_phase_before_artifact_filtering -q
```

Expected:

```text
.
```

If the Claude fixture does not contain a valid full start/end pair after parsing, update the assertion to require Codex only and add an issue comment in the test explaining that the Claude fixture is a continuation of an already-started design session. Do not weaken Codex coverage.

- [ ] **Step 3: Commit Task 5**

Run:

```bash
git add tests/test_real_sessions_smoke.py
git commit -m "Cover design phase detection on real sessions" \
  -m "The optional real-session fixtures should prove that phase markers are detected before artifact filtering removes skill metadata." \
  -m "Constraint: Real fixtures are optional and skipped when absent" \
  -m "Confidence: medium" \
  -m "Scope-risk: narrow" \
  -m "Tested: targeted real-session smoke test"
```

---

### Task 6: Full Verification And Cleanup

**Files:**
- Potentially modify any file touched in prior tasks only to fix test, lint, or type issues.

- [ ] **Step 1: Run all tests**

Run:

```bash
PYTHONPATH=src pytest -q
```

Expected:

```text
<all tests pass>
```

Read the output. If failures occur, fix only the failing design-phase implementation surface.

- [ ] **Step 2: Run lint**

Run:

```bash
PYTHONPATH=src ruff check .
```

Expected:

```text
All checks passed!
```

- [ ] **Step 3: Run compile check**

Run:

```bash
PYTHONPATH=src python -m compileall -q src tests
```

Expected: no output and exit code 0.

- [ ] **Step 4: Run a no-network service smoke test with the static extractor**

Run:

```bash
PYTHONPATH=src python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.conftest import StaticMemoryExtractor
from decision_memory.service import ingest_sessions

with TemporaryDirectory() as tmp:
    db_path = Path(tmp) / 'decision-memory.db'
    result = ingest_sessions(
        str(db_path),
        claude_dir='tests/fixtures',
        codex_dir='tests/fixtures',
        extractor=StaticMemoryExtractor(),
    )
    print(result)
    assert result['sources'] == 2
    assert result['claims'] == 2
PY
```

Expected:

```text
{'sources': 2, 'claims': 2, 'spans': 4, 'issues': []}
```

If source counts differ because the same normalized claim is idempotent across sources, inspect the DB rows and adjust the expected result only if the behavior is correct and explained by the implementation.

- [ ] **Step 5: Review diff for unrelated changes**

Run:

```bash
git status --short
git diff --stat
git diff -- src/decision_memory/cli.py tests/test_cli.py
```

Expected:

```text
src/decision_memory/cli.py and tests/test_cli.py may still contain the unrelated .env CLI fix; do not include them in design-phase extraction commits unless intentionally split.
```

- [ ] **Step 6: Final commit for verification fixes if needed**

If Task 6 required fixes, commit only the relevant files:

```bash
git add <relevant design-phase files>
git commit -m "Verify design phase extraction end to end" \
  -m "Final verification aligned phase detection, phase persistence, and durability filtering with the approved design." \
  -m "Confidence: high" \
  -m "Scope-risk: narrow" \
  -m "Tested: full pytest, ruff, compileall, static-extractor smoke"
```

If no fixes were needed, do not create an empty commit.

## Self-Review Checklist

- Spec coverage:
  - Design-only v1 extraction is covered by Tasks 1, 3, and 5.
  - Phase-window identity and zero-claim deduplication are covered by Task 2 and Task 3.
  - Strict operational/status claim dropping is covered by Task 4.
  - Future non-design phases are deferred explicitly in the spec and no task implements them.
- Placeholder scan:
  - The plan intentionally avoids placeholder red flags and gives exact paths, commands, and code snippets.
- Type consistency:
  - `PhaseWindow` is defined in Task 1 and used consistently in DB, service, and claims tasks.
  - `phase_window_id(source_id)` is a method on `PhaseWindow`.
  - `extract_claims(..., phase_window=phase)` and `db.ingest_claim_bundle(..., phase_window=phase)` are introduced before service is expected to pass.
