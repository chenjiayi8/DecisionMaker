from __future__ import annotations

import json
import subprocess
import threading
from concurrent.futures import Future
from pathlib import Path

import pytest

from decision_memory import db, service
from decision_memory.extract import llm
from decision_memory.extract.llm import ExtractedMemory, ExtractedMemoryBatch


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


class FailingExtractor:
    def extract_window(self, window):
        raise db.ValidationError("provider returned unusable structured output")


class CountingExecutor:
    seen_max_workers: list[int | None] = []

    def __init__(self, max_workers=None):
        self.seen_max_workers.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # pragma: no cover - mirrors Future worker behavior
            future.set_exception(exc)
        return future


class ImmediateExecutor:
    seen_max_workers: list[int | None] = []

    def __init__(self, max_workers=None):
        self.seen_max_workers.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # pragma: no cover - mirrors Future worker behavior
            future.set_exception(exc)
        return future


class SelectiveExtractor:
    def __init__(self, successful_extractor):
        self.successful_extractor = successful_extractor

    def extract_window(self, window):
        if "FAIL_EXTRACTION" in window.prompt_text():
            raise db.ValidationError("selective extractor failed this session")
        return self.successful_extractor.extract_window(window)


class ThreadRecordingExtractor:
    def __init__(self):
        self.thread_ids: list[int] = []
        self._lock = threading.Lock()

    def extract_window(self, window):
        prompt_text = window.prompt_text()
        with self._lock:
            self.thread_ids.append(threading.get_ident())
        if "SESSION_B" in prompt_text:
            statement = "Use worker-thread extraction for session B."
        elif "SESSION_A" in prompt_text:
            statement = "Use worker-thread extraction for session A."
        else:
            return ExtractedMemoryBatch(memories=[])
        return ExtractedMemoryBatch(
            memories=[
                ExtractedMemory(
                    memory_type="decision",
                    statement=statement,
                    proposal_summary=statement,
                    user_stance="accepted",
                    refusal_reason=None,
                    user_suggested_alternative=None,
                    evidence_message_indices=[1, 2],
                    confidence=0.9,
                    noise_reason=None,
                )
            ]
        )


def test_current_branch_returns_none_when_git_branch_lookup_fails(monkeypatch):
    def fail_branch_lookup(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 128, "", "fatal: not a git repository")

    monkeypatch.setattr(service.subprocess, "run", fail_branch_lookup)

    assert service.current_branch() is None
    service.assert_not_on_main()


def test_assert_not_on_main_blocks_explicit_main_branch():
    with pytest.raises(db.ValidationError):
        service.assert_not_on_main("main")


def test_ingest_sessions_allows_data_ingest_on_main_branch(tmp_path, monkeypatch, memory_extractor):
    monkeypatch.setattr(service, "current_branch", lambda: "main")

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir="tests/fixtures",
        codex_dir="tests/fixtures",
        extractor=memory_extractor,
    )

    assert result["sources"] == 2


def test_ingest_sessions_without_dirs_still_scans_no_sources(tmp_path, memory_extractor):
    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        extractor=memory_extractor,
    )

    assert result == {"sources": 0, "claims": 0, "spans": 0, "issues": []}


def test_ingest_sessions_preflight_does_not_construct_openai_client_without_work(
    tmp_path,
    monkeypatch,
):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    created_clients = []
    monkeypatch.setenv("OPENAI_KEY", "preflight-key")

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return object()

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
    )

    assert result == {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    assert created_clients == []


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


def test_ingest_sessions_logs_transcript_parse_issues(tmp_path, memory_extractor):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    session_path = session_dir / "parse_issues.jsonl"
    _write_claude_session(
        session_path,
        [("user", "This session has metadata but no design phase.")],
    )
    with session_path.open("a", encoding="utf-8") as handle:
        handle.write("\n{not json")
        handle.write("\n[]")
    log_path = tmp_path / "logs" / "ingest.jsonl"

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=memory_extractor,
        log_path=log_path,
    )

    assert result["sources"] == 0
    assert len(result["issues"]) == 2
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == [
        "ingest_transcript_issue",
        "ingest_transcript_issue",
    ]
    assert {event["session_file"] for event in events} == {str(session_path)}
    assert [event["issue"] for event in events] == result["issues"]


def test_ingest_sessions_uses_five_workers_by_default(tmp_path, monkeypatch, memory_extractor):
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


def test_ingest_sessions_progress_counts_skipped_success_and_failed_sessions(tmp_path, memory_extractor):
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
    _write_claude_session(
        session_dir / "c_failing_design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "FAIL_EXTRACTION for this design session."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    progress_events: list[tuple[int, int]] = []

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=SelectiveExtractor(memory_extractor),
        max_workers=2,
        progress_callback=lambda current, total: progress_events.append((current, total)),
    )

    assert result["claims"] == 1
    assert len(result["issues"]) == 1
    assert "selective extractor failed this session" in result["issues"][0]
    assert progress_events[-1] == (3, 3)
    assert len(progress_events) == 3


def test_ingest_sessions_extracts_on_workers_and_persists_on_main_thread(tmp_path, monkeypatch):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "a_design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "SESSION_A should use worker-thread extraction."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    _write_claude_session(
        session_dir / "b_design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "SESSION_B should use worker-thread extraction."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    main_thread_id = threading.get_ident()
    ingest_thread_ids: list[int] = []
    original_ingest_claim_bundle = db.ingest_claim_bundle

    def _assert_main_thread_ingest(*args, **kwargs):
        ingest_thread_ids.append(threading.get_ident())
        assert threading.get_ident() == main_thread_id
        return original_ingest_claim_bundle(*args, **kwargs)

    monkeypatch.setattr(service.db, "ingest_claim_bundle", _assert_main_thread_ingest)
    extractor = ThreadRecordingExtractor()

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=extractor,
        max_workers=2,
    )

    assert result["claims"] == 2
    assert ingest_thread_ids == [main_thread_id, main_thread_id]
    assert len(extractor.thread_ids) >= 2
    assert any(thread_id != main_thread_id for thread_id in extractor.thread_ids)


def test_ingest_sessions_continues_and_rolls_back_partial_persistence_failures(
    tmp_path,
):
    class PromptMemoryExtractor:
        def extract_window(self, window):
            prompt_text = window.prompt_text()
            if "searchable local memory" in prompt_text:
                statement = "Use searchable local memory for decision support."
            elif "Use SQLite as the system of record" in prompt_text:
                statement = "Use SQLite as the system of record."
            else:
                return ExtractedMemoryBatch(memories=[])
            return ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement=statement,
                        proposal_summary=statement,
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[1, 2],
                        confidence=0.9,
                        noise_reason=None,
                    )
                ]
            )

    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    _write_claude_session(
        session_dir / "a_design.jsonl",
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    rows = []
    for index, (role, text) in enumerate(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
            ("user", "Same session id, different project path should not partial-commit."),
        ]
    ):
        rows.append(
            json.dumps(
                {
                    "type": role,
                    "message": {"role": role, "content": text},
                    "timestamp": f"2026-04-09T07:29:{10 + index:02d}.000Z",
                    "cwd": "/tmp/other-demo",
                    "sessionId": "service-phase-session",
                }
            )
        )
    (session_dir / "b_design.jsonl").write_text("\n".join(rows), encoding="utf-8")
    rows = []
    for index, (role, text) in enumerate(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use searchable local memory for decision support."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ]
    ):
        rows.append(
            json.dumps(
                {
                    "type": role,
                    "message": {"role": role, "content": text},
                    "timestamp": f"2026-04-09T07:30:{10 + index:02d}.000Z",
                    "cwd": "/tmp/search-demo",
                    "sessionId": "search-session",
                }
            )
        )
    (session_dir / "c_design.jsonl").write_text("\n".join(rows), encoding="utf-8")
    db_path = tmp_path / "decision-memory.db"
    log_path = tmp_path / "logs" / "ingest.jsonl"
    warnings: list[str] = []
    progress_events: list[tuple[int, int]] = []

    result = service.ingest_sessions(
        str(db_path),
        claude_dir=str(session_dir),
        extractor=PromptMemoryExtractor(),
        max_workers=1,
        warning_callback=warnings.append,
        progress_callback=lambda current, total: progress_events.append((current, total)),
        log_path=log_path,
    )

    assert result["claims"] == 2
    assert len(result["issues"]) == 1
    assert "claim_payload_drift" in result["issues"][0]
    assert "b_design.jsonl" in result["issues"][0]
    assert warnings == result["issues"]
    assert progress_events[-1] == (3, 3)
    event = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert event["event"] == "ingest_session_failed"
    assert event["session_file"].endswith("b_design.jsonl")
    assert event["error_type"] == "ValidationError"
    assert event["error_message"] == "claim_payload_drift"

    with db.connect(db_path) as conn:
        assert db.table_counts(conn) == {
            "sources": 2,
            "claims": 2,
            "evidence_spans": 4,
            "claim_evidence": 4,
        }
        source_files = {
            row["session_file"]
            for row in conn.execute("SELECT session_file FROM sources").fetchall()
        }
    assert any(source_file.endswith("a_design.jsonl") for source_file in source_files)
    assert any(source_file.endswith("c_design.jsonl") for source_file in source_files)
    assert not any(source_file.endswith("b_design.jsonl") for source_file in source_files)


def test_ingest_sessions_bounds_pending_extraction_jobs(tmp_path, monkeypatch, memory_extractor):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    for index in range(5):
        rows = []
        for message_index, (role, text) in enumerate(
            [
                ("user", "$brainstorming design memory extraction"),
                ("assistant", f"Use worker batch extraction for session {index}."),
                ("user", "yes"),
                ("assistant", "Spec written and ready for implementation planning."),
            ]
        ):
            rows.append(
                json.dumps(
                    {
                        "type": role,
                        "message": {"role": role, "content": text},
                        "timestamp": f"2026-04-09T07:30:{10 + message_index:02d}.000Z",
                        "cwd": f"/tmp/bounded-demo-{index}",
                        "sessionId": f"bounded-session-{index}",
                    }
                )
            )
        (session_dir / f"design_{index}.jsonl").write_text("\n".join(rows), encoding="utf-8")
    pending_batch_sizes: list[int] = []

    def _recording_as_completed(futures):
        future_list = list(futures)
        pending_batch_sizes.append(len(future_list))
        return future_list

    ImmediateExecutor.seen_max_workers = []
    monkeypatch.setattr(service, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(service, "as_completed", _recording_as_completed)

    result = service.ingest_sessions(
        str(tmp_path / "decision-memory.db"),
        claude_dir=str(session_dir),
        extractor=memory_extractor,
        max_workers=2,
    )

    assert result["claims"] == 5
    assert pending_batch_sizes
    assert max(pending_batch_sizes) <= 4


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


def test_ingest_sessions_skips_recorded_design_phase_after_session_file_append(
    tmp_path,
    memory_extractor,
):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    session_file = session_dir / "design.jsonl"
    _write_claude_session(
        session_file,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    db_path = tmp_path / "decision-memory.db"

    first = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)
    with session_file.open("a") as file:
        file.write(
            "\n"
            + json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": "Now implement the plan."},
                    "timestamp": "2026-04-09T07:28:14.000Z",
                    "cwd": "/tmp/demo",
                    "sessionId": "service-phase-session",
                }
            )
        )
    second = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)

    assert first["claims"] == 1
    assert second["claims"] == 0
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM claims").fetchone()["n"] == 1
        assert conn.execute("SELECT COUNT(*) AS n FROM extraction_phases").fetchone()["n"] == 1


def test_ingest_sessions_skips_recorded_design_phase_after_relative_then_absolute_path(
    tmp_path,
    monkeypatch,
    memory_extractor,
):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    session_file = session_dir / "design.jsonl"
    _write_claude_session(
        session_file,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    db_path = tmp_path / "decision-memory.db"

    monkeypatch.chdir(tmp_path)
    first = service.ingest_sessions(str(db_path), claude_dir="sessions", extractor=memory_extractor)
    with session_file.open("a") as file:
        file.write(
            "\n"
            + json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": "Now implement the plan."},
                    "timestamp": "2026-04-09T07:28:14.000Z",
                    "cwd": "/tmp/demo",
                    "sessionId": "service-phase-session",
                }
            )
        )
    second = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)

    assert first["claims"] == 1
    assert second["claims"] == 0
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM extraction_phases").fetchone()["n"] == 1


def test_ingest_sessions_skips_recorded_design_phase_after_phase_end_moves_later(
    tmp_path,
    memory_extractor,
):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    session_file = session_dir / "design.jsonl"
    _write_claude_session(
        session_file,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    db_path = tmp_path / "decision-memory.db"

    first = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)
    with session_file.open("a") as file:
        file.write(
            "\n"
            + json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": "Using `writing-plans` next to create the implementation plan.",
                    },
                    "timestamp": "2026-04-09T07:28:14.000Z",
                    "cwd": "/tmp/demo",
                    "sessionId": "service-phase-session",
                }
            )
        )
    second = service.ingest_sessions(str(db_path), claude_dir=str(session_dir), extractor=memory_extractor)

    assert first["claims"] == 1
    assert second["claims"] == 0
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM claims").fetchone()["n"] == 1
        assert conn.execute("SELECT COUNT(*) AS n FROM extraction_phases").fetchone()["n"] == 1


def _codex_inline_content(
    messages: list[tuple[str, str]],
    *,
    session_id: str = "inline-codex",
) -> str:
    rows = [
        json.dumps({
            "timestamp": "2026-04-18T10:00:00.000Z",
            "type": "session_meta",
            "payload": {
                "id": session_id,
                "cwd": "/tmp/DecisionMaker",
                "gitBranch": "feature/test",
            },
        })
    ]
    for index, (role, text) in enumerate(messages, start=1):
        rows.append(json.dumps({
            "timestamp": f"2026-04-18T10:00:{index:02d}.000Z",
            "type": "response_item",
            "payload": {"type": "message", "role": role, "content": text},
        }))
    return "\n".join(rows)


def test_ingest_single_session_from_filepath_autodetects_and_persists(
    db_path,
    memory_extractor,
):
    result = service.ingest_single_session(
        str(db_path),
        filepath="tests/fixtures/codex_session_min.jsonl",
        extractor=memory_extractor,
    )

    assert result["sources"] == 1
    assert result["claims"] == 1
    assert result["spans"] == 2
    assert result["issue_count"] == 0
    assert result["source_type"] == "codex"
    assert result["session_file"].endswith("tests/fixtures/codex_session_min.jsonl")
    assert result["phase"] == "design"
    assert result["skipped"] is False


def test_ingest_single_session_from_content_uses_inline_uri_and_hash(
    db_path,
    memory_extractor,
):
    content = _codex_inline_content([
        ("user", "$brainstorming design inline MCP ingest"),
        ("assistant", "Use inline MCP content ingest for one session."),
        ("user", "yes"),
        ("assistant", "Spec written and ready for implementation planning."),
    ])

    result = service.ingest_single_session(
        str(db_path),
        content=content,
        extractor=memory_extractor,
    )

    assert result["sources"] == 1
    assert result["claims"] == 1
    assert result["source_type"] == "codex"
    assert result["session_id"] == "inline-codex"
    assert result["session_file"].startswith("inline://decision-memory-mcp/codex/")
    assert result["session_file"].endswith(".jsonl")
    assert result["phase"] == "design"
    assert result["skipped"] is False
    with db.connect(db_path) as conn:
        source = conn.execute("SELECT session_file, session_file_hash FROM sources").fetchone()
    assert source["session_file"] == result["session_file"]
    assert source["session_file_hash"] in result["session_file"]


def test_ingest_single_session_respects_explicit_source_type(db_path, memory_extractor):
    content = Path("tests/fixtures/claude_session_min.jsonl").read_text(encoding="utf-8")

    result = service.ingest_single_session(
        str(db_path),
        content=content,
        source_type="claude",
        extractor=memory_extractor,
    )

    assert result["source_type"] == "claude"
    assert result["claims"] == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "exactly one of filepath or content is required"),
        (
            {"filepath": "tests/fixtures/codex_session_min.jsonl", "content": "{}"},
            "exactly one of filepath or content is required",
        ),
        ({"filepath": "missing.jsonl"}, "session filepath does not exist"),
        ({"content": "{}", "source_type": "other"}, "unsupported source_type"),
        ({"content": '{"event":"unknown"}'}, "could not detect session source_type"),
        (
            {"content": '{"type":"session_meta","payload":{"cwd":"/tmp/demo"}}', "source_type": "claude"},
            "No usable metadata row found",
        ),
    ],
)
def test_ingest_single_session_validates_inputs(
    db_path,
    memory_extractor,
    kwargs,
    message,
):
    with pytest.raises(db.ValidationError, match=message):
        service.ingest_single_session(
            str(db_path),
            extractor=memory_extractor,
            **kwargs,
        )


def test_ingest_single_session_no_design_phase_returns_zero_success(
    db_path,
    memory_extractor,
):
    content = _codex_inline_content([
        ("user", "I prefer SQLite."),
        ("assistant", "Use SQLite as the system of record."),
    ])

    result = service.ingest_single_session(str(db_path), content=content, extractor=memory_extractor)

    assert result["sources"] == 0
    assert result["claims"] == 0
    assert result["spans"] == 0
    assert result["phase"] is None
    assert result["skipped"] is False


def test_ingest_single_session_skips_existing_design_phase(db_path, memory_extractor):
    content = _codex_inline_content([
        ("user", "$brainstorming design inline MCP ingest"),
        ("assistant", "Use inline MCP content ingest for one session."),
        ("user", "yes"),
        ("assistant", "Spec written and ready for implementation planning."),
    ])

    first = service.ingest_single_session(str(db_path), content=content, extractor=memory_extractor)
    second = service.ingest_single_session(str(db_path), content=content, extractor=memory_extractor)

    assert first["claims"] == 1
    assert second["claims"] == 0
    assert second["phase"] == "design"
    assert second["skipped"] is True


def test_ingest_single_session_same_session_id_new_content_is_not_skipped(db_path):
    class PromptMemoryExtractor:
        def extract_window(self, window):
            prompt_text = window.prompt_text()
            if "SESSION_A" in prompt_text:
                statement = "Use inline MCP content ingest for session A."
            elif "SESSION_B" in prompt_text:
                statement = "Use inline MCP content ingest for session B."
            else:
                return ExtractedMemoryBatch(memories=[])
            return ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement=statement,
                        proposal_summary=statement,
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[1, 2],
                        confidence=0.9,
                        noise_reason=None,
                    )
                ]
            )

    first_content = _codex_inline_content(
        [
            ("user", "$brainstorming design inline MCP ingest"),
            ("assistant", "SESSION_A should be ingested."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
        session_id="same-session",
    )
    second_content = _codex_inline_content(
        [
            ("user", "$brainstorming design inline MCP ingest"),
            ("assistant", "SESSION_B should be ingested."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
        session_id="same-session",
    )

    first = service.ingest_single_session(
        str(db_path),
        content=first_content,
        extractor=PromptMemoryExtractor(),
    )
    second = service.ingest_single_session(
        str(db_path),
        content=second_content,
        extractor=PromptMemoryExtractor(),
    )

    assert first["claims"] == 1
    assert first["skipped"] is False
    assert second["claims"] == 1
    assert second["skipped"] is False
    assert first["session_id"] == second["session_id"] == "same-session"
    assert first["session_file"] != second["session_file"]


def test_ingest_single_session_same_session_id_same_claim_new_content_does_not_drift(
    db_path,
    memory_extractor,
):
    first_content = _codex_inline_content(
        [
            ("user", "$brainstorming design inline MCP ingest"),
            ("assistant", "SESSION_A wording but same extracted claim."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
        session_id="same-session",
    )
    second_content = _codex_inline_content(
        [
            ("user", "$brainstorming design inline MCP ingest"),
            ("assistant", "SESSION_B wording but same extracted claim."),
            ("user", "yes"),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
        session_id="same-session",
    )

    first = service.ingest_single_session(
        str(db_path),
        content=first_content,
        extractor=memory_extractor,
        include_issues=True,
    )
    second = service.ingest_single_session(
        str(db_path),
        content=second_content,
        extractor=memory_extractor,
        include_issues=True,
    )

    assert first["claims"] == 1
    assert first["issues"] == []
    assert first["skipped"] is False
    assert second["claims"] == 1
    assert second["issues"] == []
    assert second["skipped"] is False
    with db.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM sources").fetchone()["n"] == 2
        assert conn.execute("SELECT COUNT(*) AS n FROM claims").fetchone()["n"] == 2


def test_ingest_single_session_records_extraction_failure_issue(db_path, tmp_path):
    content = _codex_inline_content([
        ("user", "$brainstorming design inline MCP ingest"),
        ("assistant", "Use inline MCP content ingest for one session."),
        ("user", "yes"),
        ("assistant", "Spec written and ready for implementation planning."),
    ])
    log_path = tmp_path / "logs" / "ingest.jsonl"

    result = service.ingest_single_session(
        str(db_path),
        content=content,
        extractor=FailingExtractor(),
        log_path=log_path,
    )

    assert result["sources"] == 0
    assert result["claims"] == 0
    assert result["spans"] == 0
    assert result["issue_count"] == 1
    assert result["issues_omitted"] == 1
    assert result["phase"] == "design"
    assert result["skipped"] is False
    event = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert event["event"] == "ingest_session_failed"
    assert event["session_file"].startswith("inline://decision-memory-mcp/codex/")
    assert event["error_type"] == "ValidationError"
