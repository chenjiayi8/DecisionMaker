from __future__ import annotations

import json
import subprocess

import pytest

from decision_memory import db, service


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
