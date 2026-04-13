from __future__ import annotations

import subprocess

import pytest

from decision_memory import db, service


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
