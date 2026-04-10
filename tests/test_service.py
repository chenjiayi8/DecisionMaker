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
