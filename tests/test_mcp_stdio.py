from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from decision_memory import config, db


class FakeServer:
    def __init__(self) -> None:
        self.ran = False

    def run(self) -> None:
        self.ran = True


@pytest.fixture(autouse=True)
def _isolated_mcp_stdio_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.delenv("DECISION_MEMORY_DB", raising=False)


def test_installed_command_points_to_stdio_entrypoint() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert (
        pyproject["project"]["scripts"]["decision-memory-mcp"]
        == "decision_memory.mcp_stdio:main"
    )


def test_build_server_uses_configured_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from decision_memory import mcp_stdio

    configured_db = tmp_path / "configured.db"
    configured_db.touch()
    config.app_env_path().parent.mkdir(parents=True)
    config.app_env_path().write_text(f"DECISION_MEMORY_DB={configured_db}\n", encoding="utf-8")
    seen_db_paths: list[str] = []
    fake_server = FakeServer()

    def fake_create_server(db_path: str) -> FakeServer:
        seen_db_paths.append(db_path)
        return fake_server

    monkeypatch.setattr(mcp_stdio, "create_server", fake_create_server)

    assert mcp_stdio.build_server() is fake_server
    assert seen_db_paths == [str(configured_db)]


def test_build_server_explicit_db_overrides_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from decision_memory import mcp_stdio

    configured_db = tmp_path / "configured.db"
    explicit_db = tmp_path / "explicit.db"
    configured_db.touch()
    explicit_db.touch()
    monkeypatch.setenv("DECISION_MEMORY_DB", str(configured_db))
    seen_db_paths: list[str] = []

    def fake_create_server(db_path: str) -> FakeServer:
        seen_db_paths.append(db_path)
        return FakeServer()

    monkeypatch.setattr(mcp_stdio, "create_server", fake_create_server)

    mcp_stdio.build_server(str(explicit_db))

    assert seen_db_paths == [str(explicit_db)]


def test_build_server_reports_missing_config() -> None:
    from decision_memory import mcp_stdio

    with pytest.raises(db.ValidationError, match="Decision Memory is not configured"):
        mcp_stdio.build_server()


def test_mcp_stdio_main_runs_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from decision_memory import mcp_stdio

    fake_server = FakeServer()
    loaded_environment = False
    seen_db_paths: list[str | None] = []
    explicit_db = tmp_path / "server.db"

    def fake_load_environment() -> dict[str, dict[str, str]]:
        nonlocal loaded_environment
        loaded_environment = True
        return {"app": {}, "project": {}}

    def fake_build_server(db_path: str | None = None) -> FakeServer:
        seen_db_paths.append(db_path)
        return fake_server

    monkeypatch.setattr(mcp_stdio.config, "load_environment", fake_load_environment)
    monkeypatch.setattr(mcp_stdio, "build_server", fake_build_server)

    assert mcp_stdio.main(["--db", str(explicit_db)]) == 0
    assert loaded_environment is True
    assert seen_db_paths == [str(explicit_db)]
    assert fake_server.ran is True


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (db.ValidationError("database unavailable"), "database unavailable"),
        (RuntimeError("mcp dependency unavailable"), "mcp dependency unavailable"),
    ],
)
def test_mcp_stdio_main_prints_errors_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    from decision_memory import mcp_stdio

    def fail_build_server(db_path: str | None = None) -> FakeServer:
        raise error

    monkeypatch.setattr(mcp_stdio.config, "load_environment", lambda: {"app": {}, "project": {}})
    monkeypatch.setattr(mcp_stdio, "build_server", fail_build_server)

    assert mcp_stdio.main([]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"{message}\n"
