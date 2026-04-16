from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from decision_memory import db
from decision_memory.config import (
    app_dir,
    app_env_path,
    default_db_path,
    find_project_dotenv,
    load_dotenv_file,
    load_environment,
    parse_dotenv_value,
    resolve_db_path,
    setup_local,
)


def test_app_dir_uses_xdg_data_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))

    assert app_dir() == tmp_path / "xdg-data" / "decision-memory"
    assert app_env_path() == app_dir() / ".env"
    assert default_db_path() == app_dir() / "decision-memory.db"


def test_parse_dotenv_value_handles_quotes_and_inline_comments() -> None:
    assert parse_dotenv_value('"abc" # comment') == "abc"
    assert parse_dotenv_value("'def' # comment") == "def"
    assert parse_dotenv_value("plain # comment") == "plain"
    assert parse_dotenv_value("plain#not-comment") == "plain#not-comment"


def test_load_dotenv_file_preserves_existing_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "\n".join(
            [
                "# comment",
                "export DECISION_MEMORY_DB=from-file.db",
                "DECISION_MEMORY_OPENAI_MODEL='gpt-5.4-mini' # default model",
                "MALFORMED_LINE",
                "PLAIN=plain#not-comment",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DECISION_MEMORY_DB", "from-process.db")
    monkeypatch.delenv("DECISION_MEMORY_OPENAI_MODEL", raising=False)
    monkeypatch.delenv("PLAIN", raising=False)

    values = load_dotenv_file(env_path, apply=True)

    assert values == {
        "DECISION_MEMORY_DB": "from-file.db",
        "DECISION_MEMORY_OPENAI_MODEL": "gpt-5.4-mini",
        "PLAIN": "plain#not-comment",
    }
    assert os.environ["DECISION_MEMORY_DB"] == "from-process.db"
    assert os.environ["DECISION_MEMORY_OPENAI_MODEL"] == "gpt-5.4-mini"
    assert os.environ["PLAIN"] == "plain#not-comment"


def test_load_dotenv_file_ignores_non_file_paths(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.mkdir()

    assert load_dotenv_file(env_path, apply=True) == {}


def test_find_project_dotenv_ignores_directory_named_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").mkdir()
    monkeypatch.chdir(project)

    assert find_project_dotenv() is None


def test_setup_local_creates_env_and_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    result = setup_local()

    expected_app_dir = tmp_path / "xdg" / "decision-memory"
    expected_env_path = expected_app_dir / ".env"
    expected_db_path = expected_app_dir / "decision-memory.db"
    assert result.app_dir == expected_app_dir
    assert result.env_path == expected_env_path
    assert result.db_path == expected_db_path
    assert result.schema_version == db.SCHEMA_VERSION
    assert expected_env_path.read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={expected_db_path}\n"
        "DECISION_MEMORY_OPENAI_MODEL=gpt-5.4-mini\n"
        "# OPENAI_API_KEY=\n"
    )
    assert expected_db_path.exists()
    with sqlite3.connect(expected_db_path) as conn:
        schema_version = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert schema_version == str(db.SCHEMA_VERSION)


def test_setup_local_is_idempotent_and_preserves_existing_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    env_path = tmp_path / "xdg" / "decision-memory" / ".env"
    env_path.parent.mkdir(parents=True)
    custom_db = tmp_path / "custom.db"
    env_path.write_text(f"DECISION_MEMORY_DB={custom_db}\nCUSTOM=value\n", encoding="utf-8")

    first = setup_local()
    second = setup_local()

    assert first == second
    assert env_path.read_text(encoding="utf-8") == f"DECISION_MEMORY_DB={custom_db}\nCUSTOM=value\n"
    assert first.db_path == custom_db
    assert custom_db.exists()


def test_resolve_db_path_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("DECISION_MEMORY_DB", str(tmp_path / "process.db"))
    app_env_path().parent.mkdir(parents=True)
    app_env_path().write_text(f"DECISION_MEMORY_DB={tmp_path / 'app.db'}\n", encoding="utf-8")

    assert resolve_db_path(tmp_path / "explicit.db") == tmp_path / "explicit.db"
    assert resolve_db_path() == tmp_path / "process.db"
    monkeypatch.delenv("DECISION_MEMORY_DB")
    assert resolve_db_path() == tmp_path / "app.db"


def test_resolve_db_path_requires_setup_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("DECISION_MEMORY_DB", raising=False)

    with pytest.raises(
        db.ValidationError,
        match="Decision Memory is not configured. Run: decision-memory setup-local",
    ):
        resolve_db_path()


def test_resolve_db_path_reports_missing_database(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    missing_db = tmp_path / "missing.db"
    monkeypatch.setenv("DECISION_MEMORY_DB", str(missing_db))

    with pytest.raises(
        db.ValidationError,
        match="Decision Memory database was not found. Run: decision-memory setup-local",
    ):
        resolve_db_path(must_exist=True)


def test_load_environment_reads_app_env_before_allowed_project_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app_data = tmp_path / "xdg"
    project = tmp_path / "project" / "nested"
    project.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(app_data))
    app_env_path().parent.mkdir(parents=True)
    app_env_path().write_text(
        "DECISION_MEMORY_DB=app.db\nAPP_ONLY=yes\nSHARED=app\n",
        encoding="utf-8",
    )
    (tmp_path / "project" / ".env").write_text(
        "DECISION_MEMORY_DB=project.db\n"
        "OPENAI_API_KEY=project-key\n"
        "DECISION_MEMORY_OPENAI_MODEL=project-model\n"
        "PROJECT_ONLY=yes\n"
        "SHARED=project\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DECISION_MEMORY_DB", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DECISION_MEMORY_OPENAI_MODEL", raising=False)
    monkeypatch.delenv("APP_ONLY", raising=False)
    monkeypatch.delenv("PROJECT_ONLY", raising=False)
    monkeypatch.delenv("SHARED", raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["app"] == {
        "DECISION_MEMORY_DB": "app.db",
        "APP_ONLY": "yes",
        "SHARED": "app",
    }
    assert loaded["project"] == {
        "OPENAI_API_KEY": "project-key",
        "DECISION_MEMORY_OPENAI_MODEL": "project-model",
    }
    assert find_project_dotenv() == tmp_path / "project" / ".env"
    assert os.environ["DECISION_MEMORY_DB"] == "app.db"
    assert os.environ["OPENAI_API_KEY"] == "project-key"
    assert os.environ["DECISION_MEMORY_OPENAI_MODEL"] == "project-model"
    assert os.environ["APP_ONLY"] == "yes"
    assert "PROJECT_ONLY" not in os.environ
    assert os.environ["SHARED"] == "app"


def test_load_environment_preserves_process_db_as_explicit_session_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    process_db = tmp_path / "process.db"
    app_db = tmp_path / "app.db"
    project_db = tmp_path / "project.db"
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    app_env_path().parent.mkdir(parents=True)
    app_env_path().write_text(f"DECISION_MEMORY_DB={app_db}\n", encoding="utf-8")
    (project / ".env").write_text(
        f"DECISION_MEMORY_DB={project_db}\nOPENAI_API_KEY=project-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DECISION_MEMORY_DB", str(process_db))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["project"] == {"OPENAI_API_KEY": "project-key"}
    assert os.environ["DECISION_MEMORY_DB"] == str(process_db)
    assert resolve_db_path() == process_db
    assert os.environ["OPENAI_API_KEY"] == "project-key"
