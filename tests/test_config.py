from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from decision_memory import config, db
from decision_memory.config import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    app_dir,
    app_env_path,
    default_db_path,
    find_project_dotenv,
    load_dotenv_file,
    load_environment,
    mask_secret,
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


def test_mask_secret_hides_normal_length_values() -> None:
    assert mask_secret("") == ""
    assert mask_secret("short") == "*****"
    assert mask_secret("sk-abcdefghijklmnopqrstuvwxyz") == "sk-...wxyz"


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
                f"OPENAI_MODEL='{DEFAULT_OPENAI_MODEL}' # default model",
                "MALFORMED_LINE",
                "PLAIN=plain#not-comment",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DECISION_MEMORY_DB", "from-process.db")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("PLAIN", raising=False)

    values = load_dotenv_file(env_path, apply=True)

    assert values == {
        "DECISION_MEMORY_DB": "from-file.db",
        "OPENAI_MODEL": DEFAULT_OPENAI_MODEL,
        "PLAIN": "plain#not-comment",
    }
    assert os.environ["DECISION_MEMORY_DB"] == "from-process.db"
    assert os.environ["OPENAI_MODEL"] == DEFAULT_OPENAI_MODEL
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


def test_setup_local_non_interactive_creates_env_and_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    result = setup_local(interactive=False)

    expected_app_dir = tmp_path / "xdg" / "decision-memory"
    expected_env_path = expected_app_dir / ".env"
    expected_db_path = expected_app_dir / "decision-memory.db"
    assert result.app_dir == expected_app_dir
    assert result.env_path == expected_env_path
    assert result.db_path == expected_db_path
    assert result.schema_version == db.SCHEMA_VERSION
    assert expected_env_path.read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={expected_db_path}\n"
        "OPENAI_KEY=\n"
        f"OPENAI_BASE_URL={DEFAULT_OPENAI_BASE_URL}\n"
        f"OPENAI_MODEL={DEFAULT_OPENAI_MODEL}\n"
    )
    assert expected_db_path.exists()
    with sqlite3.connect(expected_db_path) as conn:
        schema_version = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert schema_version == str(db.SCHEMA_VERSION)


def test_setup_local_non_interactive_preserves_existing_values_and_unknown_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    env_path = tmp_path / "xdg" / "decision-memory" / ".env"
    env_path.parent.mkdir(parents=True)
    custom_db = tmp_path / "custom.db"
    env_path.write_text(
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=existing-key\n"
        "OPENAI_BASE_URL=https://llm.example/v1\n"
        "OPENAI_MODEL=custom-model\n"
        "CUSTOM=value\n",
        encoding="utf-8",
    )

    first = setup_local(interactive=False)
    second = setup_local(interactive=False)

    assert first == second
    assert env_path.read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=existing-key\n"
        "OPENAI_BASE_URL=https://llm.example/v1\n"
        "OPENAI_MODEL=custom-model\n"
        "CUSTOM=value\n"
    )
    assert first.db_path == custom_db
    assert custom_db.exists()


def test_setup_local_non_interactive_adds_missing_known_keys(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    env_path = tmp_path / "xdg" / "decision-memory" / ".env"
    env_path.parent.mkdir(parents=True)
    custom_db = tmp_path / "custom.db"
    env_path.write_text(f"DECISION_MEMORY_DB={custom_db}\nCUSTOM=value\n", encoding="utf-8")

    result = setup_local(interactive=False)

    assert result.db_path == custom_db
    assert env_path.read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=\n"
        f"OPENAI_BASE_URL={DEFAULT_OPENAI_BASE_URL}\n"
        f"OPENAI_MODEL={DEFAULT_OPENAI_MODEL}\n"
        "CUSTOM=value\n"
    )


def test_setup_local_non_interactive_writes_env_file_with_private_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    opened_modes: list[int] = []
    original_open = config.os.open

    def _recording_open(path: str | bytes, flags: int, mode: int = 0o777) -> int:
        opened_modes.append(mode)
        return original_open(path, flags, mode)

    monkeypatch.setattr(config.os, "open", _recording_open)

    result = setup_local(interactive=False)

    assert opened_modes == [0o600]
    assert result.env_path.stat().st_mode & 0o777 == 0o600


def test_setup_local_chmods_existing_env_file_before_writing_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    env_path = tmp_path / "xdg" / "decision-memory" / ".env"
    env_path.parent.mkdir(parents=True)
    env_path.write_text(
        f"DECISION_MEMORY_DB={tmp_path / 'custom.db'}\nOPENAI_KEY=existing-key\n",
        encoding="utf-8",
    )
    env_path.chmod(0o644)
    observed_write_modes: list[int] = []
    original_fdopen = config.os.fdopen

    class _AssertingFile:
        def __init__(self, file):
            self._file = file

        def __enter__(self):
            self._file.__enter__()
            return self

        def __exit__(self, *args):
            return self._file.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self._file, name)

        def write(self, data: str) -> int:
            observed_write_modes.append(env_path.stat().st_mode & 0o777)
            assert "OPENAI_KEY=existing-key" in data
            return self._file.write(data)

    def _asserting_fdopen(fd: int, *args, **kwargs):
        return _AssertingFile(original_fdopen(fd, *args, **kwargs))

    monkeypatch.setattr(config.os, "fdopen", _asserting_fdopen)

    result = setup_local(interactive=False)

    assert observed_write_modes == [0o600]
    assert result.env_path.stat().st_mode & 0o777 == 0o600


def test_setup_local_interactive_writes_prompted_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    custom_db = tmp_path / "interactive.db"
    prompts: list[str] = []
    values = iter([str(custom_db), "https://custom.example/v1", "custom-model"])

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(values)

    def fake_secret(prompt: str) -> str:
        prompts.append(prompt)
        return "custom-key"

    result = setup_local(
        interactive=True,
        input_func=fake_input,
        secret_input_func=fake_secret,
    )

    assert result.db_path == custom_db
    assert custom_db.exists()
    assert app_env_path().read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=custom-key\n"
        "OPENAI_BASE_URL=https://custom.example/v1\n"
        "OPENAI_MODEL=custom-model\n"
    )
    assert any("DECISION_MEMORY_DB" in prompt for prompt in prompts)
    assert any("OPENAI_KEY" in prompt for prompt in prompts)
    assert any("OPENAI_BASE_URL" in prompt for prompt in prompts)
    assert any("OPENAI_MODEL" in prompt for prompt in prompts)


def test_setup_local_interactive_enter_preserves_existing_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    env_path = tmp_path / "xdg" / "decision-memory" / ".env"
    env_path.parent.mkdir(parents=True)
    custom_db = tmp_path / "existing.db"
    env_path.write_text(
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=existing-secret\n"
        "OPENAI_BASE_URL=https://existing.example/v1\n"
        "OPENAI_MODEL=existing-model\n"
        "CUSTOM=value\n",
        encoding="utf-8",
    )
    prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return ""

    def fake_secret(prompt: str) -> str:
        prompts.append(prompt)
        return ""

    result = setup_local(
        interactive=True,
        input_func=fake_input,
        secret_input_func=fake_secret,
    )

    assert result.db_path == custom_db
    assert env_path.read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={custom_db}\n"
        "OPENAI_KEY=existing-secret\n"
        "OPENAI_BASE_URL=https://existing.example/v1\n"
        "OPENAI_MODEL=existing-model\n"
        "CUSTOM=value\n"
    )
    key_prompts = [prompt for prompt in prompts if "OPENAI_KEY" in prompt]
    assert key_prompts == ["OPENAI_KEY [current: exi...cret; Enter to keep]: "]
    assert "existing-secret" not in key_prompts[0]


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
        "OPENAI_KEY=project-key\n"
        "OPENAI_BASE_URL=https://project.example/v1\n"
        "OPENAI_MODEL=project-model\n"
        "OPENAI_API_KEY=old-project-key\n"
        "DECISION_MEMORY_OPENAI_MODEL=old-project-model\n"
        "PROJECT_ONLY=yes\n"
        "SHARED=project\n",
        encoding="utf-8",
    )
    for key in (
        "DECISION_MEMORY_DB",
        "OPENAI_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_API_KEY",
        "DECISION_MEMORY_OPENAI_MODEL",
        "APP_ONLY",
        "PROJECT_ONLY",
        "SHARED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["app"] == {
        "DECISION_MEMORY_DB": "app.db",
        "APP_ONLY": "yes",
        "SHARED": "app",
    }
    assert loaded["project"] == {
        "OPENAI_KEY": "project-key",
        "OPENAI_BASE_URL": "https://project.example/v1",
        "OPENAI_MODEL": "project-model",
    }
    assert find_project_dotenv() == tmp_path / "project" / ".env"
    assert os.environ["DECISION_MEMORY_DB"] == "app.db"
    assert os.environ["OPENAI_KEY"] == "project-key"
    assert os.environ["OPENAI_BASE_URL"] == "https://project.example/v1"
    assert os.environ["OPENAI_MODEL"] == "project-model"
    assert "OPENAI_API_KEY" not in os.environ
    assert "DECISION_MEMORY_OPENAI_MODEL" not in os.environ
    assert os.environ["APP_ONLY"] == "yes"
    assert "PROJECT_ONLY" not in os.environ
    assert os.environ["SHARED"] == "app"


def test_load_environment_project_key_fills_blank_generated_app_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    setup_local(interactive=False)
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_KEY=project-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["project"] == {"OPENAI_KEY": "project-key"}
    assert os.environ["OPENAI_KEY"] == "project-key"


def test_load_environment_project_key_does_not_override_nonblank_app_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    setup_local(interactive=False)
    app_env_path().write_text(
        f"DECISION_MEMORY_DB={default_db_path()}\n"
        "OPENAI_KEY=app-key\n"
        f"OPENAI_BASE_URL={DEFAULT_OPENAI_BASE_URL}\n"
        f"OPENAI_MODEL={DEFAULT_OPENAI_MODEL}\n",
        encoding="utf-8",
    )
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("OPENAI_KEY=project-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["project"] == {"OPENAI_KEY": "project-key"}
    assert os.environ["OPENAI_KEY"] == "app-key"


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
        f"DECISION_MEMORY_DB={project_db}\nOPENAI_KEY=project-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DECISION_MEMORY_DB", str(process_db))
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.chdir(project)

    loaded = load_environment()

    assert loaded["project"] == {"OPENAI_KEY": "project-key"}
    assert os.environ["DECISION_MEMORY_DB"] == str(process_db)
    assert resolve_db_path() == process_db
    assert os.environ["OPENAI_KEY"] == "project-key"
