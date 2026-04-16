from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from . import db

APP_NAME = "decision-memory"
CONFIGURATION_REQUIRED_MESSAGE = (
    "Decision Memory is not configured. Run: decision-memory setup-local"
)
DATABASE_MISSING_MESSAGE = (
    "Decision Memory database was not found. Run: decision-memory setup-local"
)
PROJECT_ENV_FALLBACK_KEYS = frozenset(
    {"OPENAI_API_KEY", "DECISION_MEMORY_OPENAI_MODEL"}
)


@dataclass(frozen=True)
class LocalSetupResult:
    app_dir: Path
    env_path: Path
    db_path: Path
    schema_version: int


def app_dir() -> Path:
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        return Path(xdg_data_home).expanduser() / APP_NAME
    return Path.home() / ".local" / "share" / APP_NAME


def app_env_path() -> Path:
    return app_dir() / ".env"


def default_db_path() -> Path:
    return app_dir() / "decision-memory.db"


def parse_dotenv_value(raw_value: str) -> str:
    value = raw_value.strip()
    if not value:
        return ""

    quote = value[0]
    if quote in {"'", '"'}:
        closing_quote = value.find(quote, 1)
        if closing_quote != -1:
            return value[1:closing_quote]
        return value[1:]

    for index, character in enumerate(value):
        if character == "#" and index > 0 and value[index - 1].isspace():
            return value[:index].rstrip()
    return value


def load_dotenv_file(path: str | Path, apply: bool = False) -> dict[str, str]:
    env_path = Path(path)
    if not env_path.is_file():
        return {}

    values: dict[str, str] = {}
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = parse_dotenv_value(raw_value)
        values[key] = value
        if apply and key not in os.environ:
            os.environ[key] = value
    return values


def find_project_dotenv(start: str | Path | None = None) -> Path | None:
    current = Path.cwd() if start is None else Path(start)
    if current.is_file():
        current = current.parent
    current = current.resolve()
    for directory in (current, *current.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_environment() -> dict[str, dict[str, str]]:
    app_path = app_env_path()
    loaded = {"app": load_dotenv_file(app_path, apply=True), "project": {}}

    project_path = find_project_dotenv()
    if project_path is not None and project_path.resolve() != app_path.resolve():
        project_values = load_dotenv_file(project_path)
        loaded["project"] = {
            key: value
            for key, value in project_values.items()
            if key in PROJECT_ENV_FALLBACK_KEYS
        }
        for key, value in loaded["project"].items():
            if key not in os.environ:
                os.environ[key] = value
    return loaded


def _expand_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def _path_from_values(values: Mapping[str, str]) -> Path | None:
    db_path = values.get("DECISION_MEMORY_DB")
    if db_path:
        return _expand_path(db_path)
    return None


def resolve_db_path(db_path: str | Path | None = None, must_exist: bool = False) -> Path:
    if db_path is not None:
        resolved = _expand_path(db_path)
    elif os.environ.get("DECISION_MEMORY_DB"):
        resolved = _expand_path(os.environ["DECISION_MEMORY_DB"])
    else:
        resolved = _path_from_values(load_dotenv_file(app_env_path()))
        if resolved is None:
            raise db.ValidationError(CONFIGURATION_REQUIRED_MESSAGE)

    if must_exist and not resolved.exists():
        raise db.ValidationError(DATABASE_MISSING_MESSAGE)
    return resolved


def _chmod_best_effort(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:
        pass


def _default_env_content(db_path: Path) -> str:
    return (
        f"DECISION_MEMORY_DB={db_path}\n"
        "DECISION_MEMORY_OPENAI_MODEL=gpt-5.4-mini\n"
        "# OPENAI_API_KEY=\n"
    )


def setup_local() -> LocalSetupResult:
    directory = app_dir()
    directory.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(directory, 0o700)

    env_path = app_env_path()
    if not env_path.exists():
        env_path.write_text(_default_env_content(default_db_path()), encoding="utf-8")
    _chmod_best_effort(env_path, 0o600)

    env_values = load_dotenv_file(env_path)
    resolved_db_path = _path_from_values(env_values) or default_db_path()
    schema_version = db.initialize_database(resolved_db_path)
    _chmod_best_effort(resolved_db_path, 0o600)

    return LocalSetupResult(
        app_dir=directory,
        env_path=env_path,
        db_path=resolved_db_path,
        schema_version=schema_version,
    )
