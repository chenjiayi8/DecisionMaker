from __future__ import annotations

import getpass
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from . import db

APP_NAME = "decision-memory"
OPENAI_KEY_ENV = "OPENAI_KEY"
OPENAI_BASE_URL_ENV = "OPENAI_BASE_URL"
OPENAI_MODEL_ENV = "OPENAI_MODEL"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-5.4-mini"
CONFIGURATION_REQUIRED_MESSAGE = (
    "Decision Memory is not configured. Run: decision-memory setup-local"
)
DATABASE_MISSING_MESSAGE = (
    "Decision Memory database was not found. Run: decision-memory setup-local"
)
PROJECT_ENV_FALLBACK_KEYS = frozenset(
    {OPENAI_KEY_ENV, OPENAI_BASE_URL_ENV, OPENAI_MODEL_ENV}
)
KNOWN_ENV_KEYS = (
    "DECISION_MEMORY_DB",
    OPENAI_KEY_ENV,
    OPENAI_BASE_URL_ENV,
    OPENAI_MODEL_ENV,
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
            current_value = os.environ.get(key)
            if current_value is None or current_value.strip() == "":
                os.environ[key] = value
    return loaded


def _expand_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def _path_from_values(values: Mapping[str, str]) -> Path | None:
    db_path = values.get("DECISION_MEMORY_DB")
    if db_path:
        return _expand_path(db_path)
    return None


def _default_env_values(db_path: Path) -> dict[str, str]:
    return {
        "DECISION_MEMORY_DB": str(db_path),
        OPENAI_KEY_ENV: "",
        OPENAI_BASE_URL_ENV: DEFAULT_OPENAI_BASE_URL,
        OPENAI_MODEL_ENV: DEFAULT_OPENAI_MODEL,
    }


def _merged_env_values(existing: Mapping[str, str], defaults: Mapping[str, str]) -> dict[str, str]:
    merged = dict(existing)
    for key, value in defaults.items():
        if not merged.get(key):
            merged[key] = value
    return merged


def _serialize_env(values: Mapping[str, str]) -> str:
    lines: list[str] = []
    emitted: set[str] = set()
    for key in KNOWN_ENV_KEYS:
        if key in values:
            lines.append(f"{key}={values[key]}")
            emitted.add(key)
    for key, value in values.items():
        if key not in emitted:
            lines.append(f"{key}={value}")
    return "\n".join(lines) + "\n"


def _write_env_file(env_path: Path, values: Mapping[str, str]) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(env_path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        file = os.fdopen(fd, "w", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with file:
        file.write(_serialize_env(values))


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:3]}...{value[-4:]}"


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


def _prompt_env_values(
    values: Mapping[str, str],
    input_func: Callable[[str], str],
    secret_input_func: Callable[[str], str],
) -> dict[str, str]:
    updated = dict(values)

    db_prompt = f"DECISION_MEMORY_DB [{updated['DECISION_MEMORY_DB']}]: "
    db_value = input_func(db_prompt).strip()
    if db_value:
        updated["DECISION_MEMORY_DB"] = db_value

    current_key = updated.get(OPENAI_KEY_ENV, "")
    key_label = mask_secret(current_key) if current_key else "blank"
    key_prompt = f"{OPENAI_KEY_ENV} [current: {key_label}; Enter to keep]: "
    try:
        key_value = secret_input_func(key_prompt).strip()
    except (EOFError, OSError):
        key_value = input_func(key_prompt).strip()
    if key_value:
        updated[OPENAI_KEY_ENV] = key_value

    base_url_prompt = f"{OPENAI_BASE_URL_ENV} [{updated[OPENAI_BASE_URL_ENV]}]: "
    base_url = input_func(base_url_prompt).strip()
    if base_url:
        updated[OPENAI_BASE_URL_ENV] = base_url

    model_prompt = f"{OPENAI_MODEL_ENV} [{updated[OPENAI_MODEL_ENV]}]: "
    model = input_func(model_prompt).strip()
    if model:
        updated[OPENAI_MODEL_ENV] = model

    return updated


def setup_local(
    interactive: bool = True,
    input_func: Callable[[str], str] = input,
    secret_input_func: Callable[[str], str] = getpass.getpass,
) -> LocalSetupResult:
    directory = app_dir()
    directory.mkdir(parents=True, exist_ok=True)
    _chmod_best_effort(directory, 0o700)

    env_path = app_env_path()
    existing_values = load_dotenv_file(env_path)
    defaults = _default_env_values(default_db_path())
    env_values = _merged_env_values(existing_values, defaults)

    if interactive:
        env_values = _prompt_env_values(env_values, input_func, secret_input_func)

    _write_env_file(env_path, env_values)
    _chmod_best_effort(env_path, 0o600)

    resolved_db_path = _path_from_values(env_values) or default_db_path()
    schema_version = db.initialize_database(resolved_db_path)
    _chmod_best_effort(resolved_db_path, 0o600)

    return LocalSetupResult(
        app_dir=directory,
        env_path=env_path,
        db_path=resolved_db_path,
        schema_version=schema_version,
    )
