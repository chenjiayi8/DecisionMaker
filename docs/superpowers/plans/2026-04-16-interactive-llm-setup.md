# Interactive LLM Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `decision-memory setup-local` configure OpenAI-compatible LLM settings interactively by default while preserving a non-interactive automation path. This keeps setup-local interactive by default for humans and script-safe when `--non-interactive` is used.

**Architecture:** Keep setup and dotenv behavior centralized in `src/decision_memory/config.py`, expose only a `--non-interactive` CLI switch in `src/decision_memory/cli.py`, and update `src/decision_memory/extract/llm.py` to read the new provider-neutral env names. Tests are updated first to pin the hard migration from old names to `OPENAI_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`.

**Tech Stack:** Python 3.12, argparse, pathlib, getpass, pytest, ruff, OpenAI Python SDK.

---

## Scope Check

The approved spec covers one subsystem: local setup and LLM provider configuration for the existing CLI/ingest flow. It does not need decomposition into multiple feature plans.

## File Structure

- Modify `src/decision_memory/config.py`
  - Own constants for new LLM env keys.
  - Own dotenv read/write and known-key ordering.
  - Own prompt helpers and key masking.
  - Own `setup_local(interactive: bool = True)`.
- Modify `src/decision_memory/cli.py`
  - Add `setup-local --non-interactive`.
  - Pass the interactive setting into `config.setup_local()`.
- Modify `src/decision_memory/extract/llm.py`
  - Read `OPENAI_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` only.
  - Pass `base_url` into `OpenAI(...)`.
- Modify `tests/test_config.py`
  - Pin default env file content, non-interactive preservation, interactive prompting, key masking, and project env fallback.
- Modify `tests/test_cli.py`
  - Use `setup-local --non-interactive` in tests that need script-safe setup.
  - Pin new LLM env behavior through the CLI ingest path.
- Modify `tests/test_llm_extraction.py`
  - Pin extractor env reads, old-name ignoring, default base URL/model, and error messages.
- Modify `tests/test_ci_workflow.py`
  - Pin README mentions for new setup and env names.
- Modify `README.md`
  - Document interactive setup, non-interactive setup, OpenAI-compatible provider config, and breaking env migration.

---

### Task 1: Pin config-level non-interactive dotenv behavior

**Files:**
- Modify: `tests/test_config.py`
- Modify: `src/decision_memory/config.py`

- [ ] **Step 1: Write failing config tests for new env keys and non-interactive setup**

In `tests/test_config.py`, update the import block to include the new helper and constants:

```python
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
```

Replace `test_setup_local_creates_env_and_database` with:

```python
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
        "OPENAI_BASE_URL=https://api.openai.com/v1\n"
        "OPENAI_MODEL=gpt-5.4-mini\n"
    )
    assert expected_db_path.exists()
    with sqlite3.connect(expected_db_path) as conn:
        schema_version = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    assert schema_version == str(db.SCHEMA_VERSION)
```

Replace `test_setup_local_is_idempotent_and_preserves_existing_env` with:

```python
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
```

Add this new test after the idempotency test:

```python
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
        "OPENAI_BASE_URL=https://api.openai.com/v1\n"
        "OPENAI_MODEL=gpt-5.4-mini\n"
        "CUSTOM=value\n"
    )
```

Replace `test_load_environment_reads_app_env_before_allowed_project_env` with:

```python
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
```

Replace `test_load_environment_preserves_process_db_as_explicit_session_override` with:

```python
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
```

Add this test near the dotenv parsing tests:

```python
def test_mask_secret_hides_normal_length_values() -> None:
    assert mask_secret("") == ""
    assert mask_secret("short") == "*****"
    assert mask_secret("sk-abcdefghijklmnopqrstuvwxyz") == "sk-...wxyz"
```

- [ ] **Step 2: Run config tests and confirm they fail**

Run:

```bash
pytest tests/test_config.py -q
```

Expected result: failures mention missing `DEFAULT_OPENAI_BASE_URL`, `DEFAULT_OPENAI_MODEL`, `mask_secret`, and `setup_local()` not accepting `interactive`.

- [ ] **Step 3: Implement config constants, dotenv writer, non-interactive setup, and masking**

In `src/decision_memory/config.py`, add imports:

```python
import getpass
from collections.abc import Callable
```

Replace the existing LLM constants near the top with:

```python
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
```

Add these helpers after `_path_from_values`:

```python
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
    env_path.write_text(_serialize_env(values), encoding="utf-8")


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:3]}...{value[-4:]}"
```

Replace `_default_env_content` with no remaining callers by deleting the function.

Replace `setup_local()` with:

```python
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
```

Add this prompt helper just before `setup_local()`; Task 3 will add focused interactive tests for it, but defining it now keeps `setup_local(interactive=True)` callable:

```python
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
```

- [ ] **Step 4: Run config tests and commit**

Run:

```bash
pytest tests/test_config.py -q
```

Expected result: all `tests/test_config.py` tests pass.

Commit:

```bash
git add src/decision_memory/config.py tests/test_config.py
git commit -m "Configure local LLM env defaults"
```

---

### Task 2: Add CLI `--non-interactive` and update CLI tests for new env names

**Files:**
- Modify: `src/decision_memory/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI tests and update setup calls**

In `tests/test_cli.py`, update `_isolated_cli_environment` to clear the new and old env names:

```python
@pytest.fixture(autouse=True)
def _isolated_cli_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    for key in (
        "DECISION_MEMORY_DB",
        "OPENAI_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "DECISION_MEMORY_OPENAI_MODEL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
```

Replace every `main(["setup-local"])` in non-interactive test paths with:

```python
main(["setup-local", "--non-interactive"])
```

Specifically update these tests:

- `test_cli_setup_local_creates_configured_database`
- `test_cli_search_uses_configured_database_when_db_omitted`
- `test_cli_ignores_non_file_project_env_for_setup_and_explicit_db`
- `test_cli_explicit_db_overrides_configured_database`
- `test_cli_ingest_uses_app_env_openai_key_and_db`
- `test_cli_ingest_uses_project_openai_env_with_app_configured_db`

In `test_cli_setup_local_creates_configured_database`, add:

```python
    assert config.app_env_path().read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={config.default_db_path()}\n"
        "OPENAI_KEY=\n"
        "OPENAI_BASE_URL=https://api.openai.com/v1\n"
        "OPENAI_MODEL=gpt-5.4-mini\n"
    )
```

Replace the app-env ingest test body setup with new names:

```python
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
```

Update its assertion:

```python
    assert created_clients == [
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
    ]
```

Replace the project-env ingest test `.env` setup with:

```python
    (project_dir / ".env").write_text(
        f"DECISION_MEMORY_DB={project_db}\n"
        "OPENAI_KEY=project-env-key\n"
        "OPENAI_BASE_URL=https://project.example/v1\n"
        "OPENAI_MODEL=project-env-model\n",
        encoding="utf-8",
    )
```

Update its assertion:

```python
    assert created_clients == [
        {"api_key": "project-env-key", "base_url": "https://project.example/v1"},
        {"api_key": "project-env-key", "base_url": "https://project.example/v1"},
    ]
```

Replace `test_cli_ingest_requires_openai_configuration` with:

```python
def test_cli_ingest_requires_openai_configuration(db_path, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    fixtures_dir = Path(__file__).parent / "fixtures"

    assert (
        main(
            [
                "ingest",
                "--db",
                str(db_path),
                "--claude-dir",
                str(fixtures_dir),
                "--codex-dir",
                str(fixtures_dir),
            ]
        )
        == 2
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["error_code"] == "invalid_input"
    assert "OPENAI_KEY" in payload["message"]
    assert "setup-local" in payload["message"]
```

Replace `test_cli_ingest_loads_project_dotenv` with:

```python
def test_cli_ingest_loads_project_dotenv(db_path, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    project_dir = tmp_path / "project"
    nested_dir = project_dir / "nested" / "work"
    nested_dir.mkdir(parents=True)
    (project_dir / ".env").write_text(
        'OPENAI_KEY="dotenv-key" # local dev key\n'
        "OPENAI_BASE_URL='https://dotenv.example/v1' # local base URL\n"
        "OPENAI_MODEL='dotenv-model' # local model\n"
    )
    monkeypatch.chdir(nested_dir)
    fixtures_dir = Path(__file__).parent / "fixtures"
    created_clients = []
    seen_models = []

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert (
        main(
            [
                "ingest",
                "--db",
                str(db_path),
                "--claude-dir",
                str(fixtures_dir),
                "--codex-dir",
                str(fixtures_dir),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["sources"] == 2
    assert created_clients == [
        {"api_key": "dotenv-key", "base_url": "https://dotenv.example/v1"},
        {"api_key": "dotenv-key", "base_url": "https://dotenv.example/v1"},
    ]
    assert seen_models
    assert set(seen_models) == {"dotenv-model"}
```

Replace `test_cli_ingest_preserves_exported_environment_over_dotenv` with:

```python
def test_cli_ingest_preserves_exported_environment_over_dotenv(
    db_path, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENAI_KEY", "exported-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://exported.example/v1")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".env").write_text(
        "OPENAI_KEY=dotenv-key\n"
        "OPENAI_BASE_URL=https://dotenv.example/v1\n"
        "OPENAI_MODEL=dotenv-model\n"
    )
    monkeypatch.chdir(project_dir)
    fixtures_dir = Path(__file__).parent / "fixtures"
    created_clients = []
    seen_models = []

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert (
        main(
            [
                "ingest",
                "--db",
                str(db_path),
                "--claude-dir",
                str(fixtures_dir),
                "--codex-dir",
                str(fixtures_dir),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["sources"] == 2
    assert created_clients == [
        {"api_key": "exported-key", "base_url": "https://exported.example/v1"},
        {"api_key": "exported-key", "base_url": "https://exported.example/v1"},
    ]
    assert seen_models
    assert set(seen_models) == {"dotenv-model"}
```

Add a new test near setup-local tests:

```python
def test_cli_setup_local_defaults_to_interactive(monkeypatch, capsys):
    prompts = []
    values = iter(["", "https://custom.example/v1", "custom-model"])

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(values)

    def fake_secret(prompt: str) -> str:
        prompts.append(prompt)
        return "interactive-key"

    monkeypatch.setattr(config, "input", fake_input)
    monkeypatch.setattr(config.getpass, "getpass", fake_secret)

    assert main(["setup-local"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert Path(payload["db_path"]) == config.default_db_path()
    assert config.app_env_path().read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={config.default_db_path()}\n"
        "OPENAI_KEY=interactive-key\n"
        "OPENAI_BASE_URL=https://custom.example/v1\n"
        "OPENAI_MODEL=custom-model\n"
    )
    assert any("DECISION_MEMORY_DB" in prompt for prompt in prompts)
    assert any("OPENAI_KEY" in prompt for prompt in prompts)
```

- [ ] **Step 2: Run CLI tests and confirm failures**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected result: failures mention unrecognized `--non-interactive`, old extractor env names, and missing `base_url` client args.

- [ ] **Step 3: Implement CLI parser support**

In `src/decision_memory/cli.py`, replace:

```python
    subparsers.add_parser("setup-local")
```

with:

```python
    setup = subparsers.add_parser("setup-local")
    setup.add_argument("--non-interactive", action="store_true")
```

Replace the `setup-local` branch in `run_command` with:

```python
    if args.command == "setup-local":
        result = config.setup_local(interactive=not args.non_interactive)
        return {
            "app_dir": str(result.app_dir),
            "env_path": str(result.env_path),
            "db_path": str(result.db_path),
            "schema_version": result.schema_version,
        }
```

- [ ] **Step 4: Run CLI tests and commit parser/config-compatible changes**

Run:

```bash
pytest tests/test_cli.py -q
```

Expected result: tests that do not depend on `llm.py` may pass; tests that exercise ingest may still fail until Task 4 updates `llm.py`. If failures are only from old extractor env behavior, proceed to commit parser and CLI test changes together with Task 4. If there are parser/setup failures, fix them before continuing.

Commit only if `tests/test_cli.py::test_cli_setup_local_defaults_to_interactive` and `tests/test_cli.py::test_cli_setup_local_creates_configured_database` pass:

```bash
git add src/decision_memory/cli.py tests/test_cli.py
git commit -m "Add script-safe setup-local flag"
```

---

### Task 3: Complete interactive config prompt coverage

**Files:**
- Modify: `tests/test_config.py`
- Modify: `src/decision_memory/config.py`

- [ ] **Step 1: Add focused interactive setup tests**

Append these tests to `tests/test_config.py` after the non-interactive setup tests:

```python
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
```

- [ ] **Step 2: Run focused config tests and confirm failure if prompt details differ**

Run:

```bash
pytest tests/test_config.py::test_setup_local_interactive_writes_prompted_values tests/test_config.py::test_setup_local_interactive_enter_preserves_existing_values -q
```

Expected result: pass if Task 1 implementation already matches; otherwise failure points to prompt helper adjustments.

- [ ] **Step 3: Adjust prompt helper only if tests fail**

If the test from Step 2 fails because prompt text differs, set `_prompt_env_values()` in `src/decision_memory/config.py` exactly to:

```python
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
```

- [ ] **Step 4: Run config tests and commit interactive coverage**

Run:

```bash
pytest tests/test_config.py -q
```

Expected result: all config tests pass.

Commit:

```bash
git add src/decision_memory/config.py tests/test_config.py
git commit -m "Test interactive setup-local prompts"
```

---

### Task 4: Migrate OpenAI extractor to new env names and base URL

**Files:**
- Modify: `tests/test_llm_extraction.py`
- Modify: `src/decision_memory/extract/llm.py`
- Modify: `tests/test_cli.py` if ingest tests still fail from expected client args

- [ ] **Step 1: Replace extractor env tests**

In `tests/test_llm_extraction.py`, replace `test_openai_extractor_requires_api_key` with:

```python
def test_openai_extractor_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    with pytest.raises(ValidationError, match="OPENAI_KEY"):
        OpenAIExtractor.from_env()
```

Replace `test_openai_extractor_requires_non_blank_api_key` with:

```python
def test_openai_extractor_requires_non_blank_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_KEY", "   ")

    with pytest.raises(ValidationError, match="OPENAI_KEY"):
        OpenAIExtractor.from_env()
```

Replace `test_openai_extractor_blank_model_env_falls_back_to_default` with:

```python
def test_openai_extractor_blank_model_and_base_url_fall_back_to_defaults(monkeypatch):
    created_clients = []
    monkeypatch.setenv("OPENAI_KEY", " test-key ")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_MODEL", "")

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient()

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    extractor = OpenAIExtractor.from_env()

    assert extractor.model == llm.DEFAULT_MODEL
    assert created_clients == [
        {"api_key": "test-key", "base_url": "https://api.openai.com/v1"}
    ]
```

Add this test after the default fallback test:

```python
def test_openai_extractor_uses_openai_compatible_base_url(monkeypatch):
    created_clients = []
    monkeypatch.setenv("OPENAI_KEY", " compatible-key ")
    monkeypatch.setenv("OPENAI_BASE_URL", " https://compatible.example/v1 ")
    monkeypatch.setenv("OPENAI_MODEL", " compatible-model ")

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient()

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    extractor = OpenAIExtractor.from_env()

    assert extractor.model == "compatible-model"
    assert created_clients == [
        {"api_key": "compatible-key", "base_url": "https://compatible.example/v1"}
    ]


def test_openai_extractor_ignores_old_env_names(monkeypatch):
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "old-key")
    monkeypatch.setenv("DECISION_MEMORY_OPENAI_MODEL", "old-model")

    with pytest.raises(ValidationError, match="OPENAI_KEY"):
        OpenAIExtractor.from_env()
```

- [ ] **Step 2: Run extractor tests and confirm failure**

Run:

```bash
pytest tests/test_llm_extraction.py::test_openai_extractor_requires_api_key tests/test_llm_extraction.py::test_openai_extractor_requires_non_blank_api_key tests/test_llm_extraction.py::test_openai_extractor_blank_model_and_base_url_fall_back_to_defaults tests/test_llm_extraction.py::test_openai_extractor_uses_openai_compatible_base_url tests/test_llm_extraction.py::test_openai_extractor_ignores_old_env_names -q
```

Expected result: failures because `llm.py` still reads old env names and does not pass `base_url`.

- [ ] **Step 3: Implement extractor env migration**

In `src/decision_memory/extract/llm.py`, add:

```python
DEFAULT_BASE_URL = "https://api.openai.com/v1"
```

immediately after:

```python
DEFAULT_MODEL = "gpt-5.4-mini"
```

Replace `OpenAIExtractor.from_env()` with:

```python
    @classmethod
    def from_env(cls) -> "OpenAIExtractor":
        api_key = os.environ.get("OPENAI_KEY", "").strip()
        if not api_key:
            raise ValidationError(
                "OPENAI_KEY is required for LLM memory extraction. "
                "Run: decision-memory setup-local or edit ~/.local/share/decision-memory/.env"
            )
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL
        model = os.environ.get("OPENAI_MODEL", "")
        return cls(
            client=OpenAI(api_key=api_key, base_url=base_url),
            model=model.strip() if model and model.strip() else DEFAULT_MODEL,
        )
```

- [ ] **Step 4: Run extractor and CLI ingest tests**

Run:

```bash
pytest tests/test_llm_extraction.py tests/test_cli.py -q
```

Expected result: both files pass. If `tests/test_cli.py` fails because `_fake_openai` expected old kwargs, update the relevant test expected lists to include `base_url` exactly as shown in Task 2.

- [ ] **Step 5: Commit LLM migration**

```bash
git add src/decision_memory/extract/llm.py tests/test_llm_extraction.py tests/test_cli.py
git commit -m "Migrate extraction config to OpenAI-compatible env"
```

---

### Task 5: Update README and README-check tests

**Files:**
- Modify: `README.md`
- Modify: `tests/test_ci_workflow.py`

- [ ] **Step 1: Update README test expectations**

In `tests/test_ci_workflow.py`, replace `test_readme_documents_local_production_commands` with:

```python
def test_readme_documents_local_production_commands():
    readme = README.read_text(encoding="utf-8")

    for expected in (
        "pipx install",
        "decision-memory setup-local",
        "decision-memory setup-local --non-interactive",
        "decision-memory search-claims --query sqlite",
        "decision-memory ingest",
        "decision-memory-mcp",
        "~/.local/share/decision-memory/.env",
        "OPENAI_KEY",
        "OPENAI_BASE_URL=https://api.openai.com/v1",
        "OPENAI_MODEL=gpt-5.4-mini",
        "OpenAI-compatible",
        "stdio",
        "Avoid running multiple ingests concurrently",
        '"option_id":"sqlite"',
        '"label":"SQLite"',
        '"features"',
    ):
        assert expected in readme

    options_examples = _options_json_examples(readme)
    assert options_examples
    for options_json in options_examples:
        parsed_options = parse_options_json(options_json)
        assert parsed_options
```

- [ ] **Step 2: Run README test and confirm failure**

Run:

```bash
pytest tests/test_ci_workflow.py::test_readme_documents_local_production_commands -q
```

Expected result: failure for missing `--non-interactive`, new env names, or OpenAI-compatible wording.

- [ ] **Step 3: Update README local setup section**

In `README.md`, replace the paragraph and dotenv block under “Initialize the single-machine production folder and database” with:

````markdown
Initialize the single-machine production folder, database, and LLM provider settings:

```bash
decision-memory setup-local
```

By default this is interactive. Press Enter to accept the shown defaults, or enter custom values for an OpenAI-compatible provider. It creates `~/.local/share/decision-memory/.env` and `~/.local/share/decision-memory/decision-memory.db` with permissions tightened where the OS allows it. The generated `.env` content is equivalent to:

```dotenv
DECISION_MEMORY_DB=~/.local/share/decision-memory/decision-memory.db
OPENAI_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

`OPENAI_KEY` is required only for `decision-memory ingest`, which sends best-effort redacted dialogue windows to the configured OpenAI-compatible endpoint with `store=false`. `OPENAI_BASE_URL` defaults to OpenAI's API endpoint; set it to another `/v1` endpoint for compatible providers. Do not ingest transcripts that cannot be sent to the configured provider. Query commands and MCP reads use the existing SQLite data without calling the provider after ingestion.

For CI, scripts, or users who prefer to edit `.env` manually, use:

```bash
decision-memory setup-local --non-interactive
```
````

The final README must render valid shell and dotenv code fences.

- [ ] **Step 4: Update any remaining README old env mentions**

Search:

```bash
grep -n "OPENAI_API_KEY\|DECISION_MEMORY_OPENAI_MODEL" README.md
```

Expected result: no output.

If matches remain, replace `OPENAI_API_KEY` with `OPENAI_KEY` and replace `DECISION_MEMORY_OPENAI_MODEL` with `OPENAI_MODEL`.

- [ ] **Step 5: Run README tests and commit docs**

Run:

```bash
pytest tests/test_ci_workflow.py -q
```

Expected result: all CI workflow tests pass.

Commit:

```bash
git add README.md tests/test_ci_workflow.py
git commit -m "Document interactive LLM setup"
```

---

### Task 6: Full verification and final commit hygiene

**Files:**
- Review all modified files from Tasks 1-5.

- [ ] **Step 1: Run formatting/lint checks**

Run:

```bash
ruff check .
```

Expected result:

```text
All checks passed!
```

If ruff reports import ordering or lint failures, fix the named files and rerun `ruff check .`.

- [ ] **Step 2: Run full test suite**

Run:

```bash
pytest -q
```

Expected result: all non-skipped tests pass.

- [ ] **Step 3: Run a manual non-interactive smoke test in an isolated data home**

Run:

```bash
smoke_home=$(mktemp -d)
XDG_DATA_HOME="$smoke_home" python -m decision_memory.cli setup-local --non-interactive
cat "$smoke_home/decision-memory/.env"
```

Expected `.env` output contains:

```dotenv
OPENAI_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

- [ ] **Step 4: Confirm no old env names remain in runtime code or README**

Run:

```bash
grep -R "OPENAI_API_KEY\|DECISION_MEMORY_OPENAI_MODEL" -n src README.md tests | grep -v __pycache__ || true
```

Expected output: only tests that explicitly prove old names are ignored, such as `tests/test_config.py` or `tests/test_llm_extraction.py`. There should be no runtime code or README matches.

- [ ] **Step 5: Review git history and working tree**

Run:

```bash
git status --short --branch
git log --oneline origin/main..HEAD
```

Expected result: clean working tree and focused commits for config, CLI, extractor, and docs.

- [ ] **Step 6: Final handoff summary**

Prepare a summary that includes:

- changed files;
- behavior changes;
- breaking env-var migration note;
- verification commands and results;
- any remaining risks.

