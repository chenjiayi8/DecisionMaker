from __future__ import annotations

import json
from pathlib import Path

import pytest

from decision_memory import config, db
from decision_memory.cli import main
from decision_memory.extract import llm
from decision_memory.extract.llm import ExtractedMemoryBatch
from decision_memory.service import ingest_sessions


class _FakeResponses:
    def __init__(self, seen_model):
        self.seen_model = seen_model

    def parse(self, **kwargs):
        self.seen_model.append(kwargs["model"])

        class _Response:
            output_parsed = ExtractedMemoryBatch(memories=[])

        return _Response()


class _FakeClient:
    def __init__(self, seen_model):
        self.responses = _FakeResponses(seen_model)


@pytest.fixture(autouse=True)
def _isolated_cli_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    for key in (
        "DECISION_MEMORY_DB",
        "DECISION_MEMORY_OPENAI_MODEL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_cli_setup_local_creates_configured_database(capsys):
    assert main(["setup-local"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert Path(payload["app_dir"]) == config.app_dir()
    assert Path(payload["env_path"]) == config.app_env_path()
    assert Path(payload["db_path"]) == config.default_db_path()
    assert payload["schema_version"] == db.SCHEMA_VERSION
    assert config.app_env_path().exists()
    assert config.default_db_path().exists()


def test_cli_search_uses_configured_database_when_db_omitted(
    memory_extractor, capsys
):
    assert main(["setup-local"]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    fixtures_dir = Path(__file__).parent / "fixtures"
    ingest_sessions(
        payload["db_path"],
        claude_dir=str(fixtures_dir),
        codex_dir=str(fixtures_dir),
        extractor=memory_extractor,
    )

    assert main(["search-claims", "--query", "sqlite"]) == 0

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]


def test_cli_ignores_non_file_project_env_for_setup_and_explicit_db(
    populated_db, tmp_path, monkeypatch, capsys
):
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".env").mkdir()
    monkeypatch.chdir(project_dir)

    assert main(["setup-local"]) == 0
    capsys.readouterr()

    assert main(["search-claims", "--db", str(populated_db), "--query", "sqlite"]) == 0

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]


def test_cli_explicit_db_overrides_configured_database(populated_db, capsys):
    assert main(["setup-local"]) == 0
    capsys.readouterr()

    assert main(["search-claims", "--db", str(populated_db), "--query", "sqlite"]) == 0

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]


def test_cli_missing_config_for_omitted_db_is_actionable(capsys):
    assert main(["search-claims", "--query", "sqlite"]) == 2

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["error_code"] == "invalid_input"
    assert "setup-local" in payload["message"]


def test_cli_project_env_db_does_not_configure_omitted_init_db(
    tmp_path, monkeypatch, capsys
):
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    project_db = project_dir / "project-selected.db"
    (project_dir / ".env").write_text(
        f"DECISION_MEMORY_DB={project_db}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project_dir)

    assert main(["init-db"]) == 2

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["error_code"] == "invalid_input"
    assert "setup-local" in payload["message"]
    assert not project_db.exists()


def test_cli_ingest_uses_app_env_openai_key_and_db(monkeypatch, capsys):
    assert main(["setup-local"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_API_KEY=app-env-key\n"
        "DECISION_MEMORY_OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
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
    assert config.default_db_path().exists()
    assert created_clients == [{"api_key": "app-env-key"}, {"api_key": "app-env-key"}]
    assert seen_models
    assert set(seen_models) == {"app-env-model"}


def test_cli_ingest_uses_project_openai_env_with_app_configured_db(
    tmp_path, monkeypatch, capsys
):
    assert main(["setup-local"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n",
        encoding="utf-8",
    )
    project_dir = tmp_path / "project"
    nested_dir = project_dir / "nested"
    nested_dir.mkdir(parents=True)
    project_db = project_dir / "project-selected.db"
    (project_dir / ".env").write_text(
        f"DECISION_MEMORY_DB={project_db}\n"
        "OPENAI_API_KEY=project-env-key\n"
        "DECISION_MEMORY_OPENAI_MODEL=project-env-model\n",
        encoding="utf-8",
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
    assert config.default_db_path().exists()
    assert not project_db.exists()
    assert created_clients == [
        {"api_key": "project-env-key"},
        {"api_key": "project-env-key"},
    ]
    assert seen_models
    assert set(seen_models) == {"project-env-model"}


def test_cli_success_and_exit_codes(populated_db, options_json, capsys):
    assert main(["search-claims", "--db", str(populated_db), "--query", "sqlite"]) == 0
    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]
    assert (
        main(
            [
                "delegate-query",
                "--db",
                str(populated_db),
                "--question",
                "Which storage should we use?",
                "--options-json",
                options_json,
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["recommendation"]["choice"] == "sqlite"


def test_cli_invalid_input_and_missing_evidence_exit_codes(db_path, capsys):
    assert main(["init-db", "--db", str(db_path)]) == 0
    capsys.readouterr()
    assert main(["search-claims", "--db", str(db_path), "--query", ""]) == 2
    error_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert error_payload["error_code"] == "invalid_input"
    assert main(["inspect-claim", "--db", str(db_path), "--claim-id", "missing"]) == 3
    error_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert error_payload["error_code"] == "missing_evidence"


def test_cli_ingest_requires_openai_configuration(db_path, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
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
    assert "OPENAI_API_KEY" in payload["message"]


def test_cli_ingest_loads_project_dotenv(db_path, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DECISION_MEMORY_OPENAI_MODEL", raising=False)
    project_dir = tmp_path / "project"
    nested_dir = project_dir / "nested" / "work"
    nested_dir.mkdir(parents=True)
    (project_dir / ".env").write_text(
        'OPENAI_API_KEY="dotenv-key" # local dev key\n'
        "DECISION_MEMORY_OPENAI_MODEL='dotenv-model' # local model\n"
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
    assert created_clients == [{"api_key": "dotenv-key"}, {"api_key": "dotenv-key"}]
    assert seen_models
    assert set(seen_models) == {"dotenv-model"}


def test_cli_ingest_preserves_exported_environment_over_dotenv(
    db_path, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENAI_API_KEY", "exported-key")
    monkeypatch.delenv("DECISION_MEMORY_OPENAI_MODEL", raising=False)
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".env").write_text(
        "OPENAI_API_KEY=dotenv-key\nDECISION_MEMORY_OPENAI_MODEL=dotenv-model\n"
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
    assert created_clients == [{"api_key": "exported-key"}, {"api_key": "exported-key"}]
    assert seen_models
    assert set(seen_models) == {"dotenv-model"}
