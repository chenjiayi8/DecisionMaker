from __future__ import annotations

import json
from pathlib import Path

from decision_memory.cli import main
from decision_memory.extract import llm
from decision_memory.extract.llm import ExtractedMemoryBatch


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
