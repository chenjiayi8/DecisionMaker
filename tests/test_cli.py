from __future__ import annotations

import json

from decision_memory.cli import main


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


def test_cli_ingest_requires_openai_configuration(db_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert (
        main(
            [
                "ingest",
                "--db",
                str(db_path),
                "--claude-dir",
                "tests/fixtures",
                "--codex-dir",
                "tests/fixtures",
            ]
        )
        == 2
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["error_code"] == "invalid_input"
    assert "OPENAI_API_KEY" in payload["message"]
