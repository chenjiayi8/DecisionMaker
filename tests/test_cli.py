from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from decision_memory import cli, config, db
from decision_memory.cli import main
from decision_memory.extract import llm
from decision_memory.extract.llm import ExtractedMemoryBatch
from decision_memory.models import (
    EvidenceSpan,
    ExtractedClaim,
    ExtractedClaimBundle,
    ProjectIdentity,
    SessionRecord,
)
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


def _copy_fixture_sessions(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = Path(__file__).parent / "fixtures"
    for source in fixtures_dir.glob("*.jsonl"):
        (target_dir / source.name).write_text(
            source.read_text(encoding="utf-8"),
            encoding="utf-8",
        )


def _session_record(source_type: str, session_id: str, project_name: str) -> SessionRecord:
    project_path = f"/tmp/projects/{project_name}"
    return SessionRecord(
        source_type=source_type,
        session_id=session_id,
        session_file="tests/fixtures/codex_session_min.jsonl",
        cwd=project_path,
        identity=ProjectIdentity(
            project_name=project_name,
            project_path=project_path,
            git_root=project_path,
            git_branch="main",
            git_remote=None,
            project_identity_method="test",
        ),
        started_at=None,
        ended_at=None,
    )


def _claim(claim_id: str, status: str = "active") -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_type="decision",
        subject="agent",
        predicate="decided",
        object="Use SQLite for local memory.",
        normalized_statement=f"use sqlite for local memory {claim_id}",
        rationale_summary="SQLite keeps the memory local.",
        status=status,
        confidence=0.9,
        created_at=None,
        last_supported_at=None,
        extractor_metadata_json='{"extractor":"test"}',
    )


def _bundle(claim: ExtractedClaim) -> ExtractedClaimBundle:
    span = EvidenceSpan(
        span_id=f"span-{claim.claim_id}",
        source_id="",
        speaker="assistant",
        message_index=0,
        text="Use SQLite for local memory.",
        timestamp=None,
    )
    return ExtractedClaimBundle(
        claims=[claim],
        spans=[span],
        claim_evidence={claim.claim_id: [span.span_id]},
    )


class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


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


def test_cli_discover_sessions_defaults_to_canonical_session_dirs(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert cli.main(["discover-sessions"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {
        "session_count": 2,
        "source_counts": {"claude": 1, "codex": 1},
        "source_dirs": {
            "claude": str(claude_projects),
            "codex": str(codex_sessions),
        },
    }


def test_cli_help_describes_commands_and_common_arguments(capsys):
    parser = cli._parser()

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])

    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "setup-local" in help_text
    assert "create local config" in help_text
    assert "status" in help_text
    assert "show database statistics" in help_text

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["search-claims", "--help"])

    assert excinfo.value.code == 0
    search_help = capsys.readouterr().out
    assert "--db DB" in search_help
    assert "SQLite database path" in search_help
    assert "--query QUERY" in search_help
    assert "Text to search" in search_help


def test_cli_status_reports_ingested_session_and_claim_statistics(
    db_path, capsys
):
    db.initialize_database(db_path)
    with db.connect(db_path) as conn:
        db.ingest_claim_bundle(
            conn,
            _session_record("claude", "claude-session", "DecisionMaker"),
            _bundle(_claim("claim-active")),
        )
        db.ingest_claim_bundle(
            conn,
            _session_record("codex", "codex-session", "OtherProject"),
            _bundle(_claim("claim-contradicted", status="contradicted")),
        )

    assert main(["status", "--db", str(db_path)]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {
        "db_path": str(db_path),
        "schema_version": db.SCHEMA_VERSION,
        "sessions": {
            "total": 2,
            "by_source_type": {"claude": 1, "codex": 1},
            "by_project": {"DecisionMaker": 1, "OtherProject": 1},
        },
        "claims": {
            "total": 2,
            "by_status": {"active": 1, "contradicted": 1},
            "by_type": {"decision": 2},
        },
        "evidence_spans": {"total": 2},
        "claim_evidence_links": {"total": 2},
        "extraction_phases": {"total": 0},
    }


def test_cli_discover_sessions_can_include_full_session_details(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert cli.main(["discover-sessions", "--include-sessions"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["session_count"] == 2
    assert payload["source_counts"] == {"claude": 1, "codex": 1}
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert codex_sessions / "codex_session_min.jsonl" in session_files
    assert claude_projects / "claude_session_min.jsonl" in session_files


def test_cli_discover_sessions_explicit_dirs_override_defaults(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    default_codex_sessions = home / ".codex" / "sessions"
    default_claude_projects = home / ".claude" / "projects"
    explicit_codex_sessions = tmp_path / "explicit-codex"
    explicit_claude_projects = tmp_path / "explicit-claude"
    _copy_fixture_sessions(default_codex_sessions)
    _copy_fixture_sessions(default_claude_projects)
    _copy_fixture_sessions(explicit_codex_sessions)
    _copy_fixture_sessions(explicit_claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert (
        cli.main(
            [
                "discover-sessions",
                "--include-sessions",
                "--codex-dir",
                str(explicit_codex_sessions),
                "--claude-dir",
                str(explicit_claude_projects),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert explicit_codex_sessions / "codex_session_min.jsonl" in session_files
    assert explicit_claude_projects / "claude_session_min.jsonl" in session_files
    assert default_codex_sessions / "codex_session_min.jsonl" not in session_files
    assert default_claude_projects / "claude_session_min.jsonl" not in session_files


def test_cli_discover_sessions_explicit_empty_dirs_do_not_use_defaults(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    default_codex_sessions = home / ".codex" / "sessions"
    default_claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(default_codex_sessions)
    _copy_fixture_sessions(default_claude_projects)
    monkeypatch.setenv("HOME", str(home))

    assert (
        cli.main(["discover-sessions", "--codex-dir", "", "--claude-dir", ""]) == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {
        "session_count": 0,
        "source_counts": {"claude": 0, "codex": 0},
        "source_dirs": {"claude": "", "codex": ""},
    }


def test_cli_discover_sessions_partial_override_defaults_only_omitted_source(
    monkeypatch, tmp_path, capsys
):
    home = tmp_path / "home"
    default_codex_sessions = home / ".codex" / "sessions"
    default_claude_projects = home / ".claude" / "projects"
    explicit_codex_sessions = tmp_path / "explicit-codex"
    _copy_fixture_sessions(default_codex_sessions)
    _copy_fixture_sessions(default_claude_projects)
    _copy_fixture_sessions(explicit_codex_sessions)
    monkeypatch.setenv("HOME", str(home))

    assert (
        cli.main(
            [
                "discover-sessions",
                "--include-sessions",
                "--codex-dir",
                str(explicit_codex_sessions),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    session_files = {Path(session["session_file"]) for session in payload["sessions"]}
    assert explicit_codex_sessions / "codex_session_min.jsonl" in session_files
    assert default_claude_projects / "claude_session_min.jsonl" in session_files
    assert default_codex_sessions / "codex_session_min.jsonl" not in session_files


def test_cli_ingest_defaults_to_canonical_dirs_without_progress_when_not_tty(
    monkeypatch, tmp_path, capsys
):
    assert main(["setup-local", "--non-interactive"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))
    created_clients = []
    seen_models = []

    def _fake_openai(**kwargs):
        created_clients.append(kwargs)
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert captured.err == ""
    assert payload["sources"] == 2
    assert created_clients == [
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
    ]


def test_cli_ingest_renders_tty_progress_to_stderr(monkeypatch, tmp_path, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"
    codex_sessions = home / ".codex" / "sessions"
    claude_projects = home / ".claude" / "projects"
    _copy_fixture_sessions(codex_sessions)
    _copy_fixture_sessions(claude_projects)
    monkeypatch.setenv("HOME", str(home))
    progress_stream = _TTYBuffer()
    monkeypatch.setattr(cli.sys, "stderr", progress_stream)
    seen_models = []

    def _fake_openai(**kwargs):
        return _FakeClient(seen_models)

    monkeypatch.setattr(llm, "OpenAI", _fake_openai)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    progress = progress_stream.getvalue()
    assert payload["sources"] == 2
    assert "\rIngesting sessions" in progress
    assert "1/2" in progress
    assert "2/2" in progress
    assert "100.0%" in progress
    assert progress.endswith("\n")
    assert captured.err == ""


def test_cli_ingest_closes_partial_tty_progress_line_before_error_json(
    monkeypatch, capsys
):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()
    progress_stream = _TTYBuffer()
    monkeypatch.setattr(cli.sys, "stderr", progress_stream)

    def _fail_after_progress(*args, progress_callback=None, **kwargs):
        assert progress_callback is not None
        progress_callback(1, 2)
        raise db.ValidationError("ingest failed")

    monkeypatch.setattr(cli, "ingest_sessions", _fail_after_progress)

    assert main(["ingest"]) == 2

    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload == {"error_code": "invalid_input", "message": "ingest failed"}
    assert progress_stream.getvalue().endswith("\n")
    assert captured.err == ""


def test_cli_ingest_prints_warnings_to_stderr_without_success_spam(monkeypatch, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    def _fake_ingest(*args, warning_callback=None, progress_callback=None, **kwargs):
        assert warning_callback is not None
        warning_callback("ingest failed for /tmp/session.jsonl: provider timeout")
        if progress_callback is not None:
            progress_callback(1, 1)
        return {"sources": 0, "claims": 0, "spans": 0, "issues": ["ingest failed"]}

    monkeypatch.setattr(cli, "ingest_sessions", _fake_ingest)

    assert main(["ingest"]) == 0

    captured = capsys.readouterr()
    assert "warning: ingest failed for /tmp/session.jsonl: provider timeout" in captured.err
    assert "sources" in captured.out


def test_cli_ingest_compacts_issues_by_default(monkeypatch, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    def _fake_ingest(*args, warning_callback=None, progress_callback=None, **kwargs):
        return {
            "sources": 0,
            "claims": 0,
            "spans": 0,
            "issues": ["first noisy parse issue", "second noisy parse issue"],
        }

    monkeypatch.setattr(cli, "ingest_sessions", _fake_ingest)

    assert main(["ingest"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {
        "claims": 0,
        "issue_count": 2,
        "issues_omitted": 2,
        "log_path": str(config.app_dir() / "logs" / "ingest.jsonl"),
        "sources": 0,
        "spans": 0,
    }


def test_cli_ingest_can_include_full_issues(monkeypatch, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    def _fake_ingest(*args, warning_callback=None, progress_callback=None, **kwargs):
        return {
            "sources": 0,
            "claims": 0,
            "spans": 0,
            "issues": ["first noisy parse issue", "second noisy parse issue"],
        }

    monkeypatch.setattr(cli, "ingest_sessions", _fake_ingest)

    assert main(["ingest", "--include-issues"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload == {
        "claims": 0,
        "issue_count": 2,
        "issues": ["first noisy parse issue", "second noisy parse issue"],
        "log_path": str(config.app_dir() / "logs" / "ingest.jsonl"),
        "sources": 0,
        "spans": 0,
    }


def test_cli_progress_callback_swallow_stream_rendering_failures():
    class _WriteFailingTTY:
        def isatty(self) -> bool:
            return True

        def write(self, text: str) -> int:
            raise OSError("stream closed")

        def flush(self) -> None:
            raise AssertionError("flush should not run after write fails")

    class _FlushFailingTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

        def flush(self) -> None:
            raise ValueError("stream closed")

    write_callback = cli._progress_callback_for_stream(_WriteFailingTTY())
    flush_callback = cli._progress_callback_for_stream(_FlushFailingTTY())

    assert write_callback is not None
    assert flush_callback is not None
    write_callback(1, 2)
    flush_callback(2, 2)


def test_cli_setup_local_creates_configured_database(capsys):
    assert main(["setup-local", "--non-interactive"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert Path(payload["app_dir"]) == config.app_dir()
    assert Path(payload["env_path"]) == config.app_env_path()
    assert Path(payload["db_path"]) == config.default_db_path()
    assert payload["schema_version"] == db.SCHEMA_VERSION
    assert config.app_env_path().exists()
    assert config.default_db_path().exists()
    assert config.app_env_path().read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={config.default_db_path()}\n"
        "OPENAI_KEY=\n"
        "OPENAI_BASE_URL=https://api.openai.com/v1\n"
        "OPENAI_MODEL=gpt-5.4-mini\n"
    )


def test_cli_setup_local_defaults_to_interactive(monkeypatch, capsys):
    prompts = []
    values = iter(["", "https://custom.example/v1", "custom-model"])
    original_setup_local = config.setup_local
    received_interactive = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(values)

    def fake_secret(prompt: str) -> str:
        prompts.append(prompt)
        return "interactive-key"

    def setup_local_with_prompt_spies(interactive: bool = True):
        received_interactive.append(interactive)
        return original_setup_local(
            interactive=interactive,
            input_func=fake_input,
            secret_input_func=fake_secret,
        )

    monkeypatch.setattr(config, "setup_local", setup_local_with_prompt_spies)

    assert main(["setup-local"]) == 0

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert received_interactive == [True]
    assert Path(payload["db_path"]) == config.default_db_path()
    assert config.app_env_path().read_text(encoding="utf-8") == (
        f"DECISION_MEMORY_DB={config.default_db_path()}\n"
        "OPENAI_KEY=interactive-key\n"
        "OPENAI_BASE_URL=https://custom.example/v1\n"
        "OPENAI_MODEL=custom-model\n"
    )
    assert any("DECISION_MEMORY_DB" in prompt for prompt in prompts)
    assert any("OPENAI_KEY" in prompt for prompt in prompts)


def test_cli_search_uses_configured_database_when_db_omitted(
    memory_extractor, capsys
):
    assert main(["setup-local", "--non-interactive"]) == 0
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

    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    assert main(["search-claims", "--db", str(populated_db), "--query", "sqlite"]) == 0

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]


def test_cli_explicit_db_overrides_configured_database(populated_db, capsys):
    assert main(["setup-local", "--non-interactive"]) == 0
    capsys.readouterr()

    assert main(["search-claims", "--db", str(populated_db), "--query", "sqlite"]) == 0

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output["claims"]


def test_cli_search_claims_passes_logical_project(monkeypatch, tmp_path, capsys):
    db_path = tmp_path / "decision-memory.db"
    db_path.touch()
    calls = []

    def _fake_search_claims(path, query, limit, project=None):
        calls.append((path, query, limit, project))
        return {"claims": []}

    monkeypatch.setattr(cli, "search_claims", _fake_search_claims)

    assert (
        main(
            [
                "search-claims",
                "--db",
                str(db_path),
                "--query",
                "sqlite",
                "--limit",
                "7",
                "--project",
                "DecisionMaker",
            ]
        )
        == 0
    )

    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output == {"claims": []}
    assert calls == [(db_path, "sqlite", 7, "DecisionMaker")]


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
    assert main(["setup-local", "--non-interactive"]) == 0
    setup_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    config.app_env_path().write_text(
        f"DECISION_MEMORY_DB={setup_payload['db_path']}\n"
        "OPENAI_KEY=app-env-key\n"
        "OPENAI_BASE_URL=https://app.example/v1\n"
        "OPENAI_MODEL=app-env-model\n",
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
    assert created_clients == [
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
        {"api_key": "app-env-key", "base_url": "https://app.example/v1"},
    ]
    assert seen_models
    assert set(seen_models) == {"app-env-model"}


def test_cli_ingest_uses_project_openai_env_with_app_configured_db(
    tmp_path, monkeypatch, capsys
):
    assert main(["setup-local", "--non-interactive"]) == 0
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
        "OPENAI_KEY=project-env-key\n"
        "OPENAI_BASE_URL=https://project.example/v1\n"
        "OPENAI_MODEL=project-env-model\n",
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
        {"api_key": "project-env-key", "base_url": "https://project.example/v1"},
        {"api_key": "project-env-key", "base_url": "https://project.example/v1"},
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
