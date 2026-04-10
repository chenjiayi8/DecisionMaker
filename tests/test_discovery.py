from pathlib import Path

from decision_memory.discovery import (
    derive_project_identity,
    discover_session_files,
    read_session_metadata,
)


def test_discovery_derives_project_name_from_git_root_or_cwd():
    claude = read_session_metadata(Path("tests/fixtures/claude_session_min.jsonl"), "claude")
    codex = read_session_metadata(Path("tests/fixtures/codex_session_min.jsonl"), "codex")
    assert claude["cwd"].endswith("GrowattNLSupportAssistAI")
    assert codex["cwd"] == "/home/frank"
    git_identity = derive_project_identity("/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI", "/home/frank/Growatt/Workspaces/GrowattNLSupportAssistAI", "main", None)
    folder_identity = derive_project_identity("/home/frank", None, None, None)
    assert git_identity.project_name == "GrowattNLSupportAssistAI"
    assert git_identity.project_identity_method == "git_repo_name"
    assert folder_identity.project_name == "frank"
    assert folder_identity.project_identity_method == "cwd_basename"


def test_discover_session_files_filters_by_parser_contract():
    discovered = discover_session_files(claude_dir="tests/fixtures", codex_dir="tests/fixtures")
    assert ("claude", Path("tests/fixtures/claude_session_min.jsonl")) in discovered
    assert ("codex", Path("tests/fixtures/codex_session_min.jsonl")) in discovered
