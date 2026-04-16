from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from decision_memory.service import parse_options_json

WORKFLOW = Path(".github/workflows/ci.yml")
README = Path("README.md")


def _extract_branch_guard_script() -> str:
    lines = WORKFLOW.read_text().splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "- name: Fail if implementation runs on main":
            for run_index in range(index + 1, len(lines)):
                if lines[run_index].strip() == "run: |":
                    block_indent = len(lines[run_index]) - len(lines[run_index].lstrip()) + 2
                    script_lines: list[str] = []
                    for block_line in lines[run_index + 1 :]:
                        if block_line.strip() and len(block_line) - len(block_line.lstrip()) < block_indent:
                            break
                        script_lines.append(block_line[block_indent:])
                    return "\n".join(script_lines)
    raise AssertionError("branch guard script not found")


def _run_branch_guard(*, event_name: str, ref_name: str, head_ref: str = "") -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_REF_NAME": ref_name,
        "GITHUB_HEAD_REF": head_ref,
    }
    return subprocess.run(
        ["bash", "-eu", "-o", "pipefail", "-c", _extract_branch_guard_script()],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def _options_json_examples(readme: str) -> list[str]:
    examples: list[str] = []
    for line in readme.splitlines():
        if "--options-json" not in line:
            continue
        tokens = shlex.split(line)
        if "--options-json" not in tokens:
            continue
        option_index = tokens.index("--options-json")
        examples.append(tokens[option_index + 1])
    return examples


def test_branch_guard_allows_main_push_ci_after_merge():
    result = _run_branch_guard(event_name="push", ref_name="main")

    assert result.returncode == 0, result.stderr


def test_branch_guard_rejects_pull_request_from_main():
    result = _run_branch_guard(event_name="pull_request", ref_name="3/merge", head_ref="main")

    assert result.returncode != 0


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
