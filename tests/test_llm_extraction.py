from __future__ import annotations

from decision_memory.extract.artifacts import is_operational_artifact


def test_artifact_prefilter_removes_tool_and_log_noise():
    noisy = [
        "<tool_use_error>summary is required when message is a string</tool_use_error>",
        '<subagent_notification> {"agent_path":"abc","status":{"completed":"DONE"}}',
        "Exit code 1\nFAILED tests/test_dialogue_manager.py::test_resume",
        "The file /home/frank/.claude/docs/plans/demo.md has been updated successfully.",
        "# AGENTS.md instructions for /home/frank/project\n<INSTRUCTIONS>follow this</INSTRUCTIONS>",
        "[Request interrupted by user for tool use]",
    ]

    assert all(is_operational_artifact(text) for text in noisy)


def test_artifact_prefilter_keeps_human_memory_intent():
    keep = [
        "I prefer you keep real sessions file in git ignored folder `.codex`.",
        "No, I do not need tool usage approvals in memory.",
        "Use OpenAI structured output with confidence instead.",
    ]

    assert not any(is_operational_artifact(text) for text in keep)


def test_artifact_prefilter_keeps_long_markdown_human_intent():
    text = "## Preference\n" + (
        "I prefer keeping long architecture notes available for memory extraction. " * 25
    )

    assert not is_operational_artifact(text)
