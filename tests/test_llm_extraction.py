from __future__ import annotations

from decision_memory.extract.artifacts import is_operational_artifact
from decision_memory.extract.windows import build_dialogue_windows
from decision_memory.models import ProjectIdentity, SessionRecord, Transcript, TranscriptMessage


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


def _transcript(messages: list[tuple[str, str]]) -> Transcript:
    session = SessionRecord(
        source_type="codex",
        session_id="s1",
        session_file="/tmp/session.jsonl",
        cwd="/tmp/project",
        identity=ProjectIdentity(
            project_name="project",
            project_path="/tmp/project",
            git_root=None,
            git_branch=None,
            git_remote=None,
            project_identity_method="test",
        ),
        started_at=None,
        ended_at=None,
    )
    return Transcript(
        session=session,
        messages=[
            TranscriptMessage(speaker=speaker, text=text, message_index=index)
            for index, (speaker, text) in enumerate(messages)
        ],
    )


def test_dialogue_windows_include_proposal_and_user_response():
    transcript = _transcript([
        ("user", "How should we reduce noise?"),
        ("assistant", "We can store tool usage approvals as process memories."),
        ("user", "No, I do not need tool usage approvals in memory. Use OpenAI structured output."),
    ])

    windows = build_dialogue_windows(transcript)

    assert len(windows) == 1
    assert [message.message_index for message in windows[0].messages] == [0, 1, 2]


def test_dialogue_windows_skip_operational_artifacts():
    transcript = _transcript([
        ("user", "<subagent_notification> noisy payload"),
        ("assistant", "We should use raw_sql for exploratory AI queries."),
        ("user", "yes"),
    ])

    windows = build_dialogue_windows(transcript)

    assert len(windows) == 1
    assert [message.message_index for message in windows[0].messages] == [1, 2]
