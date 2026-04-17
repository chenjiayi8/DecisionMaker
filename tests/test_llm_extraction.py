from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from decision_memory.db import ValidationError
from decision_memory.extract import llm
from decision_memory.extract.artifacts import is_operational_artifact
from decision_memory.extract.llm import ExtractedMemory, ExtractedMemoryBatch, OpenAIExtractor
from decision_memory.extract.phases import detect_design_phase, slice_transcript_to_phase
from decision_memory.extract.windows import DialogueWindow, build_dialogue_windows
from decision_memory.models import (
    ProjectIdentity,
    SessionRecord,
    Transcript,
    TranscriptMessage,
    stable_id,
)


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
    transcript = _transcript(
        [
            ("user", "How should we reduce noise?"),
            ("assistant", "We can store tool usage approvals as process memories."),
            (
                "user",
                "No, I do not need tool usage approvals in memory. Use OpenAI structured output.",
            ),
        ]
    )

    windows = build_dialogue_windows(transcript)

    assert len(windows) == 1
    assert [message.message_index for message in windows[0].messages] == [0, 1, 2]


def test_dialogue_windows_skip_operational_artifacts():
    transcript = _transcript(
        [
            ("user", "<subagent_notification> noisy payload"),
            ("assistant", "We should use raw_sql for exploratory AI queries."),
            ("user", "yes"),
        ]
    )

    windows = build_dialogue_windows(transcript)

    assert len(windows) == 1
    assert [message.message_index for message in windows[0].messages] == [1, 2]


def test_artifact_prefilter_removes_skill_status_and_long_numbered_docs():
    long_numbered_doc = "1 # Decision Knowledge Base\n" + ("2 content\n" * 900)

    assert is_operational_artifact("<skill>\n<name>brainstorming</name>\n</skill>")
    assert is_operational_artifact("Launching skill: superpowers:brainstorming")
    assert is_operational_artifact("Task #1 created successfully: Review design spec coverage")
    assert is_operational_artifact("Updated task #3 status")
    assert is_operational_artifact(long_numbered_doc)


def test_dialogue_windows_skip_oversized_context_windows():
    transcript = _transcript(
        [
            ("user", "How should we reduce noise?"),
            ("assistant", "We should use raw_sql."),
            ("user", "Yes. " * 2000),
        ]
    )

    assert build_dialogue_windows(transcript) == []


def test_extracted_memory_schema_has_no_should_store_field():
    memory = ExtractedMemory(
        memory_type="refusal",
        statement="Do not store tool usage approvals in memory.",
        proposal_summary="Store tool usage approvals as process memories.",
        user_stance="refused",
        refusal_reason="Tool usage approvals are not useful durable memory.",
        user_suggested_alternative="Use OpenAI structured output with confidence.",
        evidence_message_indices=[1, 2],
        confidence=0.91,
        noise_reason=None,
    )

    payload = memory.model_dump()
    assert "should_store" not in payload
    assert payload["confidence"] == 0.91


def test_extracted_memory_rejects_blank_statement():
    with pytest.raises(PydanticValidationError):
        ExtractedMemory(
            memory_type="decision",
            statement="   ",
            user_stance="accepted",
            evidence_message_indices=[0],
            confidence=0.8,
        )


def test_extracted_memory_rejects_empty_evidence_list():
    with pytest.raises(PydanticValidationError):
        ExtractedMemory(
            memory_type="decision",
            statement="Use raw_sql for exploratory AI queries.",
            user_stance="accepted",
            evidence_message_indices=[],
            confidence=0.8,
        )


def test_extracted_memory_rejects_negative_evidence_index():
    with pytest.raises(PydanticValidationError):
        ExtractedMemory(
            memory_type="decision",
            statement="Use raw_sql for exploratory AI queries.",
            user_stance="accepted",
            evidence_message_indices=[-1],
            confidence=0.8,
        )


def test_openai_extractor_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="OPENAI_KEY"):
        OpenAIExtractor.from_env()


def test_openai_extractor_requires_non_blank_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_KEY", "   ")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="OPENAI_KEY"):
        OpenAIExtractor.from_env()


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


class _FakeResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement="Use raw_sql for exploratory AI queries.",
                        proposal_summary="Use raw_sql for exploratory AI queries.",
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[0, 1],
                        confidence=0.88,
                        noise_reason=None,
                    )
                ]
            )

        assert kwargs["text_format"] is ExtractedMemoryBatch
        assert kwargs["store"] is False
        assert "raw_sql" in kwargs["input"]
        return _Response()


class _FakeClient:
    responses = _FakeResponses()


class _FakeOutOfWindowResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement="Use raw_sql for exploratory AI queries.",
                        proposal_summary="Use raw_sql for exploratory AI queries.",
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[99],
                        confidence=0.88,
                        noise_reason=None,
                    )
                ]
            )

        return _Response()


class _FakeOutOfWindowClient:
    responses = _FakeOutOfWindowResponses()


class _FakeLocalOrdinalResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement="Use raw_sql for exploratory AI queries.",
                        proposal_summary="Use raw_sql for exploratory AI queries.",
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[1, 2],
                        confidence=0.88,
                        noise_reason=None,
                    )
                ]
            )

        return _Response()


class _FakeLocalOrdinalClient:
    responses = _FakeLocalOrdinalResponses()


class _FakeLocalZeroBasedResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement="Use raw_sql for exploratory AI queries.",
                        proposal_summary="Use raw_sql for exploratory AI queries.",
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[0, 2],
                        confidence=0.88,
                        noise_reason=None,
                    )
                ]
            )

        return _Response()


class _FakeLocalZeroBasedClient:
    responses = _FakeLocalZeroBasedResponses()


class _FakeMixedInvalidResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = ExtractedMemoryBatch(
                memories=[
                    ExtractedMemory(
                        memory_type="decision",
                        statement="Use raw_sql for exploratory AI queries.",
                        proposal_summary="Use raw_sql for exploratory AI queries.",
                        user_stance="accepted",
                        refusal_reason=None,
                        user_suggested_alternative=None,
                        evidence_message_indices=[3, 4],
                        confidence=0.88,
                        noise_reason=None,
                    )
                ]
            )

        return _Response()


class _FakeMixedInvalidClient:
    responses = _FakeMixedInvalidResponses()


class _FakeFailingResponses:
    def parse(self, **kwargs):
        raise RuntimeError("network unavailable")


class _FakeFailingClient:
    responses = _FakeFailingResponses()


class _FakeNoParsedResponses:
    def parse(self, **kwargs):
        class _Response:
            output_parsed = None

        return _Response()


class _FakeNoParsedClient:
    responses = _FakeNoParsedResponses()


def test_openai_extractor_uses_pydantic_parse_boundary():
    extractor = OpenAIExtractor(client=_FakeClient(), model="gpt-5.4-mini")
    window = DialogueWindow(
        window_id="0-1",
        messages=_transcript(
            [
                ("assistant", "Use raw_sql for exploratory AI queries."),
                ("user", "yes"),
            ]
        ).messages,
    )

    result = extractor.extract_window(window)

    assert result.memories[0].statement == "Use raw_sql for exploratory AI queries."


def test_openai_extractor_discards_unmappable_out_of_window_evidence_index():
    extractor = OpenAIExtractor(client=_FakeOutOfWindowClient(), model="gpt-5.4-mini")
    window = DialogueWindow(
        window_id="0-1",
        messages=_transcript(
            [
                ("assistant", "Use raw_sql for exploratory AI queries."),
                ("user", "yes"),
            ]
        ).messages,
    )

    result = extractor.extract_window(window)

    assert result.memories == []


def test_openai_extractor_maps_one_based_local_evidence_indices():
    extractor = OpenAIExtractor(client=_FakeLocalOrdinalClient(), model="gpt-5.4-mini")
    messages = _transcript(
        [
            ("user", "How should we query ad hoc data?"),
            ("assistant", "Use raw_sql for exploratory AI queries."),
            ("user", "yes"),
        ]
    ).messages
    for offset, message in enumerate(messages, start=318):
        message.message_index = offset
    window = DialogueWindow(window_id="318-319-320", messages=messages)

    result = extractor.extract_window(window)

    assert result.memories[0].evidence_message_indices == [318, 319]


def test_openai_extractor_maps_zero_based_local_evidence_indices():
    extractor = OpenAIExtractor(client=_FakeLocalZeroBasedClient(), model="gpt-5.4-mini")
    messages = _transcript(
        [
            ("user", "How should we query ad hoc data?"),
            ("assistant", "Use raw_sql for exploratory AI queries."),
            ("user", "yes"),
        ]
    ).messages
    for offset, message in enumerate(messages, start=318):
        message.message_index = offset
    window = DialogueWindow(window_id="318-319-320", messages=messages)

    result = extractor.extract_window(window)

    assert result.memories[0].evidence_message_indices == [318, 320]


def test_openai_extractor_discards_partly_unmappable_local_evidence_indices():
    extractor = OpenAIExtractor(client=_FakeMixedInvalidClient(), model="gpt-5.4-mini")
    messages = _transcript(
        [
            ("user", "How should we query ad hoc data?"),
            ("assistant", "Use raw_sql for exploratory AI queries."),
            ("user", "yes"),
        ]
    ).messages
    for offset, message in enumerate(messages, start=318):
        message.message_index = offset
    window = DialogueWindow(window_id="318-319-320", messages=messages)

    result = extractor.extract_window(window)

    assert result.memories == []


def test_openai_extractor_wraps_parse_exception():
    extractor = OpenAIExtractor(client=_FakeFailingClient(), model="gpt-5.4-mini")
    window = DialogueWindow(
        window_id="0-1",
        messages=_transcript(
            [
                ("assistant", "Use raw_sql for exploratory AI queries."),
                ("user", "yes"),
            ]
        ).messages,
    )

    with pytest.raises(ValidationError, match="OpenAI memory extraction failed"):
        extractor.extract_window(window)


def test_openai_extractor_rejects_missing_structured_output():
    extractor = OpenAIExtractor(client=_FakeNoParsedClient(), model="gpt-5.4-mini")
    window = DialogueWindow(
        window_id="0-1",
        messages=_transcript(
            [
                ("assistant", "Use raw_sql for exploratory AI queries."),
                ("user", "yes"),
            ]
        ).messages,
    )

    with pytest.raises(ValidationError, match="no structured output"):
        extractor.extract_window(window)


class _FakeCapturingResponses:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def parse(self, **kwargs):
        self.inputs.append(kwargs["input"])

        class _Response:
            output_parsed = ExtractedMemoryBatch(memories=[])

        return _Response()


class _FakeCapturingClient:
    def __init__(self) -> None:
        self.responses = _FakeCapturingResponses()


def test_openai_extractor_redacts_sensitive_prompt_input():
    client = _FakeCapturingClient()
    extractor = OpenAIExtractor(client=client, model="gpt-5.4-mini")
    window = DialogueWindow(
        window_id="0-1",
        messages=_transcript(
            [
                ("assistant", "Use api_key=raw-secret-value for frank@example.com."),
                ("user", "Yes, send it to frank@example.com."),
            ]
        ).messages,
    )

    extractor.extract_window(window)

    [prompt] = client.responses.inputs
    assert "[0] assistant:" in prompt
    assert "[1] user:" in prompt
    assert "api_key=raw-secret-value" not in prompt
    assert "raw-secret-value" not in prompt
    assert "frank@example.com" not in prompt
    assert "api_key=[REDACTED]" in prompt
    assert "[REDACTED_EMAIL]" in prompt


def test_detect_design_phase_from_brainstorming_to_writing_plans():
    transcript = _transcript(
        [
            ("user", "$brainstorming design a decision memory system"),
            ("assistant", "Use SQLite as the system of record."),
            ("user", "yes, SQLite sounds right."),
            ("assistant", "Using `writing-plans` next to create the implementation plan."),
            ("assistant", "I ran tests and the working tree is clean."),
        ]
    )

    phase = detect_design_phase(transcript)

    assert phase is not None
    assert phase.phase == "design"
    assert phase.phase_start_index == 0
    assert phase.phase_end_index == 3
    assert phase.message_indices == [0, 1, 2, 3]
    assert phase.phase_window_id("source") == stable_id("source", "design", 0, 3)


def test_detect_design_phase_ignores_later_implementation_plan_status():
    transcript = _transcript(
        [
            ("user", "$brainstorming design a decision memory system"),
            ("assistant", "Use SQLite as the system of record."),
            ("assistant", "Spec written and ready for review."),
            ("assistant", "I followed the implementation plan and tests passed."),
            ("assistant", "The working tree is clean."),
        ]
    )

    phase = detect_design_phase(transcript)

    assert phase is not None
    assert phase.phase_end_index == 2
    assert phase.message_indices == [0, 1, 2]


def test_detect_design_phase_ignores_negated_spec_written_marker():
    transcript = _transcript(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "No spec written yet; still comparing options."),
        ]
    )

    assert detect_design_phase(transcript) is None


def test_detect_design_phase_requires_explicit_writing_plans_transition():
    generic = _transcript(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "The writing-plans skill is available for later."),
        ]
    )
    transition = _transcript(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
            ("assistant", "Using `writing-plans` next to create the implementation plan."),
        ]
    )

    assert detect_design_phase(generic) is None
    phase = detect_design_phase(transition)
    assert phase is not None
    assert phase.phase_end_index == 2


def test_detect_design_phase_reads_markers_inside_skill_metadata_before_artifact_filtering():
    transcript = _transcript(
        [
            ("user", "<skill>\n<name>brainstorming</name>\n</skill>"),
            ("assistant", "We should prefer precision over recall."),
            ("user", "Spec written and ready for review."),
            ("assistant", "Implementation status: tests passed."),
        ]
    )

    phase = detect_design_phase(transcript)

    assert phase is not None
    assert phase.phase_start_index == 0
    assert phase.phase_end_index == 2


def test_detect_design_phase_requires_start_and_end_markers():
    no_start = _transcript(
        [
            ("assistant", "Use SQLite as the system of record."),
            ("user", "Spec written."),
        ]
    )
    no_end = _transcript(
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
        ]
    )

    assert detect_design_phase(no_start) is None
    assert detect_design_phase(no_end) is None


def test_slice_transcript_to_design_phase_preserves_original_message_indices():
    transcript = _transcript(
        [
            ("user", "before"),
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "Use SQLite as the system of record."),
            ("assistant", "Spec written."),
            ("assistant", "after"),
        ]
    )
    transcript.issues.append("incomplete timestamp")
    phase = detect_design_phase(transcript)

    assert phase is not None
    sliced = slice_transcript_to_phase(transcript, phase)

    assert [message.message_index for message in sliced.messages] == [1, 2, 3]
    assert sliced.session is transcript.session
    assert sliced.issues == transcript.issues
