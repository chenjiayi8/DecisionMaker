from pathlib import Path

import pytest

from decision_memory.ingest import parse_claude_session, parse_codex_session
from decision_memory.service import discover_sessions

REAL_DIR = Path('.codex/fixtures/real-sessions')
CLAUDE_REAL = REAL_DIR / 'claude_real_session.jsonl'
CODEX_REAL = REAL_DIR / 'codex_real_session.jsonl'

pytestmark = pytest.mark.skipif(
    not CLAUDE_REAL.exists() or not CODEX_REAL.exists(),
    reason='optional real-session fixtures are not checked in',
)


def test_discover_sessions_uses_real_session_jsonls():
    sessions = discover_sessions(
        claude_dir=str(REAL_DIR),
        codex_dir=str(REAL_DIR),
    )

    by_source = {session['source_type']: session for session in sessions}

    assert set(by_source) == {'claude', 'codex'}
    assert by_source['claude']['session_file'].endswith('claude_real_session.jsonl')
    assert by_source['codex']['session_file'].endswith('codex_real_session.jsonl')
    assert by_source['claude']['project_name']
    assert by_source['codex']['project_name']


def test_real_session_jsonls_parse_into_transcripts():
    claude = parse_claude_session(CLAUDE_REAL)
    codex = parse_codex_session(CODEX_REAL)

    assert claude.session.source_type == 'claude'
    assert codex.session.source_type == 'codex'
    assert claude.messages
    assert codex.messages
    assert any(message.speaker == 'user' for message in claude.messages)
    assert any(message.speaker == 'assistant' for message in claude.messages)
    assert any(message.speaker == 'user' for message in codex.messages)
    assert any(message.speaker == 'assistant' for message in codex.messages)


def test_real_session_window_builder_filters_command_and_instruction_noise():
    from decision_memory.extract.windows import build_dialogue_windows

    claude_windows = build_dialogue_windows(parse_claude_session(CLAUDE_REAL))
    codex_windows = build_dialogue_windows(parse_codex_session(CODEX_REAL))

    window_text = "\n".join(
        window.prompt_text() for window in [*claude_windows, *codex_windows]
    ).lower()

    assert "agents md instructions" not in window_text
    assert "launching skill" not in window_text
    assert "persisted output" not in window_text
    assert "scanning 650 session files" not in window_text
    assert "scanning 656 session files" not in window_text
    assert "subagent_notification" not in window_text


def test_real_sessions_detect_design_phase_before_artifact_filtering():
    from decision_memory.extract.phases import detect_design_phase, slice_transcript_to_phase

    codex_phase = detect_design_phase(parse_codex_session(CODEX_REAL))
    claude_phase = detect_design_phase(parse_claude_session(CLAUDE_REAL))

    assert codex_phase is not None
    assert codex_phase.phase == "design"

    # The Claude real fixture may be a continuation of an already-started design
    # session without a full start/end pair after parsing; when detected, it must
    # still resolve to the design phase.
    if claude_phase is not None:
        assert claude_phase.phase == "design"

    codex_text = "\n".join(
        message.text
        for message in slice_transcript_to_phase(
            parse_codex_session(CODEX_REAL), codex_phase
        ).messages
    ).lower()
    assert "brainstorm" in codex_text
    assert "writing-plans" in codex_text or "implementation plan" in codex_text
