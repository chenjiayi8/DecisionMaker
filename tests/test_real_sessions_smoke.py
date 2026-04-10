from pathlib import Path

import pytest

from decision_memory.extract.claims import extract_claims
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


def test_real_session_extraction_filters_command_and_instruction_noise():
    claude_claims, _ = extract_claims(parse_claude_session(CLAUDE_REAL))
    codex_claims, _ = extract_claims(parse_codex_session(CODEX_REAL))

    normalized = [claim.normalized_statement for claim in [*claude_claims, *codex_claims]]

    assert all("agents md instructions" not in claim for claim in normalized)
    assert all("launching skill" not in claim for claim in normalized)
    assert all("persisted output" not in claim for claim in normalized)
    assert all("scanning 650 session files" not in claim for claim in normalized)
    assert all("scanning 656 session files" not in claim for claim in normalized)
