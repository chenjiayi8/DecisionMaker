from __future__ import annotations

import json

import pytest

from decision_memory.db import ValidationError
from decision_memory.extract.claims import extract_claims, normalize_statement
from decision_memory.extract.llm import ExtractedMemory, ExtractedMemoryBatch
from decision_memory.extract.phases import PhaseWindow
from decision_memory.ingest import parse_claude_session


class FakeExtractor:
    def __init__(self, *batches: ExtractedMemoryBatch) -> None:
        self._batches = list(batches)
        self.windows = []

    def extract_window(self, window):
        self.windows.append(window)
        if not self._batches:
            return ExtractedMemoryBatch(memories=[])
        return self._batches.pop(0)


def _write_claude_fixture(path, messages: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (role, text) in enumerate(messages):
        rows.append(
            json.dumps(
                {
                    "type": role,
                    "message": {"role": role, "content": text},
                    "timestamp": f"2026-04-09T07:28:{10 + index:02d}.000Z",
                    "cwd": "/tmp/demo",
                    "sessionId": "s1",
                }
            )
        )
    path.write_text("\n".join(rows))


def test_extract_claims_stores_accepted_proposal_with_acceptance_evidence(tmp_path):
    fixture = tmp_path / "accepted.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "We should use raw_sql for exploratory AI queries."),
            ("user", "Yes, that works."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use raw_sql for exploratory AI queries.",
                proposal_summary="Use raw_sql for exploratory AI queries.",
                user_stance="accepted",
                evidence_message_indices=[0, 1],
                confidence=0.9,
            )
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert [claim.normalized_statement for claim in bundle.claims] == [
        "use raw sql for exploratory ai queries"
    ]
    assert len(bundle.spans) == 2
    assert bundle.claim_evidence[bundle.claims[0].claim_id] == [
        span.span_id for span in bundle.spans
    ]


def test_extract_claims_stores_refusal_reason_and_alternative(tmp_path):
    fixture = tmp_path / "refusal.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "I can store tool usage approvals as process memories."),
            (
                "user",
                "No, tool usage approvals are not useful durable memory. Use OpenAI structured output instead.",
            ),
        ],
    )
    statement = "Do not store tool usage approvals in memory."
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="refusal",
                statement=statement,
                proposal_summary="Store tool usage approvals as process memories.",
                user_stance="refused",
                refusal_reason="Tool usage approvals are not useful durable memory.",
                user_suggested_alternative="Use OpenAI structured output instead.",
                evidence_message_indices=[0, 1],
                confidence=0.91,
            )
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert len(bundle.claims) == 1
    claim = bundle.claims[0]
    assert claim.claim_type == "refusal"
    assert claim.object == statement
    assert "Tool usage approvals are not useful durable memory." in claim.rationale_summary
    assert "Use OpenAI structured output instead." in claim.rationale_summary


def test_extract_claims_filters_noise_and_low_confidence(tmp_path):
    fixture = tmp_path / "noise.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "We should use raw_sql for exploratory AI queries."),
            ("user", "Yes, that works."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="noise",
                statement="Bare confirmation without durable content.",
                user_stance="unclear",
                evidence_message_indices=[1],
                confidence=0.98,
                noise_reason="Bare confirmation.",
            ),
            ExtractedMemory(
                memory_type="decision",
                statement="Use raw_sql for exploratory AI queries.",
                user_stance="accepted",
                evidence_message_indices=[0, 1],
                confidence=0.74,
            ),
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert bundle.claims == []
    assert bundle.spans == []
    assert bundle.claim_evidence == {}


def test_extract_claims_drops_transient_operational_status_claims(tmp_path):
    fixture = tmp_path / "status.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "Yes, SQLite sounds right."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="The working tree is clean.",
                user_stance="accepted",
                evidence_message_indices=[3],
                confidence=0.99,
            ),
            ExtractedMemory(
                memory_type="decision",
                statement="Assistant completed and saved the plan.",
                user_stance="accepted",
                evidence_message_indices=[3],
                confidence=0.99,
            ),
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert bundle.claims == []
    assert bundle.spans == []
    assert bundle.claim_evidence == {}


def test_extract_claims_drops_operational_wrapper_even_with_durable_proposal_summary(tmp_path):
    fixture = tmp_path / "durable-proposal.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should prefer precision over recall for personal memory extraction."),
            ("user", "Yes, precision matters more here."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="preference",
                statement="Assistant updated the memory extraction preference.",
                proposal_summary="Prefer precision over recall for personal memory extraction.",
                user_stance="accepted",
                evidence_message_indices=[1, 2],
                confidence=0.95,
            )
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    assert bundle.claims == []
    assert bundle.spans == []
    assert bundle.claim_evidence == {}


def test_extract_claims_keeps_durable_design_claims_with_phase_metadata(tmp_path):
    fixture = tmp_path / "durable.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("user", "$brainstorming design memory extraction"),
            ("assistant", "We should use SQLite as the system of record."),
            ("user", "Yes, SQLite sounds right."),
            ("assistant", "Spec written and ready for implementation planning."),
        ],
    )
    phase = PhaseWindow("design", 0, 3, [0, 1, 2, 3])
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use SQLite as the system of record.",
                user_stance="accepted",
                evidence_message_indices=[1, 2],
                confidence=0.95,
            ),
            ExtractedMemory(
                memory_type="preference",
                statement="Prefer precision over recall for personal memory extraction.",
                user_stance="accepted",
                evidence_message_indices=[0, 2],
                confidence=0.91,
            ),
        ]
    )

    bundle = extract_claims(
        parse_claude_session(fixture),
        extractor=FakeExtractor(batch),
        phase_window=phase,
    )

    assert [claim.claim_type for claim in bundle.claims] == ["decision", "preference"]
    metadata = [json.loads(claim.extractor_metadata_json) for claim in bundle.claims]
    assert all(item["phase"] == "design" for item in metadata)
    assert all(item["phase_start_index"] == 0 for item in metadata)
    assert all(item["phase_end_index"] == 3 for item in metadata)


def test_extract_claims_fails_when_evidence_index_is_unknown(tmp_path):
    fixture = tmp_path / "unknown.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "We should use raw_sql for exploratory AI queries."),
            ("user", "Yes, that works."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use raw_sql for exploratory AI queries.",
                user_stance="accepted",
                evidence_message_indices=[42],
                confidence=0.9,
            )
        ]
    )

    with pytest.raises(ValidationError, match="unknown evidence message index 42"):
        extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))


def test_normalize_statement_remains_stable():
    assert (
        normalize_statement("Use raw_sql for exploratory AI queries.")
        == "use raw sql for exploratory ai queries"
    )


def test_extract_claims_redacts_sensitive_memory_fields_and_metadata(tmp_path):
    fixture = tmp_path / "secret-memory.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "We should use token=raw-secret-value for frank@example.com."),
            ("user", "Yes, use token=raw-secret-value for frank@example.com."),
        ],
    )
    batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use token=raw-secret-value for frank@example.com.",
                proposal_summary="Use token=raw-secret-value for frank@example.com.",
                user_stance="accepted",
                refusal_reason="Avoid emailing frank@example.com with token=raw-secret-value.",
                user_suggested_alternative="Use api_key:raw-secret-value offline.",
                evidence_message_indices=[0, 1],
                confidence=0.9,
                noise_reason="Contains frank@example.com and token=raw-secret-value.",
            )
        ]
    )

    bundle = extract_claims(parse_claude_session(fixture), extractor=FakeExtractor(batch))

    claim = bundle.claims[0]
    persisted_text = "\n".join(
        [
            claim.claim_id,
            claim.object,
            claim.normalized_statement,
            claim.rationale_summary,
            claim.extractor_metadata_json,
            *(span.text for span in bundle.spans),
        ]
    )
    assert "raw-secret-value" not in persisted_text
    assert "frank@example.com" not in persisted_text
    assert "[REDACTED]" in persisted_text
    assert "[REDACTED_EMAIL]" in persisted_text


def test_extract_claims_merges_duplicate_claims_and_sorts_evidence_links(tmp_path):
    fixture = tmp_path / "duplicates.jsonl"
    _write_claude_fixture(
        fixture,
        [
            ("assistant", "We should use raw_sql for exploratory AI queries."),
            ("user", "Yes, that works."),
            ("assistant", "Use raw_sql for exploratory AI queries going forward."),
            ("user", "Agreed."),
        ],
    )
    first_batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use raw_sql for exploratory AI queries.",
                proposal_summary="Use raw_sql for exploratory AI queries.",
                user_stance="accepted",
                evidence_message_indices=[1, 0],
                confidence=0.9,
            )
        ]
    )
    second_batch = ExtractedMemoryBatch(
        memories=[
            ExtractedMemory(
                memory_type="decision",
                statement="Use raw_sql for exploratory AI queries!",
                proposal_summary="Use raw_sql for exploratory AI queries going forward.",
                user_stance="accepted",
                evidence_message_indices=[2, 1],
                confidence=0.88,
            )
        ]
    )

    bundle = extract_claims(
        parse_claude_session(fixture),
        extractor=FakeExtractor(first_batch, second_batch),
    )

    assert len(bundle.claims) == 1
    claim = bundle.claims[0]
    assert claim.normalized_statement == "use raw sql for exploratory ai queries"
    assert [span.message_index for span in bundle.spans] == [0, 1, 2]
    linked_spans = bundle.claim_evidence[claim.claim_id]
    assert linked_spans == [span.span_id for span in bundle.spans]


def test_extract_claims_compacts_many_real_session_windows(tmp_path):
    fixture = tmp_path / "many.jsonl"
    messages: list[tuple[str, str]] = []
    for index in range(12):
        messages.extend(
            [
                ("assistant", f"Proposal {index}: use raw_sql for exploration."),
                ("user", "Yes, that works."),
            ]
        )
    _write_claude_fixture(fixture, messages)
    extractor = FakeExtractor()

    bundle = extract_claims(parse_claude_session(fixture), extractor=extractor)

    assert bundle.claims == []
    assert len(extractor.windows) < 12
    assert all(len(window.prompt_text()) <= 3000 for window in extractor.windows)
