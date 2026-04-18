from __future__ import annotations

import json
import re
from dataclasses import dataclass

from decision_memory.db import ValidationError, build_source_id, session_file_hash
from decision_memory.models import (
    EvidenceSpan,
    ExtractedClaim,
    ExtractedClaimBundle,
    Transcript,
    TranscriptMessage,
    stable_id,
)

from .artifacts import redact_sensitive_text
from .llm import ExtractedMemory, MemoryExtractor, OpenAIExtractor
from .phases import PhaseWindow
from .windows import DialogueWindow, build_dialogue_windows

MIN_CONFIDENCE = 0.75
COMPACT_WINDOW_THRESHOLD = 10
COMPACT_WINDOW_MAX_CHARS = 3000
SKIPPED_MEMORY_TYPES = {"noise"}
TRANSIENT_OPERATIONAL_PATTERNS = (
    re.compile(r"\bworking tree is clean\b", re.IGNORECASE),
    re.compile(r"\bnot yet a git repository\b", re.IGNORECASE),
    re.compile(r"\btests? (?:passed|failed|passing|failing)\b", re.IGNORECASE),
    re.compile(r"\bfile .+ updated successfully\b", re.IGNORECASE),
    re.compile(r"\b(?:searched|checked|found) .+ no remaining references\b", re.IGNORECASE),
    re.compile(
        r"\bassistant (?:completed|saved|wrote|moved|copied|renamed|searched|checked|ran|created|updated)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:copied|moved|renamed|created|updated|saved|wrote) "
        r"(?:the )?(?:file|files|test|tests|fixture|fixtures|plan|spec|implementation|branch|"
        r"commit|changes?|patch|docs?|database|schema|migration|helper|module|class|function|"
        r"script|config|configuration)\b",
        re.IGNORECASE,
    ),
)

DURABLE_OVERRIDE_PATTERNS = (
    re.compile(r"\buse .+ as the system of record\b", re.IGNORECASE),
    re.compile(r"\bprefer .+\b", re.IGNORECASE),
    re.compile(r"\bkeep .+ under .+\b", re.IGNORECASE),
    re.compile(r"\ballow .+\b", re.IGNORECASE),
    re.compile(r"\bGit-first project identity\b", re.IGNORECASE),
)


@dataclass(slots=True)
class SanitizedMemory:
    memory_type: str
    statement: str
    proposal_summary: str | None
    user_stance: str
    refusal_reason: str | None
    user_suggested_alternative: str | None
    evidence_message_indices: list[int]
    confidence: float
    noise_reason: str | None


@dataclass(slots=True)
class ClaimAggregate:
    memory: SanitizedMemory
    span_ids_by_message_index: dict[int, str]


def normalize_statement(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _redact_optional(text: str | None) -> str | None:
    if text is None:
        return None
    return redact_sensitive_text(text)


def _sanitize_memory(memory: ExtractedMemory) -> SanitizedMemory:
    return SanitizedMemory(
        memory_type=memory.memory_type,
        statement=redact_sensitive_text(memory.statement),
        proposal_summary=_redact_optional(memory.proposal_summary),
        user_stance=memory.user_stance,
        refusal_reason=_redact_optional(memory.refusal_reason),
        user_suggested_alternative=_redact_optional(memory.user_suggested_alternative),
        evidence_message_indices=list(memory.evidence_message_indices),
        confidence=memory.confidence,
        noise_reason=_redact_optional(memory.noise_reason),
    )


def summarize_memory(memory: SanitizedMemory, limit: int = 240) -> str:
    parts = [memory.statement]
    if memory.refusal_reason:
        parts.append(f"Reason: {memory.refusal_reason}")
    if memory.user_suggested_alternative:
        parts.append(f"Alternative: {memory.user_suggested_alternative}")
    compact = " ".join(" ".join(part.split()) for part in parts if part and part.strip())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def _span_for_message(source_id: str, message: TranscriptMessage) -> EvidenceSpan:
    text = redact_sensitive_text(message.text)
    normalized = normalize_statement(text)
    span_id = stable_id(source_id, message.message_index, normalized)
    return EvidenceSpan(
        span_id=span_id,
        source_id=source_id,
        speaker=message.speaker,
        message_index=message.message_index,
        text=text,
        timestamp=message.timestamp,
    )


def _metadata_json(
    memory: SanitizedMemory,
    evidence_message_indices: list[int],
    phase_window: PhaseWindow | None,
) -> str:
    metadata = {
        "extractor": "openai_structured",
        "proposal_summary": memory.proposal_summary,
        "user_stance": memory.user_stance,
        "refusal_reason": memory.refusal_reason,
        "user_suggested_alternative": memory.user_suggested_alternative,
        "evidence_message_indices": evidence_message_indices,
        "noise_reason": memory.noise_reason,
    }
    if phase_window is not None:
        metadata["phase"] = phase_window.phase
        metadata["phase_start_index"] = phase_window.phase_start_index
        metadata["phase_end_index"] = phase_window.phase_end_index
    return json.dumps(metadata, sort_keys=True)


def _classifier_text(memory: SanitizedMemory) -> str:
    return "\n".join(
        part.strip()
        for part in (
            memory.statement,
            memory.proposal_summary,
            memory.refusal_reason,
            memory.user_suggested_alternative,
            memory.noise_reason,
        )
        if part and part.strip()
    )


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _is_transient_operational_memory(memory: SanitizedMemory) -> bool:
    if _matches_any(memory.statement, DURABLE_OVERRIDE_PATTERNS):
        return False
    return _matches_any(_classifier_text(memory), TRANSIENT_OPERATIONAL_PATTERNS)


def _claim_for_aggregate(
    transcript: Transcript,
    key: tuple[str, str],
    aggregate: ClaimAggregate,
    spans_by_id: dict[str, EvidenceSpan],
    phase_window: PhaseWindow | None,
    source_id: str,
    source_scoped_claim_ids: bool = False,
) -> ExtractedClaim:
    memory_type, normalized_statement = key
    sorted_span_ids = _sorted_span_ids(aggregate, spans_by_id)
    evidence_spans = [spans_by_id[span_id] for span_id in sorted_span_ids]
    evidence_message_indices = [span.message_index for span in evidence_spans]
    claim_scope = source_id if source_scoped_claim_ids else transcript.session.session_id
    return ExtractedClaim(
        claim_id=stable_id(claim_scope, memory_type, normalized_statement),
        claim_type=memory_type,
        subject="frank",
        predicate=memory_type,
        object=aggregate.memory.statement,
        normalized_statement=normalized_statement,
        rationale_summary=summarize_memory(aggregate.memory),
        status="active",
        confidence=aggregate.memory.confidence,
        created_at=evidence_spans[0].timestamp if evidence_spans else None,
        last_supported_at=evidence_spans[-1].timestamp if evidence_spans else None,
        extractor_metadata_json=_metadata_json(
            aggregate.memory,
            evidence_message_indices,
            phase_window,
        ),
    )


def _sorted_span_ids(
    aggregate: ClaimAggregate,
    spans_by_id: dict[str, EvidenceSpan],
) -> list[str]:
    return [
        span_id
        for _message_index, span_id in sorted(
            aggregate.span_ids_by_message_index.items(),
            key=lambda item: (item[0], spans_by_id[item[1]].span_id),
        )
    ]


def _should_keep(memory: ExtractedMemory, min_confidence: float) -> bool:
    if memory.memory_type in SKIPPED_MEMORY_TYPES:
        return False
    if memory.confidence < min_confidence:
        return False
    return bool(memory.statement.strip())


def _compact_dialogue_windows(windows: list[DialogueWindow]) -> list[DialogueWindow]:
    if len(windows) <= COMPACT_WINDOW_THRESHOLD:
        return windows

    compacted: list[DialogueWindow] = []
    current_messages: list[TranscriptMessage] = []
    current_indices: set[int] = set()

    def flush_current() -> None:
        nonlocal current_messages, current_indices
        if len(current_messages) >= 2:
            compacted.append(
                DialogueWindow(
                    window_id="-".join(str(message.message_index) for message in current_messages),
                    messages=current_messages,
                )
            )
        current_messages = []
        current_indices = set()

    for window in windows:
        additions = [
            message for message in window.messages if message.message_index not in current_indices
        ]
        candidate_messages = [*current_messages, *additions]
        candidate = DialogueWindow(
            window_id="-".join(str(message.message_index) for message in candidate_messages),
            messages=candidate_messages,
        )
        if current_messages and len(candidate.prompt_text()) > COMPACT_WINDOW_MAX_CHARS:
            flush_current()
        for message in window.messages:
            if message.message_index not in current_indices:
                current_messages.append(message)
                current_indices.add(message.message_index)
    flush_current()

    return compacted


def extract_claims(
    transcript: Transcript,
    *,
    extractor: MemoryExtractor | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    phase_window: PhaseWindow | None = None,
    session_file_hash_override: str | None = None,
    source_scoped_claim_ids: bool = False,
) -> ExtractedClaimBundle:
    active_extractor = extractor or OpenAIExtractor.from_env()
    file_hash = session_file_hash_override or session_file_hash(transcript.session.session_file)
    source_id = build_source_id(
        transcript.session.source_type, transcript.session.session_id, file_hash
    )
    messages_by_index = {message.message_index: message for message in transcript.messages}

    spans_by_id: dict[str, EvidenceSpan] = {}
    aggregates: dict[tuple[str, str], ClaimAggregate] = {}
    claim_keys: list[tuple[str, str]] = []

    for window in _compact_dialogue_windows(build_dialogue_windows(transcript)):
        batch = active_extractor.extract_window(window)
        for memory in batch.memories:
            if not _should_keep(memory, min_confidence):
                continue
            sanitized_memory = _sanitize_memory(memory)
            if _is_transient_operational_memory(sanitized_memory):
                continue
            normalized_statement = normalize_statement(sanitized_memory.statement)
            if not normalized_statement:
                continue
            key = (sanitized_memory.memory_type, normalized_statement)
            if key not in aggregates:
                aggregates[key] = ClaimAggregate(sanitized_memory, {})
                claim_keys.append(key)
            elif sanitized_memory.confidence > aggregates[key].memory.confidence:
                aggregates[key].memory.confidence = sanitized_memory.confidence

            aggregate = aggregates[key]
            for message_index in sanitized_memory.evidence_message_indices:
                message = messages_by_index.get(message_index)
                if message is None:
                    raise ValidationError(f"unknown evidence message index {message_index}")
                span = _span_for_message(source_id, message)
                spans_by_id.setdefault(span.span_id, span)
                aggregate.span_ids_by_message_index[message.message_index] = span.span_id

    claims: list[ExtractedClaim] = []
    claim_evidence: dict[str, list[str]] = {}
    used_span_ids: set[str] = set()
    for key in claim_keys:
        aggregate = aggregates[key]
        span_ids = _sorted_span_ids(aggregate, spans_by_id)
        if not span_ids:
            raise ValidationError("extracted memory requires at least one evidence span")
        claim = _claim_for_aggregate(
            transcript,
            key,
            aggregate,
            spans_by_id,
            phase_window,
            source_id,
            source_scoped_claim_ids=source_scoped_claim_ids,
        )
        claims.append(claim)
        claim_evidence[claim.claim_id] = span_ids
        used_span_ids.update(span_ids)

    return ExtractedClaimBundle(
        claims=claims,
        spans=sorted(
            (span for span_id, span in spans_by_id.items() if span_id in used_span_ids),
            key=lambda span: (span.message_index, span.span_id),
        ),
        claim_evidence=claim_evidence,
    )
