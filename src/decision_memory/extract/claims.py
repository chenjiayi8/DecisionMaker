from __future__ import annotations

import json
import re

from decision_memory.db import build_source_id, session_file_hash
from decision_memory.models import EvidenceSpan, ExtractedClaim, Transcript, stable_id

from .frames import build_evidence_frames

SECRET_ASSIGNMENT_RE = re.compile(
    r"\b([A-Za-z0-9_-]*(?:token|secret|password|passwd|pwd|api[_-]?key|access[_-]?key)[A-Za-z0-9_-]*\s*(?:=|:)\s*)([^\s,;]+)",
    re.IGNORECASE,
)
BEARER_TOKEN_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def normalize_statement(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def summarize(text: str, limit: int = 160) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def derive_object(text: str, claim_type: str) -> str:
    lowered = text.lower()
    if claim_type == "preference" and "prefer" in lowered:
        parts = re.split(r"prefer", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) > 1:
            return parts[1].strip(" .")
    if claim_type == "decision" and "use" in lowered:
        parts = re.split(r"use", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) > 1:
            return parts[1].strip(" .")
    return text.strip()


def redact_sensitive_text(text: str) -> str:
    redacted = SECRET_ASSIGNMENT_RE.sub(lambda match: f"{match.group(1)}[REDACTED]", text)
    redacted = BEARER_TOKEN_RE.sub(lambda match: f"{match.group(1)}[REDACTED]", redacted)
    return EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)


def extract_claims(transcript: Transcript) -> tuple[list[ExtractedClaim], list[EvidenceSpan]]:
    frames = build_evidence_frames(transcript)
    file_hash = session_file_hash(transcript.session.session_file)
    source_id = build_source_id(transcript.session.source_type, transcript.session.session_id, file_hash)
    claims: list[ExtractedClaim] = []
    spans: list[EvidenceSpan] = []
    for frame in frames:
        text = redact_sensitive_text(frame.text)
        normalized = normalize_statement(text)
        span_id = stable_id(source_id, frame.message_index, normalized)
        claim_id = stable_id(transcript.session.session_id, frame.message_index, normalized)
        spans.append(EvidenceSpan(span_id, source_id, frame.speaker, frame.message_index, text, frame.timestamp))
        claims.append(ExtractedClaim(
            claim_id=claim_id,
            claim_type=frame.claim_type,
            subject="frank" if frame.authority == "user" else "accepted_assistant_proposal",
            predicate=frame.claim_type,
            object=derive_object(text, frame.claim_type),
            normalized_statement=normalized,
            rationale_summary=summarize(text),
            status="active",
            confidence=1.0 if frame.authority == "user" else 0.9,
            created_at=frame.timestamp,
            last_supported_at=frame.timestamp,
            extractor_metadata_json=json.dumps({"authority": frame.authority, "speaker": frame.speaker, "message_index": frame.message_index}, sort_keys=True),
        ))
    return claims, spans
