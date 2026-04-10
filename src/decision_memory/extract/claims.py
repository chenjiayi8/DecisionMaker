from __future__ import annotations

import json
import re

from decision_memory.models import EvidenceSpan, ExtractedClaim, Transcript, stable_id

from .frames import build_evidence_frames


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


def extract_claims(transcript: Transcript) -> tuple[list[ExtractedClaim], list[EvidenceSpan]]:
    frames = build_evidence_frames(transcript)
    source_id = stable_id(transcript.session.source_type, transcript.session.session_id, transcript.session.session_file)
    claims: list[ExtractedClaim] = []
    spans: list[EvidenceSpan] = []
    for frame in frames:
        normalized = normalize_statement(frame.text)
        span_id = stable_id(source_id, frame.message_index, normalized)
        claim_id = stable_id(transcript.session.session_id, frame.message_index, normalized)
        spans.append(EvidenceSpan(span_id, source_id, frame.speaker, frame.message_index, frame.text, frame.timestamp))
        claims.append(ExtractedClaim(
            claim_id=claim_id,
            claim_type=frame.claim_type,
            subject="frank" if frame.authority == "user" else "accepted_assistant_proposal",
            predicate=frame.claim_type,
            object=derive_object(frame.text, frame.claim_type),
            normalized_statement=normalized,
            rationale_summary=summarize(frame.text),
            status="active",
            confidence=1.0 if frame.authority == "user" else 0.9,
            created_at=frame.timestamp,
            last_supported_at=frame.timestamp,
            extractor_metadata_json=json.dumps({"authority": frame.authority, "speaker": frame.speaker, "message_index": frame.message_index}, sort_keys=True),
        ))
    return claims, spans
