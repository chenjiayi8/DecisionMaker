from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .models import QueryOption, QueryRewrite, Recommendation
from .rewrite import tokenize

REJECTING_CLAIM_TYPES = {"refusal"}
SUPPORTING_CLAIM_TYPES = {
    "alternative",
    "decision",
    "preference",
    "constraint",
    "process_pattern",
}
REJECTION_CUES = {
    "refuse",
    "refused",
    "reject",
    "rejected",
    "no",
    "not",
    "only",
    "instead",
    "rather",
    "than",
}
USER_STANCE_CLAIM_TYPES = {"alternative", "decision", "preference", "refusal"}
USER_REJECTION_CLAIM_TYPES = REJECTING_CLAIM_TYPES | {"decision", "preference"}
EXPLICIT_REJECTION_TERMS = {
    "avoid",
    "avoided",
    "avoiding",
    "refuse",
    "refused",
    "reject",
    "rejected",
}
EXPLICIT_REJECTION_PHRASES = (
    "should not",
    "do not",
    "don't",
    "must not",
    "prefer not",
    "not use",
    "not to use",
    "not only",
    "rather than",
)


@dataclass(frozen=True, slots=True)
class StanceEvent:
    option_id: str
    stance: str
    strength: float
    claim_id: str
    claim_type: str
    source_id: str
    message_index: int
    timestamp: str | None
    speaker: str
    evidence_references: tuple[dict[str, str], ...]
    explicit_user_stance: bool


MAX_PUBLIC_EVIDENCE_REFS = 5


@dataclass(frozen=True, slots=True)
class EvidenceSummary:
    references: list[dict[str, str]]
    total_count: int
    truncated: bool


def _option_terms(option: QueryOption) -> set[str]:
    terms = set(tokenize(option.label))
    for feature in option.features:
        terms.update(tokenize(feature))
    return terms


def _claim_text(claim: dict) -> str:
    chunks = [claim.get("normalized_statement", ""), claim.get("rationale_summary", "") or ""]
    for evidence in claim.get("evidence", []):
        chunks.append(evidence.get("text", "") or "")
    return " ".join(chunk for chunk in chunks if chunk)


def _support_text(claim: dict) -> str:
    if str(claim.get("claim_type", "decision")) != "alternative":
        return _claim_text(claim)
    chunks = [claim.get("normalized_statement", ""), claim.get("rationale_summary", "") or ""]
    return " ".join(chunk for chunk in chunks if chunk)


def _rejection_text(claim: dict) -> str:
    return claim.get("normalized_statement", "") or ""


def _opposed_refusal_text(text: str) -> str:
    lowered = text.lower()
    rather_than_index = lowered.find("rather than")
    if rather_than_index >= 0:
        after_marker = text[rather_than_index + len("rather than") :]
        return after_marker.split(",", 1)[0].strip() or after_marker

    alternative_markers = (
        " and instead ",
        " but instead ",
        " instead ",
        " and requested ",
        " but requested ",
        " and wants ",
        " but wants ",
        " and wanted ",
        " but wanted ",
        " and asked for ",
        " but asked for ",
        " while requesting ",
        " in favor of ",
    )
    marker_indexes = [
        lowered.find(marker) for marker in alternative_markers if lowered.find(marker) >= 0
    ]
    if not marker_indexes:
        return text
    return text[: min(marker_indexes)].strip() or text


def _evidence_references(claim: dict, role: str = "support") -> tuple[dict[str, str], ...]:
    refs = claim.get("evidence_references") or []
    if refs:
        return tuple(
            {
                "claim_id": str(ref["claim_id"]),
                "span_id": str(ref["span_id"]),
                "evidence_role": role,
            }
            for ref in refs
        )
    return tuple(
        {
            "claim_id": str(claim["claim_id"]),
            "span_id": str(evidence["span_id"]),
            "evidence_role": role,
        }
        for evidence in claim.get("evidence", [])
    )


def _primary_evidence(claim: dict) -> dict[str, Any]:
    evidence = claim.get("evidence") or []
    if evidence:
        return sorted(
            evidence,
            key=lambda item: (
                str(item.get("source_id") or claim.get("source_id") or ""),
                int(item.get("message_index") or 0),
                str(item.get("span_id") or ""),
            ),
        )[-1]
    return {}


def _is_userish(claim: dict, evidence: dict[str, Any]) -> bool:
    if evidence.get("speaker") == "user":
        return True
    text = f"{claim.get('normalized_statement', '')} {claim.get('rationale_summary', '')}".lower()
    return "the user" in text


def _has_user_evidence(evidence: dict[str, Any]) -> bool:
    return evidence.get("speaker") == "user"


def _has_rejection_cue(text: str) -> bool:
    terms = set(tokenize(text))
    if terms & REJECTION_CUES:
        return True
    lowered = text.lower()
    return (
        "should not" in lowered
        or "do not" in lowered
        or "not only" in lowered
        or "rather than" in lowered
    )


def _has_explicit_rejection_cue(text: str) -> bool:
    lowered = text.lower()
    terms = set(tokenize(text))
    return bool(terms & EXPLICIT_REJECTION_TERMS) or any(
        phrase in lowered for phrase in EXPLICIT_REJECTION_PHRASES
    )


def _has_strong_rejection_overlap(
    option: QueryOption,
    option_terms: set[str],
    rejected_terms: set[str],
) -> bool:
    label_terms = set(tokenize(option.label))
    label_overlap = label_terms & rejected_terms
    if label_terms and len(label_overlap) >= min(2, len(label_terms)):
        return True
    return "only" in option_terms and "only" in rejected_terms and bool(label_overlap)


def _is_opposition(claim: dict, option: QueryOption, option_terms: set[str]) -> bool:
    claim_type = str(claim.get("claim_type", "decision"))
    if claim_type not in USER_REJECTION_CLAIM_TYPES:
        return False
    evidence = _primary_evidence(claim)
    if not _has_user_evidence(evidence):
        return False
    text = _claim_text(claim) if claim_type in {"decision", "preference"} else _rejection_text(claim)
    if claim_type == "refusal":
        text = _opposed_refusal_text(text)
    rejected_terms = set(tokenize(text))
    overlap = option_terms & rejected_terms
    label_overlap = set(tokenize(option.label)) & rejected_terms
    if not overlap:
        return False
    if claim_type in {"decision", "preference"}:
        return _has_explicit_rejection_cue(text) and _has_strong_rejection_overlap(
            option,
            option_terms,
            rejected_terms,
        )
    if "only" in option_terms and "only" in rejected_terms:
        return True
    if len(label_overlap) >= 2:
        return True
    return len(overlap) >= 3 and _has_rejection_cue(text)


def _is_support(
    claim: dict,
    option: QueryOption,
    option_terms: set[str],
    query_terms: set[str],
) -> bool:
    status = claim.get("status")
    if status in {"retracted", "superseded", "contradicted"}:
        return False
    claim_type = str(claim.get("claim_type", "decision"))
    text = _support_text(claim)
    claim_terms = set(tokenize(text))
    overlap = option_terms & claim_terms
    if not overlap:
        return False
    if query_terms and not (claim_terms & query_terms or overlap):
        return False
    if claim_type not in SUPPORTING_CLAIM_TYPES:
        return False
    if claim_type in {"decision", "preference"} and _is_opposition(claim, option, option_terms):
        return False
    return True


def _is_explicit_support(claim: dict, option: QueryOption, option_terms: set[str]) -> bool:
    claim_type = str(claim.get("claim_type", "decision"))
    if claim_type not in {"alternative", "decision", "preference"}:
        return False
    if _is_opposition(claim, option, option_terms):
        return False
    claim_terms = set(tokenize(_support_text(claim)))
    return len(option_terms & claim_terms) >= 2


def _parse_timestamp(value: str | None) -> datetime:
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _event_sort_key(event: StanceEvent) -> tuple:
    return (
        _parse_timestamp(event.timestamp),
        event.message_index,
        event.source_id,
        event.claim_id,
        event.stance,
    )


def _event_semantic_order_key(event: StanceEvent) -> tuple:
    return (
        _parse_timestamp(event.timestamp),
        event.message_index,
        event.source_id,
    )


def _score_support(claim: dict, option_terms: set[str]) -> float:
    claim_terms = set(tokenize(_support_text(claim)))
    overlap = option_terms & claim_terms
    weight = float(claim.get("confidence", 0.0)) * len(overlap)
    claim_type = str(claim.get("claim_type", "decision"))
    if claim_type in {"decision", "preference"}:
        weight *= 1.2
    elif claim_type == "constraint":
        weight *= 1.1
    elif claim_type == "alternative":
        weight *= 1.1
    elif claim_type == "process_pattern":
        weight *= 0.8
    evidence = _primary_evidence(claim)
    if _is_userish(claim, evidence):
        weight *= 1.2
    elif evidence.get("speaker") == "assistant":
        weight *= 0.7
    return weight


def _build_stance_events(
    option: QueryOption,
    candidate_claims: list[dict],
    query_terms: set[str],
) -> list[StanceEvent]:
    option_terms = _option_terms(option)
    events: list[StanceEvent] = []
    for claim in candidate_claims:
        if claim.get("status") in {"retracted", "superseded", "contradicted"}:
            continue
        evidence = _primary_evidence(claim)
        source_id = str(evidence.get("source_id") or claim.get("source_id") or "")
        message_index = int(evidence.get("message_index") or 0)
        timestamp = (
            evidence.get("timestamp") or claim.get("last_supported_at") or claim.get("created_at")
        )
        speaker = str(evidence.get("speaker") or "")
        claim_type = str(claim.get("claim_type", "decision"))
        user_stance_claim = _has_user_evidence(evidence) and claim_type in USER_STANCE_CLAIM_TYPES
        if _is_opposition(claim, option, option_terms):
            events.append(
                StanceEvent(
                    option_id=option.option_id,
                    stance="opposes",
                    strength=float(claim.get("confidence", 0.0)),
                    claim_id=str(claim["claim_id"]),
                    claim_type=claim_type,
                    source_id=source_id,
                    message_index=message_index,
                    timestamp=timestamp,
                    speaker=speaker,
                    evidence_references=_evidence_references(claim, "oppose"),
                    explicit_user_stance=user_stance_claim,
                )
            )
        if _is_support(claim, option, option_terms, query_terms):
            explicit_support = _has_user_evidence(evidence) and _is_explicit_support(
                claim,
                option,
                option_terms,
            )
            events.append(
                StanceEvent(
                    option_id=option.option_id,
                    stance="supports",
                    strength=_score_support(claim, option_terms),
                    claim_id=str(claim["claim_id"]),
                    claim_type=claim_type,
                    source_id=source_id,
                    message_index=message_index,
                    timestamp=timestamp,
                    speaker=speaker,
                    evidence_references=_evidence_references(claim, "support"),
                    explicit_user_stance=explicit_support,
                )
            )
    return sorted(events, key=_event_sort_key)


def _latest_explicit_user_event(events: list[StanceEvent]) -> StanceEvent | None:
    explicit_events = [event for event in events if event.explicit_user_stance]
    if not explicit_events:
        return None
    latest_order = max(_event_semantic_order_key(event) for event in explicit_events)
    latest_events = [
        event for event in explicit_events if _event_semantic_order_key(event) == latest_order
    ]
    latest_stances = {event.stance for event in latest_events}
    if latest_stances == {"supports", "opposes"}:
        return None
    return sorted(latest_events, key=_event_sort_key)[-1]


def _dedup_refs(refs: list[dict[str, str]]) -> list[dict[str, str]]:
    dedup = {(ref["claim_id"], ref["span_id"], ref["evidence_role"]): ref for ref in refs}
    return sorted(
        dedup.values(), key=lambda ref: (ref["claim_id"], ref["span_id"], ref["evidence_role"])
    )


def _public_event_sort_key(event: StanceEvent) -> tuple:
    claim_type_rank = {
        "refusal": 0,
        "decision": 1,
        "preference": 2,
        "constraint": 3,
        "alternative": 4,
        "process_pattern": 5,
    }.get(event.claim_type, 6)
    return (
        0 if event.explicit_user_stance else 1,
        claim_type_rank,
        -event.strength,
        _parse_timestamp(event.timestamp),
        event.message_index,
        event.source_id,
        event.claim_id,
        event.stance,
    )


def _compact_event_evidence(events: list[StanceEvent]) -> EvidenceSummary:
    all_refs = _dedup_refs([ref for event in events for ref in event.evidence_references])
    ranked_refs: list[dict[str, str]] = []
    for event in sorted(events, key=_public_event_sort_key):
        for ref in event.evidence_references:
            if ref not in ranked_refs:
                ranked_refs.append(ref)
            if len(ranked_refs) == MAX_PUBLIC_EVIDENCE_REFS:
                return EvidenceSummary(
                    ranked_refs,
                    len(all_refs),
                    len(all_refs) > MAX_PUBLIC_EVIDENCE_REFS,
                )
    return EvidenceSummary(
        ranked_refs,
        len(all_refs),
        len(all_refs) > MAX_PUBLIC_EVIDENCE_REFS,
    )


def _dedup_refs_in_order(refs: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for ref in refs:
        key = (ref["claim_id"], ref["span_id"], ref["evidence_role"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


def _compact_refs(refs: list[dict[str, str]]) -> EvidenceSummary:
    deduped = _dedup_refs_in_order(refs)
    public_refs = deduped[:MAX_PUBLIC_EVIDENCE_REFS]
    return EvidenceSummary(
        public_refs,
        len(deduped),
        len(deduped) > MAX_PUBLIC_EVIDENCE_REFS,
    )


def resolve_options(
    rewrite: QueryRewrite,
    options: list[QueryOption],
    candidate_claims: list[dict],
) -> Recommendation:
    considered: list[dict] = []
    query_terms = set(rewrite.explicit_terms) | set(rewrite.inferred_terms)
    for option in options:
        events = _build_stance_events(option, candidate_claims, query_terms)
        latest_explicit = _latest_explicit_user_event(events)
        support_events = [event for event in events if event.stance == "supports"]
        vetoed = latest_explicit is not None and latest_explicit.stance == "opposes"
        score = 0.0 if vetoed else sum(event.strength for event in support_events)
        support_summary = _compact_event_evidence(support_events)
        veto_events = [latest_explicit] if vetoed and latest_explicit is not None else []
        veto_summary = _compact_event_evidence(veto_events)
        item = {
            "option_id": option.option_id,
            "label": option.label,
            "score": round(score, 4),
            "evidence_references": support_summary.references,
            "evidence_total": support_summary.total_count,
            "evidence_truncated": support_summary.truncated,
            "vetoed": vetoed,
            "veto_reason": "later_user_refusal" if vetoed else None,
            "veto_evidence_references": veto_summary.references,
            "veto_evidence_total": veto_summary.total_count,
            "veto_evidence_truncated": veto_summary.truncated,
        }
        considered.append(item)
    positives = [
        item
        for item in considered
        if item["score"] > 0 and item["evidence_total"] > 0 and not item["vetoed"]
    ]
    sorted_considered = sorted(considered, key=lambda item: item["option_id"])
    if not positives:
        return Recommendation(
            None,
            0.0,
            "no_supporting_claims",
            [],
            sorted_considered,
            0,
            False,
        )
    positives.sort(key=lambda item: (-item["score"], item["option_id"]))
    winner = positives[0]
    total = sum(item["score"] for item in positives)
    confidence = round(winner["score"] / total, 3) if total else 0.0
    used_override = any(item["vetoed"] for item in considered)
    reason = (
        "supported_by_evidence_with_hard_override" if used_override else "supported_by_evidence"
    )
    recommendation_refs = [
        ref
        for item in sorted_considered
        if item["vetoed"]
        for ref in item["veto_evidence_references"]
    ]
    recommendation_refs.extend(winner["evidence_references"])
    recommendation_summary = _compact_refs(recommendation_refs)
    recommendation_total = winner["evidence_total"] + sum(
        item["veto_evidence_total"] for item in considered if item["vetoed"]
    )
    return Recommendation(
        winner["option_id"],
        confidence,
        reason,
        recommendation_summary.references,
        sorted_considered,
        recommendation_total,
        recommendation_total > len(recommendation_summary.references),
    )
