from __future__ import annotations

from .models import QueryOption, QueryRewrite, Recommendation
from .rewrite import tokenize


def _score_option(option: QueryOption, candidate_claims: list[dict], query_terms: set[str]) -> tuple[float, list[dict[str, str]]]:
    option_terms = set(tokenize(option.label)) | {feature.lower() for feature in option.features}
    score = 0.0
    evidence: list[dict[str, str]] = []
    for claim in candidate_claims:
        status = claim["status"]
        if status in {"retracted", "superseded"}:
            continue
        claim_terms = set(tokenize(claim["normalized_statement"]))
        overlap = option_terms & claim_terms
        if not overlap:
            continue
        if query_terms and not (claim_terms & query_terms or overlap):
            continue
        weight = float(claim["confidence"]) * len(overlap)
        if status == "contradicted":
            weight *= -1
        score += weight
        evidence.extend(claim["evidence_references"])
    dedup = {(ref["claim_id"], ref["span_id"], ref["evidence_role"]): ref for ref in evidence}
    return score, sorted(dedup.values(), key=lambda ref: (ref["claim_id"], ref["span_id"]))


def resolve_options(rewrite: QueryRewrite, options: list[QueryOption], candidate_claims: list[dict]) -> Recommendation:
    considered: list[dict] = []
    query_terms = set(rewrite.explicit_terms) | set(rewrite.inferred_terms)
    for option in options:
        score, evidence = _score_option(option, candidate_claims, query_terms)
        considered.append({"option_id": option.option_id, "label": option.label, "score": round(score, 4), "evidence_references": evidence})
    positives = [item for item in considered if item["score"] > 0 and item["evidence_references"]]
    if not positives:
        return Recommendation(None, 0.0, "no_supporting_claims", [], sorted(considered, key=lambda item: item["option_id"]))
    positives.sort(key=lambda item: (-item["score"], item["option_id"]))
    winner = positives[0]
    total = sum(item["score"] for item in positives)
    confidence = round(winner["score"] / total, 3) if total else 0.0
    return Recommendation(winner["option_id"], confidence, "supported_by_evidence", winner["evidence_references"], sorted(considered, key=lambda item: item["option_id"]))
