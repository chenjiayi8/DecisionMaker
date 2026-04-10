from decision_memory.models import QueryOption
from decision_memory.resolve import resolve_options
from decision_memory.rewrite import rewrite_query


def test_resolver_chooses_supported_option_and_applies_deterministic_tie_breaking():
    rewrite = rewrite_query(
        "Which storage should we use for local evidence-backed decisions?",
        [
            QueryOption(option_id="b", label="SQLite Local", features=["sqlite", "local"]),
            QueryOption(option_id="a", label="SQLite Structured", features=["sqlite", "structured_claims"]),
        ],
    )
    candidate_claims = [{
        "claim_id": "claim-1",
        "claim_type": "decision",
        "normalized_statement": "we should use sqlite as the system of record",
        "rationale_summary": "Use SQLite",
        "status": "active",
        "confidence": 1.0,
        "evidence_references": [{"claim_id": "claim-1", "span_id": "span-1", "evidence_role": "support"}],
    }]
    recommendation = resolve_options(rewrite, [
        QueryOption(option_id="b", label="SQLite Local", features=["sqlite", "local"]),
        QueryOption(option_id="a", label="SQLite Structured", features=["sqlite", "structured_claims"]),
    ], candidate_claims)
    assert recommendation.choice == "a"
    assert recommendation.evidence_references == [{"claim_id": "claim-1", "span_id": "span-1", "evidence_role": "support"}]
