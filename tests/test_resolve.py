from decision_memory.models import QueryOption
from decision_memory.resolve import MAX_PUBLIC_EVIDENCE_REFS, resolve_options
from decision_memory.rewrite import rewrite_query


def _option(option_id: str, label: str, features: list[str]) -> QueryOption:
    return QueryOption(option_id=option_id, label=label, features=features)


def _ref(
    claim_id: str,
    span_id: str,
    *,
    role: str = "support",
    speaker: str = "user",
    message_index: int = 0,
    timestamp: str = "2026-04-16T00:00:00.000Z",
    text: str = "",
) -> dict:
    return {
        "claim_id": claim_id,
        "span_id": span_id,
        "evidence_role": role,
        "speaker": speaker,
        "message_index": message_index,
        "timestamp": timestamp,
        "text": text,
        "source_id": "source-main",
    }


def _candidate(
    claim_id: str,
    statement: str,
    *,
    claim_type: str = "decision",
    confidence: float = 1.0,
    status: str = "active",
    speaker: str = "user",
    message_index: int = 0,
    timestamp: str = "2026-04-16T00:00:00.000Z",
    evidence_text: str | None = None,
    source_id: str = "source-main",
) -> dict:
    span_id = f"span-{claim_id}"
    text = evidence_text if evidence_text is not None else statement
    evidence = _ref(
        claim_id,
        span_id,
        speaker=speaker,
        message_index=message_index,
        timestamp=timestamp,
        text=text,
    )
    evidence["source_id"] = source_id
    return {
        "claim_id": claim_id,
        "claim_type": claim_type,
        "normalized_statement": statement,
        "rationale_summary": statement,
        "status": status,
        "confidence": confidence,
        "source_id": source_id,
        "project_name": "DecisionMaker",
        "created_at": timestamp,
        "last_supported_at": timestamp,
        "evidence_references": [
            {"claim_id": claim_id, "span_id": span_id, "evidence_role": "support"}
        ],
        "evidence": [evidence],
    }


def _db_config_options() -> list[QueryOption]:
    return [
        _option(
            "a",
            "Runtime env only",
            ["Require DECISION_MEMORY_DB only in MCP client runtime env"],
        ),
        _option(
            "b",
            "Installed local config",
            [
                "Configure DECISION_MEMORY_DB during installation setup-local",
                "Let MCP runtime read shared local config",
            ],
        ),
    ]


def test_resolver_chooses_supported_option_and_applies_deterministic_tie_breaking():
    rewrite = rewrite_query(
        "Which storage should we use for local evidence-backed decisions?",
        [
            QueryOption(option_id="b", label="SQLite Local", features=["sqlite", "local"]),
            QueryOption(
                option_id="a", label="SQLite Structured", features=["sqlite", "structured_claims"]
            ),
        ],
    )
    candidate_claims = [
        {
            "claim_id": "claim-1",
            "claim_type": "decision",
            "normalized_statement": "we should use sqlite as the system of record",
            "rationale_summary": "Use SQLite",
            "status": "active",
            "confidence": 1.0,
            "evidence_references": [
                {"claim_id": "claim-1", "span_id": "span-1", "evidence_role": "support"}
            ],
        }
    ]
    recommendation = resolve_options(
        rewrite,
        [
            QueryOption(option_id="b", label="SQLite Local", features=["sqlite", "local"]),
            QueryOption(
                option_id="a", label="SQLite Structured", features=["sqlite", "structured_claims"]
            ),
        ],
        candidate_claims,
    )
    assert recommendation.choice == "a"
    assert recommendation.evidence_references == [
        {"claim_id": "claim-1", "span_id": "span-1", "evidence_role": "support"}
    ]


def test_later_user_refusal_vetoes_refused_option_and_selects_supported_alternative():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-original",
            "the design proposed decision memory db only in mcp runtime configuration",
            speaker="assistant",
            message_index=16,
            timestamp="2026-04-16T11:05:10.198Z",
        ),
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-install-decision",
            "the user wants decision memory db to be configured during installation as well not only at mcp runtime",
            claim_type="decision",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-installed-env",
            "use a env file under the app owned installed local folder as the production configuration source",
            claim_type="decision",
            message_index=27,
            timestamp="2026-04-16T12:00:48.806Z",
            evidence_text="use .env under installed folder",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    assert recommendation.choice == "b"
    assert recommendation.reason == "supported_by_evidence_with_hard_override"
    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert considered["a"]["veto_reason"] == "later_user_refusal"
    assert considered["a"]["veto_evidence_references"] == [
        {
            "claim_id": "claim-runtime-refused",
            "span_id": "span-claim-runtime-refused",
            "evidence_role": "oppose",
        }
    ]
    assert considered["b"]["vetoed"] is False


def test_later_user_refusal_selects_alternative_claim_type():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-install-alternative",
            "the user suggested installed local config for decision memory db configuration",
            claim_type="alternative",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert considered["b"]["vetoed"] is False
    assert recommendation.choice == "b"


def test_refusal_with_instead_clause_does_not_veto_suggested_alternative():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused-with-alternative",
            "the user refused runtime env only and instead requested installed local config",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No runtime env only; use installed local config instead.",
        ),
        _candidate(
            "claim-install-alternative",
            "the user suggested installed local config for decision memory db configuration",
            claim_type="alternative",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No runtime env only; use installed local config instead.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert considered["b"]["vetoed"] is False
    assert recommendation.choice == "b"


def test_refusal_with_rather_than_clause_vetoes_rejected_option_only():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused-rather-than",
            "the user requested installed local config rather than runtime env only",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="Use installed local config rather than runtime env only.",
        ),
        _candidate(
            "claim-install-alternative",
            "the user suggested installed local config for decision memory db configuration",
            claim_type="alternative",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="Use installed local config rather than runtime env only.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert considered["b"]["vetoed"] is False
    assert recommendation.choice == "b"


def test_later_user_support_recovers_previously_refused_option():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-runtime-approved-later",
            "the user decided runtime env only is acceptable for decision memory db configuration",
            claim_type="decision",
            message_index=40,
            timestamp="2026-04-16T14:00:00.000Z",
            evidence_text="Actually runtime env only is fine for DECISION_MEMORY_DB.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is False
    assert recommendation.choice == "a"


def test_user_decision_rejecting_runtime_env_only_does_not_support_refused_option():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-rejected-decision",
            "the user decided we should not use runtime env only for decision memory db configuration",
            claim_type="decision",
            message_index=30,
            timestamp="2026-04-16T13:00:00.000Z",
            evidence_text="We should not use runtime env only for DECISION_MEMORY_DB.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert recommendation.choice != "a"
    assert considered["a"]["score"] == 0.0
    assert considered["a"]["evidence_references"] == []
    assert considered["a"]["vetoed"] is True


def test_user_preference_rejecting_runtime_env_only_does_not_support_refused_option():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-rejected-preference",
            "the user prefers not to use runtime env only for decision memory db configuration",
            claim_type="preference",
            message_index=30,
            timestamp="2026-04-16T13:00:00.000Z",
            evidence_text="Prefer not to use runtime env only for DECISION_MEMORY_DB.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert recommendation.choice != "a"
    assert considered["a"]["score"] == 0.0
    assert considered["a"]["evidence_references"] == []
    assert considered["a"]["vetoed"] is True


def test_assistant_only_support_does_not_recover_user_refused_option():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-assistant-runtime-summary",
            "the assistant summarized that runtime env only could configure decision memory db",
            claim_type="decision",
            speaker="assistant",
            message_index=40,
            timestamp="2026-04-16T14:00:00.000Z",
            evidence_text="Runtime env only could configure DECISION_MEMORY_DB.",
        ),
        _candidate(
            "claim-install-decision",
            "the user wants decision memory db to be configured during installation as well not only at mcp runtime",
            claim_type="decision",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert recommendation.choice == "b"


def test_same_turn_refusal_and_decision_claims_reconcile_as_one_correction():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-install-decision",
            "the user wants decision memory db to be configured during installation as well not only at mcp runtime",
            claim_type="decision",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is True
    assert considered["b"]["vetoed"] is False
    assert recommendation.choice == "b"


def test_assistant_refusal_summary_does_not_hard_veto_user_supported_option():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-user-support",
            "the user decided runtime env only is acceptable for decision memory db configuration",
            claim_type="decision",
            message_index=20,
            timestamp="2026-04-16T11:00:00.000Z",
            evidence_text="Runtime env only is fine for DECISION_MEMORY_DB.",
        ),
        _candidate(
            "claim-assistant-refusal-summary",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            speaker="assistant",
            message_index=21,
            timestamp="2026-04-16T11:05:00.000Z",
            evidence_text="The user refused runtime-only configuration.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is False
    assert considered["a"]["veto_reason"] is None
    assert recommendation.choice == "a"


def test_contradicted_user_refusal_does_not_veto_active_user_support():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-user-support",
            "the user decided runtime env only is acceptable for decision memory db configuration",
            claim_type="decision",
            message_index=20,
            timestamp="2026-04-16T11:00:00.000Z",
            evidence_text="Runtime env only is fine for DECISION_MEMORY_DB.",
        ),
        _candidate(
            "claim-runtime-contradicted-refusal",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            status="contradicted",
            message_index=21,
            timestamp="2026-04-16T11:05:00.000Z",
            evidence_text="No, DECISION_MEMORY_DB should not be runtime only.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is False
    assert considered["a"]["veto_reason"] is None
    assert recommendation.choice == "a"


def test_same_turn_support_and_refusal_for_same_option_is_ambiguous_not_hard_veto():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    timestamp = "2026-04-16T11:23:47.896Z"
    candidate_claims = [
        _candidate(
            "claim-a-runtime-support",
            "the user decided runtime env only is acceptable for decision memory db configuration",
            claim_type="decision",
            message_index=23,
            timestamp=timestamp,
            evidence_text="Actually runtime env only is fine for DECISION_MEMORY_DB.",
        ),
        _candidate(
            "claim-z-runtime-refusal",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp=timestamp,
            evidence_text="No, DECISION_MEMORY_DB should not be runtime only.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    considered = {item["option_id"]: item for item in recommendation.considered_options}
    assert considered["a"]["vetoed"] is False
    assert considered["a"]["veto_reason"] is None
    assert recommendation.choice == "a"


def test_unknown_claim_type_does_not_count_as_supporting_evidence():
    options = [
        QueryOption(option_id="sqlite", label="SQLite", features=["sqlite", "local"]),
    ]
    rewrite = rewrite_query("Which storage should we use for v1?", options)
    candidate_claims = [
        _candidate(
            "claim-unknown-sqlite",
            "sqlite local storage appeared in a noisy transcript note",
            claim_type="noise",
            message_index=1,
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    assert recommendation.choice is None
    assert recommendation.reason == "no_supporting_claims"
    assert recommendation.considered_options[0]["evidence_references"] == []


def test_resolver_compacts_public_evidence_and_reports_full_count():
    options = [_option("a", "SQLite Local", ["sqlite", "local"])]
    rewrite = rewrite_query("Which local sqlite storage should we use?", options)
    candidate_claims = [
        _candidate(
            f"claim-sqlite-{index}",
            f"the user prefers sqlite local storage evidence item {index}",
            message_index=index,
            timestamp=f"2026-04-16T00:00:{index:02d}.000Z",
        )
        for index in range(MAX_PUBLIC_EVIDENCE_REFS + 3)
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    assert recommendation.choice == "a"
    assert recommendation.evidence_total == MAX_PUBLIC_EVIDENCE_REFS + 3
    assert recommendation.evidence_truncated is True
    assert len(recommendation.evidence_references) == MAX_PUBLIC_EVIDENCE_REFS
    considered = recommendation.considered_options[0]
    assert considered["evidence_total"] == MAX_PUBLIC_EVIDENCE_REFS + 3
    assert considered["evidence_truncated"] is True
    assert len(considered["evidence_references"]) == MAX_PUBLIC_EVIDENCE_REFS


def test_hard_override_public_evidence_leads_with_veto_reference():
    options = _db_config_options()
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-install-decision",
            "the user wants decision memory db to be configured during installation as well not only at mcp runtime",
            claim_type="decision",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-installed-env",
            "use a env file under the app owned installed local folder as the production configuration source",
            claim_type="decision",
            message_index=27,
            timestamp="2026-04-16T12:00:48.806Z",
            evidence_text="use .env under installed folder",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    assert recommendation.choice == "b"
    assert recommendation.reason == "supported_by_evidence_with_hard_override"
    assert recommendation.evidence_references[0] == {
        "claim_id": "claim-runtime-refused",
        "span_id": "span-claim-runtime-refused",
        "evidence_role": "oppose",
    }
    assert any(
        ref["claim_id"] == "claim-install-decision"
        and ref["evidence_role"] == "support"
        for ref in recommendation.evidence_references
    )


def test_duplicate_veto_evidence_counts_once_in_recommendation_summary():
    options = _db_config_options() + [
        _option(
            "c",
            "MCP runtime only",
            ["Require DECISION_MEMORY_DB only in MCP server runtime configuration"],
        )
    ]
    rewrite = rewrite_query(
        "Which local production configuration direction should DecisionMemory prefer?", options
    )
    candidate_claims = [
        _candidate(
            "claim-runtime-refused",
            "the user refused the proposal that decision memory db should only be required in the mcp server runtime configuration",
            claim_type="refusal",
            message_index=23,
            timestamp="2026-04-16T11:23:47.896Z",
            evidence_text="No, DECISION_MEMORY_DB should be configured also when installed",
        ),
        _candidate(
            "claim-install-decision",
            "the user selected installed local config for decision memory db configuration",
            claim_type="decision",
            message_index=24,
            timestamp="2026-04-16T11:24:47.896Z",
            evidence_text="Use installed local config for DECISION_MEMORY_DB.",
        ),
    ]

    recommendation = resolve_options(rewrite, options, candidate_claims)

    assert recommendation.choice == "b"
    assert recommendation.evidence_total == 2
    assert recommendation.evidence_truncated is False
    assert recommendation.evidence_references == [
        {
            "claim_id": "claim-runtime-refused",
            "span_id": "span-claim-runtime-refused",
            "evidence_role": "oppose",
        },
        {
            "claim_id": "claim-install-decision",
            "span_id": "span-claim-install-decision",
            "evidence_role": "support",
        },
    ]
