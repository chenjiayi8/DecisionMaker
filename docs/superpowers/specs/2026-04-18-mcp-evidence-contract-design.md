# MCP Decision Evidence Contract Documentation Design

## Purpose

Document the response contract for `delegate_query_tool` and `explain_choice_tool` for MCP/client integrators. The immediate ambiguity to remove is that top-level `evidence_references` can include both winning-option support and losing-option opposition when the opposition explains a veto or hard override.

## Audience

Primary audience: MCP/client integrators who configure or call Decision Memory tools and need to parse responses correctly.

Secondary audience: maintainers reading the README to understand what the public response shape promises to clients.

## Scope

Add a compact README section near the existing MCP tool list. Do not create a separate API reference yet. The README should remain enough for a client author to parse the current decision-tool responses without reading tests or source code.

## Recommended README Content

Add a subsection titled `Decision tool response contract` after the current MCP tool list.

The section should state:

- `delegate_query_tool` and `explain_choice_tool` return recommendations backed by public evidence references.
- `evidence_references` is a capped decisive evidence sample, not a complete evidence dump.
- `evidence_total` reports how many matching evidence references existed before capping.
- `evidence_truncated` tells clients whether the public list was capped.
- Each evidence reference contains `claim_id`, `span_id`, and `evidence_role`.
- `evidence_role="support"` supports the selected option or a considered option.
- `evidence_role="oppose"` opposes an option.
- Top-level `oppose` references may appear when they explain a veto or hard override of a losing option.
- Clients must not assume top-level `evidence_references` only support the winning option; they should treat the list as the evidence that explains the recommendation and inspect `evidence_role`.

## Field Contract

Document the shape of `delegate_query_tool` as a concise bullet list:

- `rewrite`
- `recommendation.choice`
- `recommendation.confidence`
- `recommendation.reason`
- `recommendation.evidence_references`
- `recommendation.evidence_total`
- `recommendation.evidence_truncated`
- `recommendation.considered_options[]`

Document each `recommendation.considered_options[]` item as including:

- `option_id`
- `label`
- `score`
- `evidence_references`
- `evidence_total`
- `evidence_truncated`
- `vetoed`
- `veto_reason`
- `veto_evidence_references`
- `veto_evidence_total`
- `veto_evidence_truncated`

Document `explain_choice_tool` as returning the selected choice, confidence, reason, human-readable explanation, and the same top-level capped evidence summary.

## Non-goals

- Do not add a dedicated API reference page yet.
- Do not document every internal scoring detail.
- Do not promise the cap value as configurable unless the implementation exposes it as public configuration.
- Do not document generated artifacts such as `build/` or egg-info metadata as canonical docs.

## Success Criteria

- A client integrator can tell that `evidence_references` is capped and should check `evidence_total` / `evidence_truncated`.
- A client integrator can tell that top-level `evidence_references` can include `oppose` entries when they explain a veto or hard override.
- A client integrator can find `considered_options[]` for per-option details.
- The README wording is compact enough to live near the MCP tool list.

## Testing / Verification

Because this is a documentation-only design, verification for the eventual README change should include:

- A README diff review confirming the section is near the MCP tools list.
- Existing relevant tests should still pass, especially `tests/test_mcp_tools.py` and `tests/test_resolve.py`.
- If examples are added later, they should match the tested response shape.
