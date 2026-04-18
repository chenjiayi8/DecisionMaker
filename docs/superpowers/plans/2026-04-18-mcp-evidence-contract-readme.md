# MCP Evidence Contract README Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a compact README contract so MCP/client integrators can correctly parse `delegate_query_tool` and `explain_choice_tool` evidence fields.

**Architecture:** This is a documentation-only change. The README remains the public entry point for installed MCP usage, with a short response-contract subsection inserted immediately after the existing MCP tool list.

**Tech Stack:** Markdown README, Python pytest verification for existing decision-tool behavior.

---

## File Structure

- Modify: `README.md` — add the public MCP decision-tool response contract under the current “Current query-only MCP tools” list.
- Reference only: `docs/superpowers/specs/2026-04-18-mcp-evidence-contract-design.md` — approved design that defines scope and wording intent.
- Test: `tests/test_mcp_tools.py` — existing MCP tool response-shape tests.
- Test: `tests/test_resolve.py` — existing evidence-ranking, truncation, veto, and public-evidence semantics tests.

---

### Task 1: Add the README decision-tool response contract

**Files:**
- Modify: `README.md` near the current MCP tool list that includes `delegate_query_tool(question, options_json)` and `explain_choice_tool(question, options_json)`.

- [ ] **Step 1: Inspect the current README MCP section**

Run:

```bash
sed -n '120,180p' README.md
```

Expected: output includes the MCP stdio config, “Current query-only MCP tools”, and the four tool bullets.

- [ ] **Step 2: Insert the compact response-contract section**

Edit `README.md` by inserting this Markdown immediately after the current four MCP tool bullets and before the paragraph that starts “Multiple MCP clients can each launch...”:

```markdown
### Decision tool response contract

`delegate_query_tool` and `explain_choice_tool` return recommendations backed by public evidence references.

`evidence_references` is a capped, decisive evidence sample, not a complete evidence dump. Use `evidence_total` to see how many matching evidence references existed before capping, and `evidence_truncated` to see whether the public list was capped.

Each evidence reference contains:

- `claim_id`
- `span_id`
- `evidence_role`

`evidence_role` values are:

- `support` — supports the selected option or a considered option.
- `oppose` — opposes an option. Top-level `oppose` references may appear when they explain a veto or hard override of a losing option.

Do not assume top-level `evidence_references` only support the winning option. Treat them as the evidence sample that explains the recommendation, and inspect `evidence_role` before displaying or interpreting each reference.

`delegate_query_tool` returns:

- `rewrite`
- `recommendation.choice`
- `recommendation.confidence`
- `recommendation.reason`
- `recommendation.evidence_references`
- `recommendation.evidence_total`
- `recommendation.evidence_truncated`
- `recommendation.considered_options[]`

Each `recommendation.considered_options[]` item includes:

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

`explain_choice_tool` returns the selected `choice`, `confidence`, `reason`, a human-readable `explanation`, and the same top-level capped evidence summary: `evidence_references`, `evidence_total`, and `evidence_truncated`.
```

- [ ] **Step 3: Verify placement and wording**

Run:

```bash
sed -n '135,220p' README.md
```

Expected: the new `### Decision tool response contract` section appears immediately after the MCP tool list and before the “Multiple MCP clients...” paragraph.

- [ ] **Step 4: Verify key contract terms are present once**

Run:

```bash
rg -n "Decision tool response contract|evidence_total|evidence_truncated|veto_evidence_references|Do not assume top-level" README.md
```

Expected: output includes the new section heading and each listed contract term.

---

### Task 2: Verify behavior still matches the documented contract and commit

**Files:**
- Verify: `tests/test_mcp_tools.py`
- Verify: `tests/test_resolve.py`
- Modify through commit metadata only: git history on the current worktree branch.

- [ ] **Step 1: Run focused tests**

Run:

```bash
python -m pytest tests/test_mcp_tools.py tests/test_resolve.py -q
```

Expected: all focused MCP/resolve tests pass. Current baseline on this worktree is `23 passed` with existing third-party deprecation warnings.

- [ ] **Step 2: Review the README diff**

Run:

```bash
git diff -- README.md
```

Expected: the diff only adds the compact README response-contract section under the MCP tools list.

- [ ] **Step 3: Run GitNexus change detection before committing**

Run:

```bash
# Via MCP tool when available:
# mcp__gitnexus__.detect_changes({"repo":"DecisionMaker","scope":"all"})
```

Expected: no code symbols are affected, or only documentation-level changes are reported.

- [ ] **Step 4: Commit the README documentation update**

Run:

```bash
git add README.md
git commit -m "Document the MCP evidence contract for client integrators" -m "The decision MCP tools now expose compact evidence samples with total/truncation metadata, and client authors need the README to state how to interpret support and opposition evidence. The documentation keeps the contract close to the tool list so MCP integrators can parse responses without reading source or tests." -m "Constraint: User requested compact README contract rather than a dedicated API reference
Rejected: Add a separate docs API page | README-first was chosen for MCP/client integrators
Confidence: high
Scope-risk: narrow
Tested: python -m pytest tests/test_mcp_tools.py tests/test_resolve.py -q
Not-tested: Rendering on package indexes that consume generated PKG-INFO"
```

Expected: commit succeeds on the current worktree branch.
