# Design-Phase Memory Extraction

Date: 2026-04-14
Status: Draft approved in brainstorming; ready for user review
Scope: Improve decision-memory extraction precision by extracting only from detected brainstorming/design phases in v1.

## Problem

The current LLM extraction path is too permissive. It correctly extracts many design decisions, but it also stores operational and stale status facts such as “the working tree is clean,” “DecisionMaker is not yet a git repository,” “assistant completed and saved the plan,” or “searched the repository and found no remaining references.” These are not durable user decisions or preferences. They appear because assistant action reports and nearby user acknowledgements can look like accepted decisions to the LLM.

The user’s actual durable decisions are mostly made during explicit brainstorming workflows. The extraction pipeline should use those workflow markers instead of treating the whole session as equally memory-worthy.

## Goals

- Extract durable decision memory from detected brainstorming/design phases only for v1.
- Use explicit skill/workflow markers to find the design phase boundaries before artifact filtering.
- Record successfully processed design phase windows, including windows that produce zero claims.
- Avoid repeated LLM calls for the same design phase window.
- Drop transient assistant task/status reports by default, even if the LLM labels them as high-confidence decisions.
- Preserve existing evidence-backed claim storage and confidence filtering.
- Keep the design extensible so future phases such as planning, review, or execution can be added later.

## Non-Goals

- Do not implement extraction from non-design phases in this iteration.
- Do not solve semantic supersession or changed-my-mind conflict resolution in this iteration.
- Do not delete or migrate previously extracted noisy claims from existing analysis databases.
- Do not rely on prompt-only filtering as the enforcement mechanism.
- Do not introduce a broad session-level “already processed” flag that prevents future phase-specific extraction from the same session.

## Proposed Architecture

Add a phase detection layer before the existing artifact filtering and dialogue window construction.

The pipeline becomes:

1. Discover session files.
2. Parse a full transcript as today.
3. Detect an eligible `design` phase window from the full transcript before artifact filtering.
4. If no design phase window exists, skip extraction for that transcript in v1.
5. If the detected phase window was already successfully processed, skip extraction for that phase window.
6. Create a phase-scoped transcript containing only messages from `phase_start_index` through `phase_end_index`.
7. Run existing artifact filtering and dialogue-window construction on the phase-scoped transcript.
8. Call the OpenAI structured extractor as today.
9. Apply the existing confidence/noise filter plus a deterministic durability gate for assistant action/status claims.
10. Persist claims, evidence spans, and claim-evidence links.
11. Record the phase window as processed, even if `claim_count=0`, as long as extraction completed successfully.

## Phase Window Identity

A phase window is the extraction unit. Its identity should be stable for the same session content and phase boundaries:

```text
phase = "design"
phase_start_index = <message index of brainstorming marker>
phase_end_index = <message index of design-writing or planning-transition marker>
phase_window_id = stable_id(source_id, phase, phase_start_index, phase_end_index)
```

The phase key should be unique by:

```text
source_id, phase, phase_start_index, phase_end_index
```

This avoids duplicate extraction work while still allowing future phases from the same source to be processed separately.

## Phase Tracking Table

Add a table such as:

```sql
CREATE TABLE extraction_phases (
    phase_window_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    phase_start_index INTEGER NOT NULL,
    phase_end_index INTEGER NOT NULL,
    extracted_at TEXT NOT NULL,
    claim_count INTEGER NOT NULL,
    FOREIGN KEY(source_id) REFERENCES sources(source_id),
    UNIQUE(source_id, phase, phase_start_index, phase_end_index)
);
```

Behavior:

- If a design phase is detected and extraction succeeds with claims, insert a row with the claim count.
- If a design phase is detected and extraction succeeds with zero durable claims, insert a row with `claim_count=0`.
- If OpenAI/API extraction fails, do not insert the phase row.
- If no design phase is detected, do not insert a phase row because there is no stable phase window key.
- If a matching phase row already exists, skip extraction for that phase window.

## Marker Detection

Phase detection must inspect the full parsed transcript before `is_operational_artifact()` runs, because the useful markers can appear inside skill/tool metadata that artifact filtering would otherwise remove.

Start marker candidates:

- `$brainstorming`
- `/brainstorming`
- `/superpowers:brainstorm`
- `superpowers:brainstorming`
- `Using ... brainstorming`
- `<name>brainstorming</name>`
- `Launching skill: ... brainstorming`

End marker candidates:

- `write the design`
- `writing the design`
- `design doc written`
- `Spec written`
- `writing-plans`
- `implementation plan`
- `Using writing-plans next`
- `Launching skill: ... writing-plans`

Boundary rule:

- `phase_start_index` is the first start marker in the session.
- `phase_end_index` is the last design-writing or planning-transition marker after the start and before implementation work begins.
- The window includes both boundary messages so downstream extraction can see the full context, while artifact filtering can still remove boilerplate.
- If the end marker occurs before the start marker, ignore it.
- If multiple brainstorming windows eventually need support, defer that to a later iteration; v1 handles one design phase window per session.

The end marker is intentionally the last marker instead of the first marker after start. This captures spec revisions and final design approvals that happen after the first draft is written. The deterministic durability gate is responsible for dropping operational file-writing/status chatter inside that larger window.

## Durability Gate

Add a deterministic post-LLM gate in the claim assembly layer. It should drop operational/status claims even if the LLM returns them as high-confidence `decision`, `preference`, `constraint`, or `process_pattern`.

Drop examples:

- “The working tree is clean.”
- “DecisionMaker is not yet a git repository.”
- “Assistant completed and saved the plan.”
- “Searched the repository and found no remaining references.”
- “The file was updated successfully.”
- “Tests passed/failed.”
- “Copied/moved/renamed files” when the statement is merely an assistant action report.

Keep examples:

- “Use SQLite as the system of record.”
- “Prefer precision over recall for personal memory extraction.”
- “Keep real session files under `.codex/fixtures/real-sessions` rather than tracked `tests/fixtures`.”
- “Allow local read-only `raw_sql` in v1.”
- “Use Git-first project identity: repo name when git exists, folder name otherwise.”

The gate should be strict by default. Assistant action reports are non-memory unless they encode an explicit user preference or durable design decision.

## Data Flow And Deduplication

Revisiting the same source session should be safe.

- Phase-window deduplication prevents repeated LLM work for the same detected design phase.
- Claim identity should remain based on existing stable claim inputs such as `session_id`, memory type, and normalized statement.
- Phase data should be recorded as extraction metadata and/or linked through the phase table rather than becoming a separate claim namespace.
- If a later phase is added in the future, it will use a different `phase` value and can process the same source without colliding with the design phase window.
- If a later phase produces the same normalized statement, existing claim-level idempotency should prevent duplicate claims while adding or preserving evidence links as appropriate.

## Error Handling

- Missing design phase markers: skip extraction for that transcript in v1 and report no claims for that source.
- Existing phase window row: skip extraction for that phase window.
- OpenAI/API failure: fail as today and do not mark the phase window as extracted.
- Successful extraction with zero durable claims: insert an `extraction_phases` row with `claim_count=0`.
- Unknown evidence message index: continue to fail loudly as today.
- Ambiguous marker text: prefer skipping extraction over widening the window too aggressively.

## Testing Plan

Add focused tests without calling the real OpenAI API.

Required tests:

1. Phase marker detection finds a design window from `$brainstorming` to `writing-plans`.
2. Phase detection runs before artifact filtering by recognizing markers inside skill/tool metadata.
3. Sessions without a design start marker produce no extraction windows/claims in v1.
4. Sessions with a design start but no design-writing/planning end marker produce no extraction windows/claims in v1.
5. A successfully processed phase with zero claims is recorded with `claim_count=0`.
6. Re-running the same source and phase boundary skips duplicate extraction.
7. A failed OpenAI extraction does not record the phase as extracted.
8. The durability gate drops stale/status claims such as “working tree is clean” and “assistant completed and saved the plan.”
9. The durability gate keeps durable design claims such as SQLite system-of-record and precision-over-recall preferences.
10. Existing evidence index validation still rejects out-of-window or unknown evidence indices.

## Open Questions Deferred

- How to extract from non-design phases such as debugging, code review, or PR shipping.
- How to support multiple separate brainstorming windows inside one long session.
- How to migrate or retract noisy claims already stored in existing analysis databases.
- How to represent semantic supersession when a later phase changes an earlier design decision.
