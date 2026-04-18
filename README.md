# Decision Memory MCP

Local, evidence-backed decision memory for Claude/Codex sessions. It discovers local session transcripts, extracts conservative design claims with evidence snippets, stores them in SQLite, and exposes local read tools plus a write-capable ingest tool through the `decision-memory` CLI and `decision-memory-mcp` stdio MCP server.

## Capabilities And Privacy

- Discover Claude and Codex session JSONL files.
- Derive stable project identity from `cwd` (git-root basename preferred).
- Normalize transcripts, extract conservative claims, and persist sources, claims, and evidence in SQLite with deterministic IDs.
- Resolve option queries with grounded evidence references through CLI and MCP tool wrappers.
- Keep production data local after ingestion: the database is private to this machine unless you copy or sync it elsewhere. Evidence snippets are stored in the local/private DB; the extractor redacts common secrets and email addresses, but session logs can still contain sensitive context.
- `decision-memory ingest` and MCP `ingest_tool` send redacted dialogue windows to the configured OpenAI-compatible endpoint with `store=false`. The endpoint must support the OpenAI Responses API structured-output parse behavior used by this project. Redaction is best-effort; do not ingest transcripts that cannot be sent to that endpoint.
- `search-claims`, `inspect-claim`, `delegate-query`, `explain-choice`, and MCP read tools use only local SQLite after ingestion and do not call OpenAI.

## Local Production Install

Recommended install with `pipx` from the repository checkout or a built package:

```bash
pipx install .
```

Fallback virtualenv install:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
```

Initialize the single-machine production folder, database, and LLM provider settings:

```bash
decision-memory setup-local
```

`decision-memory setup-local` is interactive by default. Press Enter to accept the default production paths and OpenAI-compatible provider values, or type custom provider values when prompted. By default it creates `~/.local/share/decision-memory/.env` and `~/.local/share/decision-memory/decision-memory.db` with permissions tightened where the OS allows it. The generated `.env` content is equivalent to:

```dotenv
DECISION_MEMORY_DB=~/.local/share/decision-memory/decision-memory.db
OPENAI_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

`OPENAI_KEY` is required only for `decision-memory ingest` and MCP `ingest_tool`. Ingest sends best-effort redacted dialogue windows to the configured OpenAI-compatible endpoint with `store=false`. The base URL defaults to OpenAI's API endpoint and can be changed to another OpenAI-compatible `/v1` endpoint, but custom endpoints must support the OpenAI Responses API structured-output parse behavior used by this project. Users should verify third-party provider retention behavior for `store=false` before ingesting sensitive transcripts. Do not ingest transcripts that cannot be sent to the configured endpoint. Query commands and MCP read tools use the existing SQLite data without calling the provider after ingestion.

**Migration note:** Existing installs that use `OPENAI_API_KEY` or `DECISION_MEMORY_OPENAI_MODEL` must rerun `decision-memory setup-local` or rename them to `OPENAI_KEY` / `OPENAI_MODEL`; old names are ignored.

For CI, scripts, or manual `.env` editing, create the same production files without prompts:

```bash
decision-memory setup-local --non-interactive
```

## CLI Usage After Setup

After `decision-memory setup-local`, commands read `DECISION_MEMORY_DB` from the app `.env`, so normal production use does not need `--db`.

`decision-memory ingest` scans the canonical local session folders by default:

```text
~/.codex/sessions
~/.claude/projects
```

Run a normal local ingest with:

```bash
decision-memory ingest
```

Preview the same default sources before ingesting with:

```bash
decision-memory discover-sessions
```

`decision-memory discover-sessions` scans the same `~/.codex/sessions` and
`~/.claude/projects` folders by default, and accepts the same `--codex-dir` and
`--claude-dir` override flags. It prints compact JSON counts by default so large
local transcript stores do not flood the terminal; pass `--include-sessions`
when you need the full per-session file details.

When run in an interactive terminal, ingest shows a compact progress bar on stderr, for example `50/3000 [###---------------------------]`. The final stdout remains compact JSON so scripts and pipes can parse command results without filtering progress text. By default, stdout includes `issue_count`, `issues_omitted`, and `log_path` instead of every issue string; pass `--include-issues` when you intentionally need the full issue list inline.

Ingest uses up to 5 extraction workers by default. Session discovery, parsing, phase management, idempotency checks, SQLite writes, progress reporting, and final aggregation stay in the main process; only the LLM extraction requests run concurrently. A failed session extraction or persistence write is recorded as an issue and does not stop the overall ingest. Human-readable warnings are printed to stderr, and structured ingest events are appended to `~/.local/share/decision-memory/logs/ingest.jsonl`.

Override either source folder when needed:

```bash
decision-memory ingest --codex-dir /path/to/codex/sessions --claude-dir /path/to/claude/projects
```

Read-only commands continue to use only local SQLite data after ingestion:

```bash
decision-memory status
decision-memory search-claims --query sqlite
decision-memory search-claims --query sqlite --project DecisionMaker
decision-memory inspect-claim --claim-id <claim-id>
decision-memory delegate-query --question "Which storage should I use?" --options-json '[{"option_id":"sqlite","label":"SQLite","features":["sqlite","local"]},{"option_id":"postgres","label":"Postgres","features":["postgres","server"]}]'
decision-memory explain-choice --question "Why sqlite?" --options-json '[{"option_id":"sqlite","label":"SQLite","features":["sqlite","local"]},{"option_id":"postgres","label":"Postgres","features":["postgres","server"]}]'
```

Use `decision-memory status` to inspect the configured database without calling
the provider. It prints JSON totals for ingested sessions, claims, evidence
spans, extraction phases, and claim distributions by source type, project,
status, and claim type.

Use `--project <name>` to search one logical project memory. Project names are logical identities such as `DecisionMaker`, not filesystem paths; worktrees for the same project intentionally share the same memory scope.

Each `--options-json` entry must be an object with `option_id`, `label`, and `features`; `features` is a list of search terms for that option.

Use `--db /path/to/decision-memory.db` on CLI commands or `decision-memory-mcp --db /path/to/decision-memory.db` only when you intentionally want to override the configured production database.

Avoid running multiple ingests concurrently. Multiple readers are fine, but concurrent ingest processes can duplicate expensive extraction work or contend on the same SQLite file.

## MCP Usage

Run MCP clients against the installed stdio command:

```bash
decision-memory-mcp
```

`stdio` means the MCP client launches a local process and talks to it over that process's stdin/stdout. There is no HTTP port, network listener, or shared server required.

Example MCP client config:

```json
{
  "mcpServers": {
    "decision-memory": {
      "command": "decision-memory-mcp"
    }
  }
}
```

Current MCP tools:

- `ingest_tool(filepath=None, content=None, source_type=None)` — ingest exactly one Claude or Codex JSONL session. Provide exactly one of `filepath` or `content`; omit `source_type` to auto-detect, or pass `claude` or `codex`. This tool is write-capable and may call the configured provider.
- `search_claims_tool(query, limit=20, project=None)` — pass a short logical project name such as `DecisionMaker` when you want one project memory; do not use worktree filesystem paths as identity.
- `inspect_claim_tool(claim_id)`
- `delegate_query_tool(question, options_json)`
- `explain_choice_tool(question, options_json)`

For `ingest_tool`, `filepath` lets the local MCP process read that path directly. `content` lets the client pass one raw JSONL session without writing a separate raw transcript archive; extracted claims and evidence snippets are still stored in the configured SQLite database.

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
- `recommendation.choice` — selected `option_id`, or `null` when no option has enough supporting evidence.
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
- `veto_reason` — `later_user_refusal` when vetoed, otherwise `null`.
- `veto_evidence_references`
- `veto_evidence_total`
- `veto_evidence_truncated`

`explain_choice_tool` returns `choice` (selected `option_id`, or `null` when no option has enough supporting evidence), `confidence`, `reason`, a human-readable `explanation`, and the same top-level capped evidence summary: `evidence_references`, `evidence_total`, and `evidence_truncated`.

Multiple MCP clients can each launch their own `stdio` process with `decision-memory-mcp`; those processes share the same configured SQLite DB when they read the same `~/.local/share/decision-memory/.env`.
