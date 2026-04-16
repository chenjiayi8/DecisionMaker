# Interactive OpenAI-Compatible LLM Setup Design

## Summary

`decision-memory setup-local` should become the default guided setup path for both local storage and LLM extraction configuration. The command will prompt users for the local SQLite database path and OpenAI-compatible provider settings, while retaining a `--non-interactive` mode for tests, scripts, and CI.

The configured LLM environment variable names will be hard-migrated to:

```dotenv
OPENAI_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

The old names `OPENAI_API_KEY` and `DECISION_MEMORY_OPENAI_MODEL` will no longer be read by the application.

## Goals

- Make a fresh local installation usable without manually editing `~/.local/share/decision-memory/.env`.
- Support OpenAI-compatible providers through a configurable base URL.
- Keep the default base URL explicitly OpenAI-compatible: `https://api.openai.com/v1`.
- Keep the default model as `gpt-5.4-mini`.
- Allow users to leave the API key blank during setup and configure it later.
- Preserve existing `.env` values and unknown custom keys.
- Keep automation possible through `decision-memory setup-local --non-interactive`.

## Non-Goals

- No provider preset picker in this iteration.
- No backward compatibility with `OPENAI_API_KEY` or `DECISION_MEMORY_OPENAI_MODEL`.
- No validation call to the configured LLM provider during setup.
- No migration command separate from `setup-local`.
- No encrypted credential storage; the API key remains in the local app `.env` file with best-effort `0600` permissions.

## User Experience

### New install

Running:

```bash
decision-memory setup-local
```

will prompt through these fields:

1. `DECISION_MEMORY_DB`
   - default: `~/.local/share/decision-memory/decision-memory.db`
2. `OPENAI_KEY`
   - default: blank
   - blank is allowed
   - input should be hidden when the terminal supports hidden input
3. `OPENAI_BASE_URL`
   - default: `https://api.openai.com/v1`
4. `OPENAI_MODEL`
   - default: `gpt-5.4-mini`

After the prompts, the command writes the app `.env`, initializes the database, and prints the same JSON-style setup result currently returned by `setup-local`.

### Existing install

If `~/.local/share/decision-memory/.env` already exists, `setup-local` prompts through every known field. Pressing Enter keeps the current value. Unknown keys remain unchanged.

For `OPENAI_KEY`, the prompt should not print the full current key. It should display a masked summary such as:

```text
current: sk-...abcd
```

If the user presses Enter, the current key is preserved.

### Non-interactive setup

Running:

```bash
decision-memory setup-local --non-interactive
```

will not prompt. It will:

- create the app directory if missing;
- create the `.env` file with defaults if missing;
- preserve existing known and unknown values if the `.env` already exists;
- initialize the configured database.

This mode exists for tests, CI, scripts, and users who want to edit `.env` manually.

## Configuration File Format

The generated app `.env` should contain these known keys in a stable order:

```dotenv
DECISION_MEMORY_DB=/home/user/.local/share/decision-memory/decision-memory.db
OPENAI_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-5.4-mini
```

Existing unknown keys should be preserved after the known key block or in their original relative position if the implementation can do that simply. Stable known-key output is more important than preserving comments exactly.

## Runtime Configuration Semantics

`config.load_environment()` will load app `.env` values into `os.environ` without overriding already-exported process environment values, matching the current precedence pattern.

Project `.env` fallback loading should only allow the new LLM keys:

```python
OPENAI_KEY
OPENAI_BASE_URL
OPENAI_MODEL
```

Project `.env` files must not set or redirect `DECISION_MEMORY_DB` for app-level production usage.

`OpenAIExtractor.from_env()` will read only:

- `OPENAI_KEY`
- `OPENAI_BASE_URL`
- `OPENAI_MODEL`

It will instantiate the SDK as:

```python
OpenAI(api_key=api_key, base_url=base_url)
```

If `OPENAI_BASE_URL` is blank or missing at runtime, the extractor should use `https://api.openai.com/v1`. If `OPENAI_MODEL` is blank or missing, it should use `gpt-5.4-mini`.

## Error Handling

- Blank or missing `OPENAI_KEY` during `setup-local` is allowed.
- Blank or missing `OPENAI_KEY` during ingestion is invalid and should return exit code `2` through the existing `ValidationError` path.
- The missing-key message should name `OPENAI_KEY` and tell the user how to recover:

```text
OPENAI_KEY is required for LLM memory extraction. Run: decision-memory setup-local or edit ~/.local/share/decision-memory/.env
```

- Invalid or unreachable provider URLs are not checked during setup. Provider/API errors will continue to surface during ingestion as extraction failures.
- Hidden input should be best-effort. If unavailable, the setup can fall back to normal input rather than failing.

## Component Changes

### `src/decision_memory/config.py`

Owns local setup configuration behavior:

- define constants for `OPENAI_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`;
- add default base URL/model constants;
- update `PROJECT_ENV_FALLBACK_KEYS` to the new LLM keys only;
- add or update helpers for reading and writing dotenv values;
- add API-key masking helper;
- add prompt helper functions;
- update `setup_local()` to accept an `interactive: bool = True` parameter;
- preserve existing unknown `.env` keys when rewriting known keys.

### `src/decision_memory/cli.py`

Update `setup-local` parser support:

```bash
decision-memory setup-local
decision-memory setup-local --non-interactive
```

Pass `interactive=not args.non_interactive` into `config.setup_local()`.

### `src/decision_memory/extract/llm.py`

Update environment reads and SDK construction:

- replace `OPENAI_API_KEY` with `OPENAI_KEY`;
- replace `DECISION_MEMORY_OPENAI_MODEL` with `OPENAI_MODEL`;
- add `OPENAI_BASE_URL` support;
- pass `base_url` to `OpenAI(...)`;
- update validation messages.

### `README.md`

Document:

- interactive setup behavior;
- non-interactive setup option;
- OpenAI-compatible provider configuration;
- the new env var names;
- that ingestion sends redacted dialogue windows to the configured OpenAI-compatible endpoint;
- that query/MCP reads remain local after ingestion.

## Testing Plan

Add or update tests for:

1. `setup-local --non-interactive` creates the app `.env` with:
   - `DECISION_MEMORY_DB`
   - `OPENAI_KEY=`
   - `OPENAI_BASE_URL=https://api.openai.com/v1`
   - `OPENAI_MODEL=gpt-5.4-mini`
2. Interactive setup writes prompted DB path, API key, base URL, and model.
3. Existing `.env` prompts through all known fields and Enter preserves current values.
4. Existing `.env` unknown keys are preserved.
5. API key masking returns a safe abbreviated representation and never the full key for normal-length keys.
6. Project `.env` fallback reads only `OPENAI_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL`.
7. Old env names are ignored.
8. `OpenAIExtractor.from_env()` passes `api_key`, `base_url`, and model to the SDK/client behavior.
9. Missing `OPENAI_KEY` during ingest returns an actionable validation error.
10. README examples mention `OPENAI_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, OpenAI-compatible endpoints, and `setup-local --non-interactive`.

## Rollout Notes

This is a breaking env-var migration. Existing users who previously added `OPENAI_API_KEY` or `DECISION_MEMORY_OPENAI_MODEL` to the app `.env` must run `decision-memory setup-local` again or edit the app `.env` to use the new names.

The break is intentional because the desired configuration vocabulary is now provider-neutral and aligned with OpenAI-compatible endpoints.
