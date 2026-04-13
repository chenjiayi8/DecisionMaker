from __future__ import annotations

import re

SECRET_ASSIGNMENT_RE = re.compile(
    r"\b([A-Za-z0-9_-]*(?:token|secret|password|passwd|pwd|api[_-]?key|access[_-]?key)[A-Za-z0-9_-]*\s*(?:=|:)\s*)([^\s,;]+)",
    re.IGNORECASE,
)
BEARER_TOKEN_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def redact_sensitive_text(text: str) -> str:
    redacted = SECRET_ASSIGNMENT_RE.sub(lambda match: f"{match.group(1)}[REDACTED]", text)
    redacted = BEARER_TOKEN_RE.sub(lambda match: f"{match.group(1)}[REDACTED]", redacted)
    return EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)


NOISE_SUBSTRINGS = (
    "<tool_use_error>",
    "<subagent_notification>",
    "<INSTRUCTIONS>",
    "# AGENTS.md instructions",
    "[Request interrupted by user for tool use]",
    "Filesystem sandboxing defines which files can be read or written.",
    "Files called AGENTS.md commonly appear in many places",
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<local-command-",
    "<persisted-output>",
    "<skill>",
    "</skill>",
    "<user_shell_command>",
    "</user_shell_command>",
    "<turn_aborted>",
    "Launching skill:",
    "[OMX_TMUX_INJECT]",
)

NOISE_REGEXES = (
    re.compile(r"\bExit code \d+\b.*\bFAILED\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bTraceback \(most recent call last\):", re.IGNORECASE),
    re.compile(r"\bThe file .+ has been updated successfully\.\s*$", re.IGNORECASE),
    re.compile(r"\bScanning \d+ session files\b", re.IGNORECASE),
    re.compile(r"\bFound '.+' in \d+ sessions\b", re.IGNORECASE),
    re.compile(r"\bResume:\s+cd\b", re.IGNORECASE),
    re.compile(r"\bOutput too large \(", re.IGNORECASE),
    re.compile(r"^Task #\d+ created successfully:", re.IGNORECASE),
    re.compile(r"^Updated task #\d+ status", re.IGNORECASE),
)


def is_operational_artifact(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return True
    if any(marker in compact for marker in NOISE_SUBSTRINGS):
        return True
    if any(regex.search(compact) for regex in NOISE_REGEXES):
        return True
    if len(compact) > 8000 and re.match(r"^\d+\s+#\s+", compact):
        return True
    return False
