from __future__ import annotations

import re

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
)

NOISE_REGEXES = (
    re.compile(r"\bExit code \d+\b.*\bFAILED\b", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bTraceback \(most recent call last\):", re.IGNORECASE),
    re.compile(r"\bThe file .+ has been updated successfully\.\s*$", re.IGNORECASE),
    re.compile(r"\bScanning \d+ session files\b", re.IGNORECASE),
    re.compile(r"\bFound '.+' in \d+ sessions\b", re.IGNORECASE),
    re.compile(r"\bResume:\s+cd\b", re.IGNORECASE),
    re.compile(r"\bOutput too large \(", re.IGNORECASE),
)


def is_operational_artifact(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return True
    if any(marker in compact for marker in NOISE_SUBSTRINGS):
        return True
    if any(regex.search(compact) for regex in NOISE_REGEXES):
        return True
    return False
