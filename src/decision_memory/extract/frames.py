from __future__ import annotations

import re

from decision_memory.models import EvidenceFrame, Transcript

ACCEPTANCE_RE = re.compile(
    r"\b(yes|yep|agree|agreed|sounds right|that works|let'?s do that|use that|go with that|correct)\b",
    re.IGNORECASE,
)
USER_COMMITMENT_RE = re.compile(
    r"\b(prefer|must|must not|should|should not|do not|don'?t|cannot|can'?t|go with|choose|decision|always|use)\b",
    re.IGNORECASE,
)
QUESTION_START_RE = re.compile(r"^\s*(what|which|who|when|where|why|how|can|could|should|would|do|does|did|is|are|will)\b", re.IGNORECASE)

NOISE_PATTERNS = (
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<local-command-",
    "<persisted-output>",
    "Base directory for this skill:",
    "# AGENTS.md instructions",
    "Launching skill:",
    "[Request interrupted by user for tool use]",
    "Filesystem sandboxing defines which files can be read or written.",
    "Files called AGENTS.md commonly appear in many places",
)

NOISE_REGEXES = (
    re.compile(r"\bScanning \d+ session files\b", re.IGNORECASE),
    re.compile(r"\bFound '.+' in \d+ sessions\b", re.IGNORECASE),
    re.compile(r"\bResume:\s+cd\b", re.IGNORECASE),
    re.compile(r"\bOutput too large \(", re.IGNORECASE),
)


def infer_claim_type(text: str) -> str:
    lowered = text.lower()
    if "prefer" in lowered:
        return "preference"
    if any(token in lowered for token in ("must", "must not", "do not", "don't", "cannot", "can't", "should not")):
        return "constraint"
    if any(token in lowered for token in ("should use", "use ", "go with", "choose", "decision")):
        return "decision"
    if lowered.startswith("when ") or lowered.startswith("if ") or "always" in lowered:
        return "heuristic"
    return "process_pattern"


def is_explicit_acceptance(text: str) -> bool:
    return bool(ACCEPTANCE_RE.search(text))


def is_conservative_user_claim(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return False
    if is_explicit_acceptance(compact):
        return True
    if compact.endswith("?") or QUESTION_START_RE.search(compact):
        return False
    return bool(USER_COMMITMENT_RE.search(compact))


def is_noise_text(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return True
    if any(pattern in compact for pattern in NOISE_PATTERNS):
        return True
    if any(regex.search(compact) for regex in NOISE_REGEXES):
        return True
    if len(compact) > 1200 and ("<INSTRUCTIONS>" in compact or "## " in compact):
        return True
    return False


def build_evidence_frames(transcript: Transcript) -> list[EvidenceFrame]:
    frames: list[EvidenceFrame] = []
    messages = transcript.messages
    for index, message in enumerate(messages):
        if message.speaker == "user":
            if is_noise_text(message.text):
                continue
            if not is_conservative_user_claim(message.text):
                continue
            frames.append(EvidenceFrame(
                speaker=message.speaker,
                text=message.text,
                authority="user",
                message_index=message.message_index,
                timestamp=message.timestamp,
                claim_type=infer_claim_type(message.text),
            ))
            continue
        if message.speaker != "assistant":
            continue
        if is_noise_text(message.text):
            continue
        if index + 1 < len(messages):
            next_message = messages[index + 1]
            if (
                next_message.speaker == "user"
                and not is_noise_text(next_message.text)
                and is_explicit_acceptance(next_message.text)
            ):
                frames.append(EvidenceFrame(
                    speaker=message.speaker,
                    text=message.text,
                    authority="accepted_assistant",
                    message_index=message.message_index,
                    timestamp=message.timestamp,
                    claim_type=infer_claim_type(message.text),
                ))
    return frames
