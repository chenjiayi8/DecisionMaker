from __future__ import annotations

import re
from dataclasses import dataclass

from decision_memory.models import Transcript, TranscriptMessage, stable_id

START_MARKERS = (
    re.compile(r"\$brainstorming\b", re.IGNORECASE),
    re.compile(r"/brainstorming\b", re.IGNORECASE),
    re.compile(r"/superpowers:brainstorm\b", re.IGNORECASE),
    re.compile(r"superpowers:brainstorming\b", re.IGNORECASE),
    re.compile(r"\busing\b.*\bbrainstorming\b", re.IGNORECASE),
    re.compile(r"<name>\s*brainstorming\s*</name>", re.IGNORECASE),
    re.compile(r"\bLaunching skill:\s*.*brainstorming\b", re.IGNORECASE),
)

END_MARKERS = (
    re.compile(r"\bwrite the design\b", re.IGNORECASE),
    re.compile(r"\bwriting the design\b", re.IGNORECASE),
    re.compile(r"\bdesign doc written\b", re.IGNORECASE),
    re.compile(r"\bSpec written\b", re.IGNORECASE),
    re.compile(r"(?:/)?superpowers:writing-plans\b", re.IGNORECASE),
    re.compile(r"\bUsing\b.*\bwriting-plans\b.*\bnext\b", re.IGNORECASE),
    re.compile(r"\bLaunching skill:\s*.*writing-plans\b", re.IGNORECASE),
)

NEGATED_END_MARKERS = (
    re.compile(r"\bno\b[^.\n]{0,40}\bspec\b[^.\n]{0,20}\bwritten\b[^.\n]{0,20}\byet\b", re.IGNORECASE),
    re.compile(
        r"\bno\b[^.\n]{0,40}\bdesign doc\b[^.\n]{0,20}\bwritten\b[^.\n]{0,20}\byet\b",
        re.IGNORECASE,
    ),
)

IMPLEMENTATION_START_MARKERS = (
    re.compile(r"\bI followed the implementation plan\b", re.IGNORECASE),
    re.compile(r"\bimplementation status\b", re.IGNORECASE),
    re.compile(r"\btests? passed\b", re.IGNORECASE),
    re.compile(r"\bworking tree is clean\b", re.IGNORECASE),
    re.compile(r"\bnow implement\b", re.IGNORECASE),
)


@dataclass(slots=True, frozen=True)
class PhaseWindow:
    phase: str
    phase_start_index: int
    phase_end_index: int
    message_indices: list[int]

    def phase_window_id(self, source_id: str) -> str:
        return stable_id(source_id, self.phase, self.phase_start_index, self.phase_end_index)


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _is_end_marker(text: str) -> bool:
    return _matches_any(text, END_MARKERS) and not _matches_any(text, NEGATED_END_MARKERS)


def _first_start(messages: list[TranscriptMessage]) -> int | None:
    for position, message in enumerate(messages):
        if _matches_any(message.text, START_MARKERS):
            return position
    return None


def _last_end_after(messages: list[TranscriptMessage], start_position: int) -> int | None:
    search_stop = len(messages)
    for position in range(start_position + 1, len(messages)):
        if _matches_any(messages[position].text, IMPLEMENTATION_START_MARKERS):
            search_stop = position
            break
    for position in range(search_stop - 1, start_position, -1):
        if _is_end_marker(messages[position].text):
            return position
    return None


def detect_design_phase(transcript: Transcript) -> PhaseWindow | None:
    start_position = _first_start(transcript.messages)
    if start_position is None:
        return None
    end_position = _last_end_after(transcript.messages, start_position)
    if end_position is None:
        return None
    phase_messages = transcript.messages[start_position : end_position + 1]
    if not phase_messages:
        return None
    return PhaseWindow(
        phase="design",
        phase_start_index=phase_messages[0].message_index,
        phase_end_index=phase_messages[-1].message_index,
        message_indices=[message.message_index for message in phase_messages],
    )


def slice_transcript_to_phase(transcript: Transcript, phase: PhaseWindow) -> Transcript:
    message_indices = set(phase.message_indices)
    return Transcript(
        session=transcript.session,
        messages=[message for message in transcript.messages if message.message_index in message_indices],
        issues=list(transcript.issues),
    )
