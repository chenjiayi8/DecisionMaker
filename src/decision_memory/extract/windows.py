from __future__ import annotations

from dataclasses import dataclass

from decision_memory.models import Transcript, TranscriptMessage

from .artifacts import is_operational_artifact


@dataclass(slots=True)
class DialogueWindow:
    window_id: str
    messages: list[TranscriptMessage]

    def prompt_text(self) -> str:
        lines: list[str] = []
        for message in self.messages:
            lines.append(f"[{message.message_index}] {message.speaker}: {message.text}")
        return "\n".join(lines)


def _usable_messages(transcript: Transcript) -> list[TranscriptMessage]:
    return [message for message in transcript.messages if not is_operational_artifact(message.text)]


def build_dialogue_windows(transcript: Transcript) -> list[DialogueWindow]:
    usable = _usable_messages(transcript)
    windows: list[DialogueWindow] = []
    seen: set[tuple[int, ...]] = set()
    for position, message in enumerate(usable):
        if message.speaker != "assistant":
            continue
        window_messages: list[TranscriptMessage] = []
        if position > 0 and usable[position - 1].speaker == "user":
            window_messages.append(usable[position - 1])
        window_messages.append(message)
        if position + 1 < len(usable) and usable[position + 1].speaker == "user":
            window_messages.append(usable[position + 1])
        if len(window_messages) < 2:
            continue
        key = tuple(item.message_index for item in window_messages)
        if key in seen:
            continue
        seen.add(key)
        windows.append(DialogueWindow(window_id="-".join(str(index) for index in key), messages=window_messages))
    return windows
