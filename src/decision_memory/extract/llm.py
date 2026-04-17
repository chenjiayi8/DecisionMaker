from __future__ import annotations

import os
from typing import Annotated, Literal, Protocol

from openai import OpenAI
from pydantic import BaseModel, Field, field_validator

from decision_memory.db import ValidationError
from decision_memory.extract.artifacts import redact_sensitive_text
from decision_memory.extract.windows import DialogueWindow

MemoryType = Literal[
    "decision", "preference", "constraint", "refusal", "alternative", "process_pattern", "noise"
]
UserStance = Literal["accepted", "refused", "revised", "unrelated", "unclear"]
EvidenceMessageIndex = Annotated[int, Field(ge=0)]

DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"

EXTRACTION_INSTRUCTIONS = """You extract durable decision memory from agent/user dialogue.
Return structured candidates only. Do not store tool-use approvals, shell output,
test logs, subagent status, or bare confirmations as memory. A bare confirmation
such as yes/that works can only support the previous assistant proposal. If the
user refuses a proposal, capture what was refused, why it was refused when stated,
and what alternative the user suggested when stated. Every candidate must include
the absolute message indices shown in square brackets, not local ordinal positions,
that directly support it and a confidence from 0.0 to 1.0.
"""


class ExtractedMemory(BaseModel):
    memory_type: MemoryType
    statement: str
    proposal_summary: str | None = None
    user_stance: UserStance
    refusal_reason: str | None = None
    user_suggested_alternative: str | None = None
    evidence_message_indices: list[EvidenceMessageIndex] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    noise_reason: str | None = None

    @field_validator("statement")
    @classmethod
    def _validate_statement(cls, statement: str) -> str:
        statement = statement.strip()
        if not statement:
            raise ValueError("statement must not be blank")
        return statement


class ExtractedMemoryBatch(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)


class MemoryExtractor(Protocol):
    def extract_window(self, window: DialogueWindow) -> ExtractedMemoryBatch: ...


def _env_config() -> tuple[str, str, str]:
    api_key = os.environ.get("OPENAI_KEY", "").strip()
    if not api_key:
        raise ValidationError(
            "OPENAI_KEY is required for LLM memory extraction. "
            "Run: decision-memory setup-local or edit ~/.local/share/decision-memory/.env"
        )
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL
    model = os.environ.get("OPENAI_MODEL", "")
    return api_key, base_url, model.strip() if model and model.strip() else DEFAULT_MODEL


def _dedupe_indices(indices: list[int]) -> list[int]:
    deduped: list[int] = []
    seen: set[int] = set()
    for index in indices:
        if index in seen:
            continue
        deduped.append(index)
        seen.add(index)
    return deduped


def _normalize_evidence_indices(
    memory: ExtractedMemory,
    window: DialogueWindow,
) -> list[int] | None:
    evidence_indices = list(memory.evidence_message_indices)
    window_indices = {message.message_index for message in window.messages}
    if all(index in window_indices for index in evidence_indices):
        return _dedupe_indices(evidence_indices)

    window_length = len(window.messages)
    if all(1 <= index <= window_length for index in evidence_indices):
        return _dedupe_indices(
            [window.messages[index - 1].message_index for index in evidence_indices]
        )

    if all(0 <= index < window_length for index in evidence_indices):
        return _dedupe_indices(
            [window.messages[index].message_index for index in evidence_indices]
        )

    return None


class OpenAIExtractor:
    def __init__(self, *, client: OpenAI, model: str = DEFAULT_MODEL) -> None:
        self.client = client
        self.model = model

    @classmethod
    def validate_env(cls) -> None:
        _env_config()

    @classmethod
    def from_env(cls) -> "OpenAIExtractor":
        api_key, base_url, model = _env_config()
        return cls(
            client=OpenAI(api_key=api_key, base_url=base_url),
            model=model,
        )

    def extract_window(self, window: DialogueWindow) -> ExtractedMemoryBatch:
        try:
            response = self.client.responses.parse(
                model=self.model,
                instructions=EXTRACTION_INSTRUCTIONS,
                input=redact_sensitive_text(window.prompt_text()),
                text_format=ExtractedMemoryBatch,
                store=False,
            )
        except Exception as exc:
            raise ValidationError(f"OpenAI memory extraction failed: {exc}") from exc
        parsed = response.output_parsed
        if parsed is None:
            raise ValidationError("OpenAI memory extraction returned no structured output")

        memories: list[ExtractedMemory] = []
        for memory in parsed.memories:
            evidence_indices = _normalize_evidence_indices(memory, window)
            if evidence_indices is None:
                continue
            memories.append(
                memory.model_copy(
                    update={"evidence_message_indices": evidence_indices},
                )
            )
        return ExtractedMemoryBatch(memories=memories)
