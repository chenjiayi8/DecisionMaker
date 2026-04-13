from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any


@dataclass(slots=True)
class ProjectIdentity:
    project_name: str
    project_path: str
    git_root: str | None
    git_branch: str | None
    git_remote: str | None
    project_identity_method: str


@dataclass(slots=True)
class SessionRecord:
    source_type: str
    session_id: str
    session_file: str
    cwd: str
    identity: ProjectIdentity
    started_at: str | None
    ended_at: str | None


@dataclass(slots=True)
class TranscriptMessage:
    speaker: str
    text: str
    message_index: int
    timestamp: str | None = None
    raw_type: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Transcript:
    session: SessionRecord
    messages: list[TranscriptMessage]
    issues: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceSpan:
    span_id: str
    source_id: str
    speaker: str
    message_index: int
    text: str
    timestamp: str | None
    raw_offsets_json: str | None = None


@dataclass(slots=True)
class EvidenceFrame:
    speaker: str
    text: str
    authority: str
    message_index: int
    timestamp: str | None
    claim_type: str


@dataclass(slots=True)
class ExtractedClaim:
    claim_id: str
    claim_type: str
    subject: str
    predicate: str
    object: str
    normalized_statement: str
    rationale_summary: str
    status: str
    confidence: float
    created_at: str | None
    last_supported_at: str | None
    extractor_metadata_json: str


@dataclass(slots=True)
class ExtractedClaimBundle:
    claims: list[ExtractedClaim]
    spans: list[EvidenceSpan]
    claim_evidence: dict[str, list[str]]


@dataclass(slots=True)
class QueryOption:
    option_id: str
    label: str
    features: list[str]


@dataclass(slots=True)
class QueryRewrite:
    question: str
    explicit_terms: list[str]
    inferred_terms: list[str]


@dataclass(slots=True)
class Recommendation:
    choice: str | None
    confidence: float
    reason: str
    evidence_references: list[dict[str, str]]
    considered_options: list[dict[str, Any]]


def stable_id(*parts: object) -> str:
    payload = "||".join(str(part) for part in parts)
    return sha256(payload.encode("utf-8")).hexdigest()[:16]


def to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value


def metadata_json(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, sort_keys=True)
