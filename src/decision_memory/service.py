from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import db
from .discovery import describe_session, discover_session_files
from .extract.claims import extract_claims
from .extract.llm import MemoryExtractor, OpenAIExtractor
from .extract.phases import detect_design_phase, slice_transcript_to_phase
from .ingest import parse_claude_session, parse_codex_session
from .ingest_logging import append_jsonl_event, session_failure_event
from .models import QueryOption, to_dict
from .resolve import resolve_options
from .rewrite import rewrite_query

ProgressCallback = Callable[[int, int], None]
WarningCallback = Callable[[str], None]


def current_branch() -> str | None:
    try:
        result = subprocess.run(["git", "branch", "--show-current"], check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def assert_not_on_main(branch: str | None = None) -> None:
    branch_name = branch if branch is not None else current_branch()
    if branch_name == "main":
        raise db.ValidationError("implementation is blocked on main")


def discover_sessions(*, claude_dir: str | None = None, codex_dir: str | None = None) -> list[dict[str, Any]]:
    sessions: list[dict[str, Any]] = []
    for source_type, path in discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir):
        session = describe_session(path, source_type)
        sessions.append({
            "source_type": session.source_type,
            "session_id": session.session_id,
            "session_file": session.session_file,
            "cwd": session.cwd,
            "project_name": session.identity.project_name,
            "project_identity_method": session.identity.project_identity_method,
        })
    return sessions


def _parse_session(source_type: str, path: Path):
    if source_type == "claude":
        return parse_claude_session(path)
    if source_type == "codex":
        return parse_codex_session(path)
    raise db.ValidationError(f"unsupported source_type {source_type}")


def ingest_sessions(
    db_path: str,
    *,
    claude_dir: str | None = None,
    codex_dir: str | None = None,
    extractor: MemoryExtractor | None = None,
    progress_callback: ProgressCallback | None = None,
    warning_callback: WarningCallback | None = None,
    log_path: str | Path | None = None,
    max_workers: int = 5,
) -> dict[str, Any]:
    if extractor is None and not os.environ.get("OPENAI_KEY", "").strip():
        OpenAIExtractor.from_env()
    db.initialize_database(db_path)
    totals = {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    session_files = discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir)
    total_sessions = len(session_files)
    with db.connect(db_path) as conn:
        for index, (source_type, path) in enumerate(session_files, start=1):
            try:
                transcript = _parse_session(source_type, path)
                totals["issues"].extend(transcript.issues)
                phase = detect_design_phase(transcript)
                if phase is None:
                    continue
                if db.extraction_phase_exists_for_session(conn, transcript.session, phase):
                    continue
                phase_transcript = slice_transcript_to_phase(transcript, phase)
                try:
                    bundle = extract_claims(phase_transcript, extractor=extractor, phase_window=phase)
                    counts = db.ingest_claim_bundle(conn, transcript.session, bundle, phase_window=phase)
                except Exception as exc:
                    issue = f"ingest failed for {path}: {exc}"
                    totals["issues"].append(issue)
                    append_jsonl_event(
                        session_failure_event(transcript=transcript, phase=phase, error=exc),
                        log_path=log_path,
                    )
                    if warning_callback is not None:
                        warning_callback(issue)
                    continue
                totals["sources"] += counts["sources"]
                totals["claims"] += counts["claims"]
                totals["spans"] += counts["spans"]
            finally:
                if progress_callback is not None:
                    progress_callback(index, total_sessions)
    return totals


def parse_options_json(options_json: str) -> list[QueryOption]:
    try:
        raw_options = json.loads(options_json)
    except json.JSONDecodeError as exc:
        raise db.ValidationError(f"options-json is not valid JSON: {exc.msg}") from exc
    if not isinstance(raw_options, list) or not raw_options:
        raise db.ValidationError("options-json must be a non-empty list")
    options: list[QueryOption] = []
    for item in raw_options:
        if not isinstance(item, dict):
            raise db.ValidationError("each option must be an object")
        option_id = item.get("option_id")
        label = item.get("label")
        features = item.get("features", [])
        if not option_id or not label or not isinstance(features, list):
            raise db.ValidationError("each option requires option_id, label, and list features")
        options.append(QueryOption(option_id=option_id, label=label, features=[str(feature) for feature in features]))
    return options


def search_claims(
    db_path: str,
    query: str,
    limit: int = 20,
    project: str | None = None,
) -> dict[str, Any]:
    with db.connect(db_path) as conn:
        return {"claims": db.search_claims(conn, query, limit, project=project)}


def inspect_claim(db_path: str, claim_id: str) -> dict[str, Any]:
    with db.connect(db_path) as conn:
        return db.inspect_claim(conn, claim_id)


def delegate_query(db_path: str, question: str, options: list[QueryOption]) -> dict[str, Any]:
    if not question.strip():
        raise db.ValidationError("question must not be empty")
    rewrite = rewrite_query(question, options)
    with db.connect(db_path) as conn:
        candidate_claims = db.fetch_claims_for_resolution(conn)
    recommendation = resolve_options(rewrite, options, candidate_claims)
    return {"rewrite": to_dict(rewrite), "recommendation": to_dict(recommendation)}


def explain_choice(db_path: str, question: str, options: list[QueryOption]) -> dict[str, Any]:
    result = delegate_query(db_path, question, options)
    recommendation = result["recommendation"]
    return {
        "choice": recommendation["choice"],
        "confidence": recommendation["confidence"],
        "reason": recommendation["reason"],
        "evidence_references": recommendation["evidence_references"],
    }
