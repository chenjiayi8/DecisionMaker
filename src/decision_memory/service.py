from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from . import db
from .discovery import describe_session, discover_session_files
from .extract.claims import extract_claims
from .extract.llm import MemoryExtractor, OpenAIExtractor
from .extract.phases import PhaseWindow, detect_design_phase, slice_transcript_to_phase
from .ingest import parse_claude_session, parse_codex_session
from .ingest_logging import (
    append_jsonl_event,
    session_failure_event,
    transcript_issue_event,
)
from .models import ExtractedClaimBundle, QueryOption, Transcript, to_dict
from .resolve import resolve_options
from .rewrite import rewrite_query

ProgressCallback = Callable[[int, int], None]
WarningCallback = Callable[[str], None]


@dataclass(slots=True)
class ExtractionJob:
    path: Path
    transcript: Transcript
    phase: PhaseWindow
    phase_transcript: Transcript


@dataclass(slots=True)
class ExtractionSuccess:
    job: ExtractionJob
    bundle: ExtractedClaimBundle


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


def _validate_extraction_configuration(extractor: MemoryExtractor | None) -> None:
    if extractor is None:
        OpenAIExtractor.validate_env()


def _extract_job(
    job: ExtractionJob,
    extractor: MemoryExtractor | None,
    extractor_lock: Any,
) -> ExtractionSuccess:
    if extractor is not None:
        with extractor_lock:
            bundle = extract_claims(job.phase_transcript, extractor=extractor, phase_window=job.phase)
    else:
        bundle = extract_claims(job.phase_transcript, phase_window=job.phase)
    return ExtractionSuccess(job=job, bundle=bundle)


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
    _validate_extraction_configuration(extractor)
    db.initialize_database(db_path)
    totals = {"sources": 0, "claims": 0, "spans": 0, "issues": []}
    session_files = discover_session_files(claude_dir=claude_dir, codex_dir=codex_dir)
    total_sessions = len(session_files)
    completed_sessions = 0

    def record_progress() -> None:
        nonlocal completed_sessions
        completed_sessions += 1
        if progress_callback is not None:
            progress_callback(completed_sessions, total_sessions)

    def record_issue(issue: str) -> None:
        totals["issues"].append(issue)
        if warning_callback is not None:
            warning_callback(issue)

    worker_count = max(1, max_workers)
    pending_limit = worker_count * 2
    extractor_lock = Lock()
    with db.connect(db_path) as conn:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            pending_jobs: dict[Future[ExtractionSuccess], ExtractionJob] = {}

            def drain_pending_jobs() -> None:
                nonlocal pending_jobs
                for future in as_completed(pending_jobs):
                    job = pending_jobs[future]
                    try:
                        success = future.result()
                        counts = db.ingest_claim_bundle(
                            conn,
                            success.job.transcript.session,
                            success.bundle,
                            phase_window=success.job.phase,
                        )
                    except Exception as exc:
                        conn.rollback()
                        issue = f"ingest failed for {job.path}: {exc}"
                        record_issue(issue)
                        append_jsonl_event(
                            session_failure_event(
                                transcript=job.transcript,
                                phase=job.phase,
                                error=exc,
                            ),
                            log_path=log_path,
                        )
                    else:
                        totals["sources"] += counts["sources"]
                        totals["claims"] += counts["claims"]
                        totals["spans"] += counts["spans"]
                    finally:
                        record_progress()
                pending_jobs = {}

            for source_type, path in session_files:
                try:
                    transcript = _parse_session(source_type, path)
                    totals["issues"].extend(transcript.issues)
                    for issue in transcript.issues:
                        append_jsonl_event(
                            transcript_issue_event(transcript=transcript, issue=issue),
                            log_path=log_path,
                        )
                    phase = detect_design_phase(transcript)
                    if phase is None:
                        record_progress()
                        continue
                    if db.extraction_phase_exists_for_session(conn, transcript.session, phase):
                        record_progress()
                        continue
                    phase_transcript = slice_transcript_to_phase(transcript, phase)
                except Exception as exc:
                    record_issue(f"ingest failed for {path}: {exc}")
                    record_progress()
                    continue
                job = ExtractionJob(
                    path=path,
                    transcript=transcript,
                    phase=phase,
                    phase_transcript=phase_transcript,
                )
                pending_jobs[executor.submit(_extract_job, job, extractor, extractor_lock)] = job
                if len(pending_jobs) >= pending_limit:
                    drain_pending_jobs()

            if pending_jobs:
                drain_pending_jobs()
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


def _choice_label(recommendation: dict[str, Any]) -> str:
    choice = recommendation.get("choice")
    for item in recommendation.get("considered_options", []):
        if item.get("option_id") == choice:
            return str(item.get("label") or choice)
    return str(choice or "no option")


def _vetoed_labels(recommendation: dict[str, Any]) -> list[str]:
    return [
        str(item.get("label") or item.get("option_id"))
        for item in recommendation.get("considered_options", [])
        if item.get("vetoed")
    ]


def _build_choice_explanation(recommendation: dict[str, Any]) -> str:
    choice = recommendation.get("choice")
    if choice is None:
        return "No option has enough supporting decision memory evidence to recommend a choice."
    label = _choice_label(recommendation)
    reason = str(recommendation.get("reason") or "")
    vetoed = _vetoed_labels(recommendation)
    if reason == "supported_by_evidence_with_hard_override" and vetoed:
        veto_text = ", ".join(vetoed)
        return (
            f"Choose {label} because it has active supporting evidence and later user "
            f"evidence vetoed {veto_text}."
        )
    return f"Choose {label} because it has the strongest active supporting decision memory evidence."


def explain_choice(db_path: str, question: str, options: list[QueryOption]) -> dict[str, Any]:
    result = delegate_query(db_path, question, options)
    recommendation = result["recommendation"]
    return {
        "choice": recommendation["choice"],
        "confidence": recommendation["confidence"],
        "reason": recommendation["reason"],
        "explanation": _build_choice_explanation(recommendation),
        "evidence_references": recommendation["evidence_references"],
        "evidence_total": recommendation["evidence_total"],
        "evidence_truncated": recommendation["evidence_truncated"],
    }
