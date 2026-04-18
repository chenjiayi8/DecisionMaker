from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from . import db
from .discovery import (
    describe_session,
    detect_source_type_from_rows,
    discover_session_files,
    iter_jsonl,
    iter_jsonl_content,
)
from .extract.claims import extract_claims
from .extract.llm import MemoryExtractor, OpenAIExtractor
from .extract.phases import PhaseWindow, detect_design_phase, slice_transcript_to_phase
from .ingest import (
    parse_claude_session,
    parse_claude_session_content,
    parse_codex_session,
    parse_codex_session_content,
)
from .ingest.base import inline_session_file
from .ingest_logging import (
    append_jsonl_event,
    default_ingest_log_path,
    session_failure_event,
    transcript_issue_event,
)
from .models import ExtractedClaimBundle, QueryOption, Transcript, to_dict
from .resolve import resolve_options
from .rewrite import rewrite_query

ProgressCallback = Callable[[int, int], None]
WarningCallback = Callable[[str], None]
SUPPORTED_SOURCE_TYPES = {"claude", "codex"}


@dataclass(slots=True)
class ExtractionJob:
    path: Path
    transcript: Transcript
    phase: PhaseWindow
    phase_transcript: Transcript
    session_file_hash: str | None = None
    source_scoped_claim_ids: bool = False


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


def _validate_source_type(source_type: str | None) -> str | None:
    if source_type is None:
        return None
    if source_type not in SUPPORTED_SOURCE_TYPES:
        raise db.ValidationError(f"unsupported source_type {source_type}")
    return source_type


def _compact_ingest_result(
    result: dict[str, Any],
    *,
    include_issues: bool = False,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    payload = dict(result)
    issues = list(payload.pop("issues", []))
    payload["issue_count"] = len(issues)
    payload["issues_omitted"] = 0 if include_issues else len(issues)
    payload["log_path"] = str(Path(log_path) if log_path is not None else default_ingest_log_path())
    if include_issues:
        payload["issues"] = issues
    return payload


def _parse_single_session_input(
    *,
    filepath: str | None,
    content: str | None,
    source_type: str | None,
) -> tuple[Transcript, str]:
    has_filepath = filepath is not None and filepath != ""
    has_content = content is not None and content != ""
    if has_filepath == has_content:
        raise db.ValidationError("exactly one of filepath or content is required")

    explicit_source_type = _validate_source_type(source_type)
    if has_filepath:
        path = Path(str(filepath)).expanduser()
        if not path.exists() or not path.is_file():
            raise db.ValidationError(f"session filepath does not exist or is not a file: {path}")
        rows = list(iter_jsonl(path))
        resolved_source_type = explicit_source_type or detect_source_type_from_rows(rows)
        try:
            transcript = _parse_session(resolved_source_type, path)
        except ValueError as exc:
            raise db.ValidationError(str(exc)) from exc
        return transcript, db.session_file_hash(path)

    assert content is not None
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    rows = list(iter_jsonl_content(content))
    resolved_source_type = explicit_source_type or detect_source_type_from_rows(rows)
    session_file = inline_session_file(resolved_source_type, content_hash)
    try:
        if resolved_source_type == "claude":
            return parse_claude_session_content(content, session_file=session_file), content_hash
        if resolved_source_type == "codex":
            return parse_codex_session_content(content, session_file=session_file), content_hash
    except ValueError as exc:
        raise db.ValidationError(str(exc)) from exc
    raise db.ValidationError(f"unsupported source_type {resolved_source_type}")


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
            bundle = extract_claims(
                job.phase_transcript,
                extractor=extractor,
                phase_window=job.phase,
                session_file_hash_override=job.session_file_hash,
                source_scoped_claim_ids=job.source_scoped_claim_ids,
            )
    else:
        bundle = extract_claims(
            job.phase_transcript,
            phase_window=job.phase,
            session_file_hash_override=job.session_file_hash,
            source_scoped_claim_ids=job.source_scoped_claim_ids,
        )
    return ExtractionSuccess(job=job, bundle=bundle)


def _ingest_transcript_phase(
    conn,
    *,
    transcript: Transcript,
    session_file_hash: str | None = None,
    extractor: MemoryExtractor | None = None,
    log_path: str | Path | None = None,
    warning_callback: WarningCallback | None = None,
) -> dict[str, Any]:
    totals: dict[str, Any] = {"sources": 0, "claims": 0, "spans": 0, "issues": []}

    def record_issue(issue: str) -> None:
        totals["issues"].append(issue)
        if warning_callback is not None:
            warning_callback(issue)

    totals["issues"].extend(transcript.issues)
    for issue in transcript.issues:
        append_jsonl_event(
            transcript_issue_event(transcript=transcript, issue=issue),
            log_path=log_path,
        )

    phase = detect_design_phase(transcript)
    if phase is None:
        totals.update({
            "source_type": transcript.session.source_type,
            "session_id": transcript.session.session_id,
            "session_file": transcript.session.session_file,
            "phase": None,
            "skipped": False,
        })
        return totals

    source_id = db.source_id_for_session(transcript.session, session_file_hash)
    if db.extraction_phase_exists(conn, source_id, phase):
        totals.update({
            "source_type": transcript.session.source_type,
            "session_id": transcript.session.session_id,
            "session_file": transcript.session.session_file,
            "phase": phase.phase,
            "skipped": True,
        })
        return totals

    phase_transcript = slice_transcript_to_phase(transcript, phase)
    job = ExtractionJob(
        path=Path(transcript.session.session_file),
        transcript=transcript,
        phase=phase,
        phase_transcript=phase_transcript,
        session_file_hash=session_file_hash,
        source_scoped_claim_ids=True,
    )
    try:
        success = _extract_job(job, extractor, Lock())
        counts = db.ingest_claim_bundle(
            conn,
            success.job.transcript.session,
            success.bundle,
            phase_window=success.job.phase,
            session_file_hash=session_file_hash,
        )
    except Exception as exc:
        conn.rollback()
        issue = f"ingest failed for {transcript.session.session_file}: {exc}"
        record_issue(issue)
        append_jsonl_event(
            session_failure_event(
                transcript=transcript,
                phase=phase,
                error=exc,
            ),
            log_path=log_path,
        )
    else:
        totals["sources"] += counts["sources"]
        totals["claims"] += counts["claims"]
        totals["spans"] += counts["spans"]

    totals.update({
        "source_type": transcript.session.source_type,
        "session_id": transcript.session.session_id,
        "session_file": transcript.session.session_file,
        "phase": phase.phase,
        "skipped": False,
    })
    return totals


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


def ingest_single_session(
    db_path: str,
    *,
    filepath: str | None = None,
    content: str | None = None,
    source_type: str | None = None,
    extractor: MemoryExtractor | None = None,
    warning_callback: WarningCallback | None = None,
    log_path: str | Path | None = None,
    include_issues: bool = False,
) -> dict[str, Any]:
    _validate_extraction_configuration(extractor)
    db.initialize_database(db_path)
    transcript, session_file_hash = _parse_single_session_input(
        filepath=filepath,
        content=content,
        source_type=source_type,
    )
    with db.connect(db_path) as conn:
        result = _ingest_transcript_phase(
            conn,
            transcript=transcript,
            session_file_hash=session_file_hash,
            extractor=extractor,
            warning_callback=warning_callback,
            log_path=log_path,
        )
    return _compact_ingest_result(
        result,
        include_issues=include_issues,
        log_path=log_path,
    )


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
