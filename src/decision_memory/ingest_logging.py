from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .extract.phases import PhaseWindow
from .models import Transcript


def default_ingest_log_path() -> Path:
    return config.app_dir() / "logs" / "ingest.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def transcript_issue_event(
    *,
    transcript: Transcript,
    issue: str,
) -> dict[str, Any]:
    return {
        "timestamp": _utc_now(),
        "level": "warning",
        "event": "ingest_transcript_issue",
        "source_type": transcript.session.source_type,
        "session_file": transcript.session.session_file,
        "session_id": transcript.session.session_id,
        "project_name": transcript.session.identity.project_name,
        "issue": issue,
    }


def session_failure_event(
    *,
    transcript: Transcript,
    phase: PhaseWindow | None,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "timestamp": _utc_now(),
        "level": "warning",
        "event": "ingest_session_failed",
        "source_type": transcript.session.source_type,
        "session_file": transcript.session.session_file,
        "session_id": transcript.session.session_id,
        "project_name": transcript.session.identity.project_name,
        "phase": phase.phase if phase is not None else None,
        "phase_start_index": phase.phase_start_index if phase is not None else None,
        "phase_end_index": phase.phase_end_index if phase is not None else None,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }


def append_jsonl_event(event: dict[str, Any], log_path: str | Path | None = None) -> None:
    path = Path(log_path) if log_path is not None else default_ingest_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
    except OSError:
        return
