"""Keep a record of every forecast, so it can be scored once the question resolves.

One JSON object per line, one file per UTC day, in FORECAST_LOG_DIR
(default: forecast_logs/). Set FORECAST_LOG_DIR=off to turn logging off.

A record holds the question as the bot saw it, the research text, every run's
answer and the submitted value. Together with the resolution, that is enough to
score the forecast again, try other ways of combining the runs, and replay the
question later with another model on the same (pre-resolution) research.

Writing a record must never stop a forecast: every error is logged and swallowed.

Tournament rule reminder: a person may not look at the bot's output on questions
that are still open and then change the bot. Read these records only for
questions that have resolved (scripts/score_forecasts.py does that).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import ForecastResult, Question

log = logging.getLogger("forecaster.records")

RECORD_VERSION = 1
MAX_RESEARCH_CHARS = 30_000


def log_dir() -> Path | None:
    value = os.environ.get("FORECAST_LOG_DIR", "forecast_logs").strip()
    if not value or value.lower() in ("off", "none", "0", "false"):
        return None
    return Path(value)


def _jsonable(value):
    """Percentile dicts have int keys; JSON wants strings. Keep everything else."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def build_record(q: Question, research: str, result: ForecastResult, *,
                 post_id: int | None = None, url: str = "", close_time: str = "",
                 scheduled_resolution_time: str = "", model: str = "", runs: int = 0,
                 rounds: int = 0, llm_calls: int | None = None, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    question = asdict(q)
    return {
        "version": RECORD_VERSION,
        "logged_at": now.isoformat(timespec="seconds"),
        "git_sha": os.environ.get("GITHUB_SHA", ""),
        "post_id": post_id,
        "question_id": q.id,
        "url": url,
        "close_time": close_time,
        "scheduled_resolution_time": scheduled_resolution_time,
        "question": _jsonable(question),
        "research": (research or "")[:MAX_RESEARCH_CHARS],
        "research_truncated": len(research or "") > MAX_RESEARCH_CHARS,
        "model": model,
        "runs": runs,
        "rounds": rounds,
        "llm_calls": llm_calls,
        "run_values": _jsonable(list(result.draft_values)),
        "final": _jsonable(result.value),
    }


def write_record(record: dict, directory: Path | None = None) -> Path | None:
    """Append one record. Returns the file written, or None if logging is off or failed."""
    try:
        directory = directory if directory is not None else log_dir()
        if directory is None:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        day = record.get("logged_at", "")[:10] or datetime.now(timezone.utc).date().isoformat()
        path = directory / f"{day}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return path
    except Exception as e:  # never let bookkeeping break a forecast
        log.warning("could not write forecast record: %s", e)
        return None


def read_records(directory: Path) -> list[dict]:
    """Every record in a directory of .jsonl files, oldest file first. Bad lines are skipped."""
    records: list[dict] = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping a bad line in %s", path)
    return records
