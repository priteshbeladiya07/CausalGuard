"""Background jobs.

A run can take from a fraction of a second (one lab scenario) to a minute or
more (a 50-seed benchmark), so every run goes through the same small queue:

1. the API validates the request, inserts a ``jobs`` row and returns its id;
2. a worker thread runs the engine, writing progress to the row as it goes;
3. the browser polls ``/api/jobs/<id>`` and, on success, opens the saved run.

Progress lives in the database rather than in memory, so it does not matter
which worker process answers a poll.
"""
from __future__ import annotations

import json
import secrets
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .db import connection, dumps, utcnow
from .engine.benchmark import STAGES as BENCHMARK_STAGES, run_benchmark
from .engine.pipeline import ContractError
from .engine.real_logs import STAGES as REAL_LOG_STAGES, ParsedLog, run_real_log
from .engine.sensitivity import STAGES as SENSITIVITY_STAGES, run_sensitivity
from .engine.simulation import STAGES as SIMULATION_STAGES, run_simulation

KINDS = ("simulation", "benchmark", "sensitivity", "real_log")
ACTIVE = ("queued", "running")

STAGES = {
    "simulation": SIMULATION_STAGES,
    "benchmark": BENCHMARK_STAGES,
    "sensitivity": SENSITIVITY_STAGES,
    "real_log": REAL_LOG_STAGES,
}


class JobCancelled(Exception):
    pass


class JobContext:
    """What a running job uses to report progress and notice a cancel request."""

    def __init__(self, db_path: str, job_id: str):
        self.db_path = db_path
        self.job_id = job_id
        self._last_write = 0.0
        self._last_stage = None
        self._last_check = 0.0
        self._cancelled = False

    def progress(self, stage: str, fraction: float, message: str = "") -> None:
        now = time.monotonic()
        if stage == self._last_stage and now - self._last_write < 0.25 and fraction < 1.0:
            return
        self._last_write, self._last_stage = now, stage
        with connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET progress = ?, stage = ?, message = ?, heartbeat_at = ? WHERE id = ?",
                (max(0.0, min(1.0, float(fraction))), stage, message, utcnow(), self.job_id))

    def should_stop(self) -> bool:
        if self._cancelled:
            return True
        now = time.monotonic()
        if now - self._last_check < 0.5:
            return False
        self._last_check = now
        with connection(self.db_path) as conn:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (self.job_id,)).fetchone()
        self._cancelled = bool(row and row["cancel_requested"])
        return self._cancelled

    def should_stop_now(self) -> bool:
        """Check for a cancel request immediately, ignoring the polling interval."""
        self._last_check = 0.0
        return self.should_stop()


def execute(kind: str, config: dict, extra: dict, data_dir: str, ctx: JobContext) -> dict:
    """Run the engine for one job and return its result."""
    if kind == "simulation":
        return run_simulation(config, ctx.progress, ctx.should_stop)
    if kind == "benchmark":
        return run_benchmark(config, ctx.progress, ctx.should_stop)
    if kind == "sensitivity":
        return run_sensitivity(config, ctx.progress, ctx.should_stop)
    if kind == "real_log":
        logged = ParsedLog.load(Path(data_dir) / extra["logged_storage"])
        reference = (ParsedLog.load(Path(data_dir) / extra["reference_storage"])
                     if extra.get("reference_storage") else None)
        return run_real_log(config, logged, reference, labels=extra.get("labels"), progress=ctx.progress,
                            should_stop=ctx.should_stop)
    raise ValueError(f"Unknown job kind: {kind}")


def new_slug() -> str:
    return secrets.token_urlsafe(8)


def save_run(conn, *, kind: str, title: str, config: dict, result: dict, user_id: Optional[int],
             owner_session: Optional[str]) -> str:
    now = utcnow()
    for _ in range(5):
        slug = new_slug()
        if conn.execute("SELECT 1 FROM runs WHERE slug = ?", (slug,)).fetchone() is None:
            break
    conn.execute(
        """INSERT INTO runs (slug, user_id, owner_session, kind, title, config_json, summary_json,
                             result_json, elapsed_ms, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (slug, user_id, None if user_id else owner_session, kind, title, dumps(config),
         dumps(result.get("summary", {})), dumps(result), result.get("elapsed_ms"), now, now))
    return slug


class JobRunner:
    def __init__(self, *, db_path: str, data_dir: str, workers: int, inline: bool = False):
        self.db_path = db_path
        self.data_dir = data_dir
        self.inline = inline
        self._executor = None if inline else ThreadPoolExecutor(max_workers=max(1, workers),
                                                                thread_name_prefix="causalguard-job")

    def submit(self, *, kind: str, config: dict, title: str, user_id: Optional[int],
               owner_session: Optional[str], extra: Optional[dict] = None) -> str:
        job_id = secrets.token_urlsafe(12)
        now = utcnow()
        with connection(self.db_path) as conn:
            conn.execute(
                """INSERT INTO jobs (id, user_id, owner_session, kind, title, config_json, status, stage,
                                     message, created_at, heartbeat_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, 'Waiting for a free worker', ?, ?)""",
                (job_id, user_id, None if user_id else owner_session, kind, title, dumps(config),
                 STAGES[kind][0][0], now, now))
        args = (job_id, kind, config, title, user_id, owner_session, extra or {})
        if self.inline:
            self._run(*args)
        else:
            self._executor.submit(self._run, *args)
        return job_id

    def _run(self, job_id, kind, config, title, user_id, owner_session, extra) -> None:
        ctx = JobContext(self.db_path, job_id)
        try:
            with connection(self.db_path) as conn:
                row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    return
                if row["cancel_requested"]:
                    raise JobCancelled()
                conn.execute("UPDATE jobs SET status = 'running', started_at = ?, heartbeat_at = ?, "
                             "message = 'Starting' WHERE id = ?", (utcnow(), utcnow(), job_id))
            try:
                result = execute(kind, config, extra, self.data_dir, ctx)
            except Exception:
                if ctx.should_stop_now():
                    raise JobCancelled()
                raise
            if ctx.should_stop_now():
                raise JobCancelled()
            with connection(self.db_path) as conn:
                slug = save_run(conn, kind=kind, title=title, config=config, result=result,
                                user_id=user_id, owner_session=owner_session)
                conn.execute("UPDATE jobs SET status = 'succeeded', progress = 1, message = 'Done', "
                             "run_slug = ?, finished_at = ?, heartbeat_at = ? WHERE id = ?",
                             (slug, utcnow(), utcnow(), job_id))
        except JobCancelled:
            self._finish(job_id, "cancelled", "Cancelled")
        except ContractError as exc:
            self._finish(job_id, "failed", str(exc))
        except Exception as exc:  # noqa: BLE001 - a job must never take the worker down
            traceback.print_exc()
            self._finish(job_id, "failed", f"The run stopped with an unexpected error ({exc.__class__.__name__}).")

    def _finish(self, job_id: str, status: str, message: str) -> None:
        with connection(self.db_path) as conn:
            conn.execute("UPDATE jobs SET status = ?, error = ?, message = ?, finished_at = ? WHERE id = ?",
                         (status, message if status == "failed" else None, message, utcnow(), job_id))

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)


INTERRUPTED = "The server stopped while this run was in progress. Start it again."


def fail_interrupted_jobs(db_path: str, stale_seconds: Optional[int] = None) -> int:
    """Fail jobs whose worker went away.

    At start-up (``stale_seconds=None``) every unfinished job is failed: the queue
    lives inside the server process, so nothing can have survived a restart. While
    the server is up, a running job that has not reported for ``stale_seconds`` is
    treated the same way.
    """
    query = ("UPDATE jobs SET status = 'failed', error = ?, message = 'Interrupted', finished_at = ? "
             "WHERE status IN ('queued', 'running')")
    args = [INTERRUPTED, utcnow()]
    if stale_seconds is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=stale_seconds)
        query = query.replace("IN ('queued', 'running')", "= 'running'") + " AND COALESCE(heartbeat_at, created_at) < ?"
        args.append(cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"))
    with connection(db_path) as conn:
        return conn.execute(query, args).rowcount


def job_payload(row) -> dict:
    stages = [{"key": key, "label": label} for key, label in STAGES.get(row["kind"], [])]
    return {
        "id": row["id"],
        "kind": row["kind"],
        "title": row["title"],
        "status": row["status"],
        "progress": row["progress"],
        "stage": row["stage"],
        "message": row["message"],
        "error": row["error"],
        "run_slug": row["run_slug"],
        "stages": stages,
        "created_at": row["created_at"],
        "finished_at": row["finished_at"],
        "config": json.loads(row["config_json"]),
    }
