"""SQLite persistence layer for job deduplication, daily quota tracking, Q&A logs, and error tracking."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


IST = ZoneInfo("Asia/Kolkata")


def current_ist_date(tz_name: str = "Asia/Kolkata") -> str:
    """Return current YYYY-MM-DD string in the configured timezone."""
    return datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d")


def current_ist_timestamp(tz_name: str = "Asia/Kolkata") -> str:
    """Return current ISO-8601 timestamp string in the configured timezone."""
    return datetime.now(ZoneInfo(tz_name)).isoformat(timespec="seconds")


class JobDatabase:
    """Manages SQLite persistence in data/jobs.db."""

    def __init__(self, db_path: str | Path = "data/jobs.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT UNIQUE NOT NULL,
                    title TEXT,
                    company TEXT,
                    location TEXT,
                    url TEXT,
                    apply_type TEXT DEFAULT 'unknown',
                    status TEXT NOT NULL,
                    match_score INTEGER,
                    reason TEXT,
                    jd_snippet TEXT,
                    applied_date TEXT,
                    applied_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_status_date
                    ON jobs (status, applied_date);

                CREATE TABLE IF NOT EXISTS screening_qa (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    job_title TEXT,
                    company TEXT,
                    question TEXT NOT NULL,
                    answer_text TEXT,
                    confidence TEXT NOT NULL,
                    missing_fact_note TEXT DEFAULT '',
                    submitted INTEGER NOT NULL DEFAULT 0,
                    logged_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_qa_date_conf
                    ON screening_qa (logged_date, confidence);

                CREATE TABLE IF NOT EXISTS worker_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS error_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    component TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    context TEXT DEFAULT '',
                    logged_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def is_job_seen(
        self,
        job_id: str,
        ignore_statuses: tuple[str, ...] = ("dry_run",),
    ) -> bool:
        """Check whether a job_id has already been handled in a non-ignored status."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return False
        return row["status"] not in ignore_statuses

    def record_job(
        self,
        job_id: str,
        title: str,
        company: str,
        url: str,
        status: str,
        location: str = "",
        apply_type: str = "unknown",
        match_score: int | None = None,
        reason: str = "",
        jd_snippet: str = "",
        tz_name: str = "Asia/Kolkata",
    ) -> None:
        """Insert or update a job record."""
        now_ts = current_ist_timestamp(tz_name)
        today_str = current_ist_date(tz_name)
        applied_date = today_str
        applied_at = now_ts if status == "applied" else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, title, company, location, url, apply_type, status,
                    match_score, reason, jd_snippet, applied_date, applied_at,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    title = excluded.title,
                    company = excluded.company,
                    location = excluded.location,
                    url = excluded.url,
                    apply_type = excluded.apply_type,
                    status = excluded.status,
                    match_score = excluded.match_score,
                    reason = excluded.reason,
                    jd_snippet = excluded.jd_snippet,
                    applied_date = excluded.applied_date,
                    applied_at = COALESCE(excluded.applied_at, jobs.applied_at),
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    title,
                    company,
                    location,
                    url,
                    apply_type,
                    status,
                    match_score,
                    reason,
                    jd_snippet[:1000],
                    applied_date,
                    applied_at,
                    now_ts,
                    now_ts,
                ),
            )
            conn.commit()

    def get_today_applied_count(self, tz_name: str = "Asia/Kolkata") -> int:
        """Count live applications submitted today (IST)."""
        today_str = current_ist_date(tz_name)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'applied' AND applied_date = ?",
                (today_str,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def can_apply_today(
        self,
        daily_cap: int | None,
        tz_name: str = "Asia/Kolkata",
    ) -> tuple[bool, int]:
        """Return (can_apply, applied_count_today) enforcing daily_cap when set."""
        applied_today = self.get_today_applied_count(tz_name)
        if daily_cap is None or daily_cap <= 0:
            return True, applied_today
        return applied_today < daily_cap, applied_today

    def log_screening_qa(
        self,
        job_id: str,
        job_title: str,
        company: str,
        question: str,
        answer_text: str,
        confidence: str,
        missing_fact_note: str = "",
        submitted: bool = False,
        tz_name: str = "Asia/Kolkata",
    ) -> None:
        """Persist a screening chatbot question and Gemini's answer."""
        now_ts = current_ist_timestamp(tz_name)
        today_str = current_ist_date(tz_name)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO screening_qa (
                    job_id, job_title, company, question, answer_text,
                    confidence, missing_fact_note, submitted, logged_date, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    job_title,
                    company,
                    question,
                    answer_text,
                    confidence,
                    missing_fact_note,
                    1 if submitted else 0,
                    today_str,
                    now_ts,
                ),
            )
            conn.commit()

    def set_state(self, key: str, value: str, tz_name: str = "Asia/Kolkata") -> None:
        """Set a persistent key/value entry in worker_state."""
        now_ts = current_ist_timestamp(tz_name)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO worker_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, now_ts),
            )
            conn.commit()

    def get_state(self, key: str, default: str = "") -> str:
        """Read a persistent key/value entry from worker_state."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM worker_state WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else default

    def get_consecutive_selector_failures(self) -> int:
        """Return current consecutive selector failure count."""
        raw = self.get_state("consecutive_selector_failures", "0")
        try:
            return int(raw)
        except ValueError:
            return 0

    def increment_selector_failures(self, reason: str = "") -> int:
        """Increment consecutive selector failure counter and return updated count."""
        new_count = self.get_consecutive_selector_failures() + 1
        self.set_state("consecutive_selector_failures", str(new_count))
        if reason:
            self.log_error("naukri_worker", "selector_failure", reason)
        return new_count

    def reset_selector_failures(self) -> None:
        """Reset consecutive selector failures to zero after a successful DOM lookup."""
        if self.get_consecutive_selector_failures() != 0:
            self.set_state("consecutive_selector_failures", "0")

    def is_worker_paused(self) -> tuple[bool, str]:
        """Return whether the circuit breaker has paused the worker and why."""
        paused = self.get_state("paused", "false").lower() == "true"
        reason = self.get_state("pause_reason", "")
        return paused, reason

    def pause_worker(self, reason: str) -> None:
        """Pause worker via circuit breaker."""
        self.set_state("paused", "true")
        self.set_state("pause_reason", reason)
        self.log_error("naukri_worker", "circuit_breaker_pause", reason)

    def resume_worker(self) -> None:
        """Clear paused circuit-breaker state and reset selector failure counter."""
        self.set_state("paused", "false")
        self.set_state("pause_reason", "")
        self.set_state("consecutive_selector_failures", "0")

    def log_error(
        self,
        component: str,
        error_type: str,
        message: str,
        context: str = "",
        tz_name: str = "Asia/Kolkata",
    ) -> None:
        """Record an error event in SQLite."""
        now_ts = current_ist_timestamp(tz_name)
        today_str = current_ist_date(tz_name)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO error_logs (component, error_type, message, context, logged_date, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (component, error_type, message, context[:1000], today_str, now_ts),
            )
            conn.commit()

    def get_today_summary(self, tz_name: str = "Asia/Kolkata") -> dict[str, Any]:
        """Aggregate today's job evaluation, applications, low-confidence Q&A, and errors."""
        today_str = current_ist_date(tz_name)
        with self._connect() as conn:
            job_rows = conn.execute(
                """
                SELECT job_id, title, company, location, url, status, match_score, reason, applied_at
                FROM jobs
                WHERE applied_date = ?
                ORDER BY updated_at DESC
                """,
                (today_str,),
            ).fetchall()

            qa_rows = conn.execute(
                """
                SELECT job_id, job_title, company, question, answer_text, confidence, missing_fact_note, submitted
                FROM screening_qa
                WHERE logged_date = ?
                ORDER BY id DESC
                """,
                (today_str,),
            ).fetchall()

            error_rows = conn.execute(
                """
                SELECT component, error_type, message, created_at
                FROM error_logs
                WHERE logged_date = ?
                ORDER BY id DESC
                LIMIT 10
                """,
                (today_str,),
            ).fetchall()

        status_counts: dict[str, int] = {}
        applied_jobs: list[dict[str, Any]] = []
        dry_run_jobs: list[dict[str, Any]] = []
        skipped_low_conf_jobs: list[dict[str, Any]] = []

        for row in job_rows:
            item = dict(row)
            status = item["status"]
            status_counts[status] = status_counts.get(status, 0) + 1
            if status == "applied":
                applied_jobs.append(item)
            elif status == "dry_run":
                dry_run_jobs.append(item)
            elif status == "skipped_low_confidence":
                skipped_low_conf_jobs.append(item)

        qa_items = [dict(r) for r in qa_rows]
        low_confidence_questions = [q for q in qa_items if q["confidence"] == "low"]
        paused, pause_reason = self.is_worker_paused()

        return {
            "date": today_str,
            "total_evaluated": len(job_rows),
            "status_counts": status_counts,
            "applied_jobs": applied_jobs,
            "dry_run_jobs": dry_run_jobs,
            "skipped_low_confidence_jobs": skipped_low_conf_jobs,
            "screening_qa_total": len(qa_items),
            "low_confidence_questions": low_confidence_questions,
            "errors": [dict(e) for e in error_rows],
            "worker_paused": paused,
            "pause_reason": pause_reason,
        }
