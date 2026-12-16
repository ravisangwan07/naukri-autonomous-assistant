"""Continuous APScheduler entrypoint (Asia/Kolkata timezone) for Naukri Assistant."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from threading import TIMEOUT_MAX
from apscheduler.schedulers.base import STATE_STOPPED
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv


class WakeSafeBlockingScheduler(BlockingScheduler):
    """Cap sleep wait to 30s and wait briefly after OS resume so catch-up runs see network ready."""

    def _main_loop(self) -> None:
        wait_seconds = TIMEOUT_MAX
        last_wall = time.time()
        while self.state != STATE_STOPPED:
            self._event.wait(min(wait_seconds, 30.0) if wait_seconds is not None else 30.0)
            self._event.clear()
            now_wall = time.time()
            if now_wall - last_wall > 90.0:
                time.sleep(12.0)
            last_wall = time.time()
            wait_seconds = self._process_jobs()

from src.database import JobDatabase, current_ist_date
from src.gemini_brain import GeminiBrain
from src.naukri_worker import NaukriWorker, load_profile
from src.notifier import Notifier


logger = logging.getLogger("naukri_scheduler")

_worker_lock = threading.Lock()

_WEEKDAY_MAP = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}


def is_active_day(now_dt: datetime, days_of_week: str = "mon-sat") -> bool:
    """Return True if now_dt falls within the configured days_of_week expression."""
    expr = days_of_week.strip().lower()
    if expr in ("*", "mon-sun", "sun-sat", "daily"):
        return True
    weekday = now_dt.weekday()
    if "-" in expr and "," not in expr:
        start_s, end_s = [p.strip()[:3] for p in expr.split("-", 1)]
        if start_s in _WEEKDAY_MAP and end_s in _WEEKDAY_MAP:
            start_i, end_i = _WEEKDAY_MAP[start_s], _WEEKDAY_MAP[end_s]
            if start_i <= end_i:
                return start_i <= weekday <= end_i
            return weekday >= start_i or weekday <= end_i
    allowed = {_WEEKDAY_MAP[p.strip()[:3]] for p in expr.split(",") if p.strip()[:3] in _WEEKDAY_MAP}
    return weekday in allowed if allowed else True


def get_latest_passed_slot(now_dt: datetime, slots: list[str]) -> str | None:
    """Return the latest HH:MM slot <= current time, or None if none has passed today."""
    now_hhmm = now_dt.strftime("%H:%M")
    passed = [s for s in sorted(slots) if s <= now_hhmm]
    return passed[-1] if passed else None


def _do_profile_refresh(profile: dict[str, Any], db: JobDatabase) -> None:
    """Execute profile refresh while _worker_lock is already held."""
    tz_name = profile.get("schedule", {}).get("timezone", "Asia/Kolkata")
    today_str = current_ist_date(tz_name)
    notifier = Notifier()
    headless = os.getenv("NAUKRI_HEADLESS", "true").lower() != "false"
    worker = NaukriWorker(
        profile=profile,
        db=db,
        brain=None,
        notifier=notifier,
        chrome_profile_dir=os.getenv("CHROME_PROFILE_DIR", "data/chrome_profile"),
        headless=headless,
    )
    result = worker.refresh_profile()
    if result.get("status") == "refreshed":
        db.set_state("last_profile_refresh_date", today_str, tz_name=tz_name)
    logger.info("Scheduled profile refresh finished: %s", result)


def run_profile_refresh(skip_if_done_today: bool = False) -> None:
    """Refresh Naukri profile timestamp so profile stays marked as recently updated."""
    with _worker_lock:
        profile = load_profile(os.getenv("PROFILE_PATH", "profile.json"))
        db = JobDatabase(os.getenv("DB_PATH", "data/jobs.db"))
        tz_name = profile.get("schedule", {}).get("timezone", "Asia/Kolkata")
        today_str = current_ist_date(tz_name)

        if skip_if_done_today and db.get_state("last_profile_refresh_date") == today_str:
            logger.info("Profile already refreshed today (%s); skipping duplicate.", today_str)
            return

        _do_profile_refresh(profile, db)


def run_live_job_pass(skip_if_recent_or_slot_done: bool = True) -> None:
    """Execute one scheduled live job search & apply pass."""
    with _worker_lock:
        profile = load_profile(os.getenv("PROFILE_PATH", "profile.json"))
        db = JobDatabase(os.getenv("DB_PATH", "data/jobs.db"))
        schedule_cfg = profile.get("schedule", {})
        tz_name = schedule_cfg.get("timezone", "Asia/Kolkata")
        now_dt = datetime.now(ZoneInfo(tz_name))
        today_str = now_dt.strftime("%Y-%m-%d")
        now_hhmm = now_dt.strftime("%H:%M")

        # Ensure missed profile refresh always executes before any live job pass
        refresh_time = schedule_cfg.get("profile_refresh_time")
        if (
            refresh_time
            and now_hhmm >= refresh_time
            and is_active_day(now_dt, schedule_cfg.get("days_of_week", "mon-sat"))
            and db.get_state("last_profile_refresh_date") != today_str
        ):
            logger.info("Running pending daily profile refresh (%s) before live pass.", refresh_time)
            try:
                _do_profile_refresh(profile, db)
            except Exception as exc:
                logger.exception("Pending profile refresh failed; continuing live job pass: %s", exc)

        latest_slot = get_latest_passed_slot(now_dt, schedule_cfg.get("daytime_runs", []))

        if skip_if_recent_or_slot_done:
            last_epoch_raw = db.get_state("last_live_run_epoch", "0")
            try:
                last_epoch = float(last_epoch_raw)
            except ValueError:
                last_epoch = 0.0
            # Collapse back-to-back wake misfires from multiple hourly slots into a single run
            if time.time() - last_epoch < 900:
                logger.info("Skipping duplicate live pass (ran <15m ago).")
                return
            if latest_slot and db.get_state("last_live_slot_done") == f"{today_str}:{latest_slot}":
                logger.info("Slot %s already completed today; skipping duplicate.", latest_slot)
                return

        notifier = Notifier()
        brain = GeminiBrain()
        headless = os.getenv("NAUKRI_HEADLESS", "true").lower() != "false"

        worker = NaukriWorker(
            profile=profile,
            db=db,
            brain=brain,
            notifier=notifier,
            chrome_profile_dir=os.getenv("CHROME_PROFILE_DIR", "data/chrome_profile"),
            headless=headless,
        )
        result = worker.run(mode="live")
        db.set_state("last_live_run_epoch", str(time.time()), tz_name=tz_name)
        if latest_slot:
            db.set_state("last_live_slot_done", f"{today_str}:{latest_slot}", tz_name=tz_name)
        logger.info(
            "Scheduled live pass finished: status=%s evaluated=%s applied=%s",
            result.get("status"),
            result.get("evaluated"),
            result.get("applied"),
        )


def run_evening_briefing(skip_if_done_today: bool = False) -> None:
    """Generate and send the evening Telegram briefing with local markdown fallback."""
    with _worker_lock:
        profile = load_profile(os.getenv("PROFILE_PATH", "profile.json"))
        db = JobDatabase(os.getenv("DB_PATH", "data/jobs.db"))
        tz_name = profile.get("schedule", {}).get("timezone", "Asia/Kolkata")
        today_str = current_ist_date(tz_name)

        if skip_if_done_today and db.get_state("last_briefing_date") == today_str:
            logger.info("Evening briefing already sent today (%s); skipping duplicate.", today_str)
            return

        notifier = Notifier()
        brain = GeminiBrain()
        summary_data = db.get_today_summary(tz_name=tz_name)
        report_md = brain.generate_evening_summary(summary_data, profile)
        ok, report_path = notifier.send_evening_briefing(report_md, report_date=summary_data["date"])
        if ok:
            db.set_state("last_briefing_date", today_str, tz_name=tz_name)
        logger.info("Evening briefing sent=%s saved_to=%s", ok, report_path)


def catch_up_missed_jobs(profile: dict[str, Any] | None = None, db: JobDatabase | None = None) -> list[str]:
    """
    Run any missed tasks from earlier today in priority order (profile refresh -> live job pass -> briefing),
    e.g., when the laptop boots or wakes up from sleep late in the day.
    """
    cfg = profile or load_profile(os.getenv("PROFILE_PATH", "profile.json"))
    job_db = db or JobDatabase(os.getenv("DB_PATH", "data/jobs.db"))
    schedule_cfg = cfg.get("schedule", {})
    tz_name = schedule_cfg.get("timezone", "Asia/Kolkata")
    days_of_week = schedule_cfg.get("days_of_week", "mon-sat")
    now_dt = datetime.now(ZoneInfo(tz_name))

    if not is_active_day(now_dt, days_of_week):
        return []

    today_str = now_dt.strftime("%Y-%m-%d")
    now_hhmm = now_dt.strftime("%H:%M")
    executed: list[str] = []

    refresh_time = schedule_cfg.get("profile_refresh_time")
    if (
        refresh_time
        and now_hhmm >= refresh_time
        and job_db.get_state("last_profile_refresh_date") != today_str
    ):
        logger.info("Catching up missed profile refresh (%s).", refresh_time)
        try:
            run_profile_refresh(skip_if_done_today=True)
            executed.append("profile_refresh")
        except Exception as exc:
            logger.exception("Catch-up profile refresh failed; continuing: %s", exc)

    daytime_runs: list[str] = schedule_cfg.get("daytime_runs", [])
    briefing_time: str = schedule_cfg.get("evening_briefing_time", "19:30")
    latest_slot = get_latest_passed_slot(now_dt, daytime_runs)
    if (
        latest_slot
        and now_hhmm < briefing_time
        and job_db.get_state("last_live_slot_done") != f"{today_str}:{latest_slot}"
    ):
        logger.info("Catching up missed live job pass (latest slot %s).", latest_slot)
        try:
            run_live_job_pass(skip_if_recent_or_slot_done=True)
            executed.append("live_job_pass")
        except Exception as exc:
            logger.exception("Catch-up live job pass failed: %s", exc)

    if (
        briefing_time
        and now_hhmm >= briefing_time
        and job_db.get_state("last_briefing_date") != today_str
    ):
        logger.info("Catching up missed evening briefing (%s).", briefing_time)
        try:
            run_evening_briefing(skip_if_done_today=True)
            executed.append("evening_briefing")
        except Exception as exc:
            logger.exception("Catch-up evening briefing failed: %s", exc)

    return executed


def build_scheduler(profile: dict[str, Any]) -> WakeSafeBlockingScheduler:
    """Configure WakeSafeBlockingScheduler in Asia/Kolkata with wake-safe misfire grace times."""
    schedule_cfg = profile.get("schedule", {})
    tz_name = schedule_cfg.get("timezone", "Asia/Kolkata")
    days_of_week = schedule_cfg.get("days_of_week", "mon-sat")
    daytime_runs: list[str] = schedule_cfg.get(
        "daytime_runs",
        ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00", "18:00"],
    )
    briefing_time: str = schedule_cfg.get("evening_briefing_time", "19:30")
    refresh_time: str | None = schedule_cfg.get("profile_refresh_time")

    scheduler = WakeSafeBlockingScheduler(timezone=tz_name)

    if refresh_time:
        r_hour, r_min = refresh_time.split(":")
        scheduler.add_job(
            run_profile_refresh,
            kwargs={"skip_if_done_today": True},
            trigger=CronTrigger(
                day_of_week=days_of_week,
                hour=int(r_hour),
                minute=int(r_min),
                timezone=tz_name,
            ),
            id="naukri_profile_refresh",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=43200,
        )

    for time_str in daytime_runs:
        hour_str, minute_str = time_str.split(":")
        scheduler.add_job(
            run_live_job_pass,
            kwargs={"skip_if_recent_or_slot_done": True},
            trigger=CronTrigger(
                day_of_week=days_of_week,
                hour=int(hour_str),
                minute=int(minute_str),
                timezone=tz_name,
            ),
            id=f"naukri_live_{time_str.replace(':', '')}",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=43200,
        )

    b_hour, b_min = briefing_time.split(":")
    scheduler.add_job(
        run_evening_briefing,
        kwargs={"skip_if_done_today": True},
        trigger=CronTrigger(
            day_of_week=days_of_week,
            hour=int(b_hour),
            minute=int(b_min),
            timezone=tz_name,
        ),
        id="naukri_evening_briefing",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=43200,
    )

    return scheduler


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Naukri Autonomous Scheduler")
    parser.add_argument("--run-now", action="store_true", help="Run a single live pass immediately and exit")
    parser.add_argument("--refresh-now", action="store_true", help="Refresh Naukri profile timestamp immediately and exit")
    parser.add_argument("--briefing-now", action="store_true", help="Send today's evening briefing immediately and exit")
    args = parser.parse_args()

    if args.run_now:
        run_live_job_pass(skip_if_recent_or_slot_done=False)
        return
    if args.refresh_now:
        run_profile_refresh(skip_if_done_today=False)
        return
    if args.briefing_now:
        run_evening_briefing(skip_if_done_today=False)
        return

    profile = load_profile(os.getenv("PROFILE_PATH", "profile.json"))
    schedule_cfg = profile.get("schedule", {})
    logger.info(
        "Starting Naukri Autonomous Scheduler (%s, %s). Refresh: %s | Runs: %s | Evening briefing: %s",
        schedule_cfg.get("timezone", "Asia/Kolkata"),
        schedule_cfg.get("days_of_week", "mon-sat"),
        schedule_cfg.get("profile_refresh_time"),
        schedule_cfg.get("daytime_runs"),
        schedule_cfg.get("evening_briefing_time"),
    )

    try:
        catch_up_missed_jobs(profile=profile)
    except Exception as exc:
        logger.exception("Error during startup catch-up pass: %s", exc)

    scheduler = build_scheduler(profile)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped cleanly.")


if __name__ == "__main__":
    main()
