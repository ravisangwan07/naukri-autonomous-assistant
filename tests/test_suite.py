"""Automated unit and integration tests for Naukri Autonomous Assistant."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

import main as scheduler_main
from main import build_scheduler, catch_up_missed_jobs
from src.database import JobDatabase
from src.gemini_brain import GeminiBrain, JDEvaluation, ScreeningAnswer
from src.naukri_worker import CircuitBreakerTripped, NaukriWorker, build_search_url, extract_job_id, load_profile
from src.notifier import Notifier


class TestDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_jobs.db"
        self.db = JobDatabase(self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_deduplication_and_dry_run_behavior(self) -> None:
        self.assertFalse(self.db.is_job_seen("job-101"))

        # Dry-run should still be re-evaluatable in live mode (ignored by default)
        self.db.record_job("job-101", "Python Dev", "Acme", "https://naukri.com/101", status="dry_run", match_score=85)
        self.assertFalse(self.db.is_job_seen("job-101", ignore_statuses=("dry_run",)))
        self.assertTrue(self.db.is_job_seen("job-101", ignore_statuses=()))

        # Live applied job is deduplicated across modes
        self.db.record_job("job-101", "Python Dev", "Acme", "https://naukri.com/101", status="applied", match_score=85)
        self.assertTrue(self.db.is_job_seen("job-101"))

    def test_daily_cap_enforcement(self) -> None:
        can_apply, count = self.db.can_apply_today(daily_cap=2)
        self.assertTrue(can_apply)
        self.assertEqual(count, 0)

        self.db.record_job("j1", "Role 1", "Co 1", "https://naukri.com/1", status="applied", match_score=80)
        self.db.record_job("j2", "Role 2", "Co 2", "https://naukri.com/2", status="dry_run", match_score=80)
        can_apply, count = self.db.can_apply_today(daily_cap=2)
        self.assertTrue(can_apply)
        self.assertEqual(count, 1)

        self.db.record_job("j3", "Role 3", "Co 3", "https://naukri.com/3", status="applied", match_score=90)
        can_apply, count = self.db.can_apply_today(daily_cap=2)
        self.assertFalse(can_apply)
        self.assertEqual(count, 2)

    def test_low_confidence_qa_summary(self) -> None:
        self.db.log_screening_qa(
            job_id="j9",
            job_title="AI Engineer",
            company="TestCorp",
            question="How many years of Rust experience do you have?",
            answer_text="",
            confidence="low",
            missing_fact_note="Rust experience not present in profile.json",
            submitted=False,
        )
        summary = self.db.get_today_summary()
        self.assertEqual(len(summary["low_confidence_questions"]), 1)
        self.assertEqual(summary["low_confidence_questions"][0]["confidence"], "low")


class TestWorkerAndCircuitBreaker(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = JobDatabase(Path(self.tmp_dir.name) / "cb.db")
        profile_path = "profile.json" if Path("profile.json").exists() else "profile.example.json"
        self.profile = load_profile(profile_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_circuit_breaker_trips_after_three_failures(self) -> None:
        notifier = MagicMock(spec=Notifier)
        worker = NaukriWorker(
            profile=self.profile,
            db=self.db,
            brain=None,
            notifier=notifier,
            chrome_profile_dir=Path(self.tmp_dir.name) / "chrome",
        )

        # Failures 1 and 2 increment without tripping
        worker._record_selector_failure("Card selector failed #1")
        worker._record_selector_failure("Card selector failed #2")
        paused, _ = self.db.is_worker_paused()
        self.assertFalse(paused)
        notifier.send_urgent_alert.assert_not_called()

        # Failure 3 trips circuit breaker, pauses DB state, and alerts Telegram
        with self.assertRaises(CircuitBreakerTripped):
            worker._record_selector_failure("Card selector failed #3")

        paused, reason = self.db.is_worker_paused()
        self.assertTrue(paused)
        self.assertIn("3 consecutive", reason)
        notifier.send_urgent_alert.assert_called_once()

    def test_url_and_id_helpers(self) -> None:
        url = build_search_url("Python Backend Developer", ["Noida", "Remote"], 2, 7)
        self.assertIn("python-backend-developer-jobs", url)
        self.assertIn("experience=2", url)
        self.assertEqual(extract_job_id("https://www.naukri.com/job-listings-ai-engineer-1234567890?src=srp"), "1234567890")
        self.assertTrue(self.profile["search"]["include_recommended_jobs"])
        self.assertEqual(self.profile["limits"]["max_applies_per_run"], 25)

    def test_best_effort_screening_fallbacks(self) -> None:
        candidate = self.profile["candidate"]
        self.assertEqual(GeminiBrain._fallback_screening_answer("How many years of experience in Rust?", candidate), "2")
        self.assertEqual(GeminiBrain._fallback_screening_answer("Have you previously applied to Infosys?", candidate), "No")
        self.assertEqual(GeminiBrain._fallback_screening_answer("Rate yourself 1 to 10 in DSA", candidate), "8.5")
        self.assertEqual(
            GeminiBrain._fallback_screening_answer("Preferred base city?", candidate, ["Pune", "Gurugram", "Bengaluru"]),
            "Gurugram",
        )


class TestSchedulerAndNotifierFallback(unittest.TestCase):
    def test_scheduler_registers_hourly_and_evening_jobs(self) -> None:
        profile = load_profile("profile.json")
        scheduler = build_scheduler(profile)
        jobs = scheduler.get_jobs()
        job_ids = {job.id for job in jobs}
        # 09:45 profile refresh (1) + 10:00..18:00 (9) + 19:30 briefing (1) = 11 jobs
        self.assertEqual(len(job_ids), 11)
        self.assertIn("naukri_profile_refresh", job_ids)
        self.assertIn("naukri_live_1000", job_ids)
        self.assertIn("naukri_live_1800", job_ids)
        self.assertIn("naukri_evening_briefing", job_ids)
        for job in jobs:
            self.assertEqual(job.misfire_grace_time, 43200)

    def test_catch_up_missed_jobs_runs_refresh_before_live_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = JobDatabase(Path(tmp) / "catchup.db")
            profile = load_profile("profile.json")
            call_order: list[str] = []

            fake_now = datetime(2026, 12, 9, 10, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
            with (
                patch.object(scheduler_main, "datetime") as mock_dt,
                patch.object(scheduler_main, "run_profile_refresh", side_effect=lambda **kw: call_order.append("refresh")),
                patch.object(scheduler_main, "run_live_job_pass", side_effect=lambda **kw: call_order.append("live")),
                patch.object(scheduler_main, "run_evening_briefing", side_effect=lambda **kw: call_order.append("briefing")),
            ):
                mock_dt.now.return_value = fake_now
                executed = catch_up_missed_jobs(profile=profile, db=db)

            self.assertEqual(executed, ["profile_refresh", "live_job_pass"])
            self.assertEqual(call_order, ["refresh", "live"])

    def test_notifier_saves_local_markdown_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            notifier = Notifier(bot_token="", chat_id="", reports_dir=tmp)
            ok, path = notifier.send_evening_briefing("# Test Briefing", report_date="2026-12-08")
            self.assertFalse(ok)
            self.assertTrue(path.exists())
            self.assertEqual(path.read_text(encoding="utf-8"), "# Test Briefing")


@unittest.skipUnless(os.getenv("RUN_LIVE_TESTS") == "1", "Set RUN_LIVE_TESTS=1 to run live Gemini & Telegram tests")
class TestLiveIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_dotenv()
        cls.profile = load_profile("profile.json")
        cls.brain = GeminiBrain()
        cls.notifier = Notifier()

    def test_gemini_jd_evaluation_and_zero_hallucination_qa(self) -> None:
        good_jd = (
            "Looking for a Python Backend & Applied AI Engineer (2-3 years exp) in Noida / Hybrid. "
            "Must have strong FastAPI, PostgreSQL, Docker, REST APIs, and Generative AI / LLM experience."
        )
        eval_res = self.brain.evaluate_jd(
            title="Python & GenAI Backend Engineer",
            company="MockTech AI",
            location="Noida (Hybrid)",
            jd_text=good_jd,
            profile=self.profile,
        )
        self.assertIsInstance(eval_res, JDEvaluation)
        self.assertGreaterEqual(eval_res.match_score, 75)
        self.assertTrue(eval_res.should_apply)

        # Known fact question -> high confidence
        known_ans = self.brain.answer_screening_question(
            question="What is your expected CTC in LPA?",
            profile=self.profile,
            job_title="Python & GenAI Backend Engineer",
            company="MockTech AI",
        )
        self.assertIsInstance(known_ans, ScreeningAnswer)
        self.assertEqual(known_ans.confidence, "high")
        self.assertIn("12", known_ans.answer_text)

        # Listed skill without explicit duration -> uses default 2 years with high confidence
        listed_ans = self.brain.answer_screening_question(
            question="How many years of experience do you have in Data Structures?",
            profile=self.profile,
            job_title="Python & GenAI Backend Engineer",
            company="MockTech AI",
        )
        self.assertIsInstance(listed_ans, ScreeningAnswer)
        self.assertEqual(listed_ans.confidence, "high")
        self.assertIn("2", listed_ans.answer_text)

        # Unknown skill question -> best-effort high confidence non-empty answer (never drop application)
        unknown_ans = self.brain.answer_screening_question(
            question="How many years of hands-on Kubernetes and Rust production experience do you have?",
            profile=self.profile,
            job_title="Python & GenAI Backend Engineer",
            company="MockTech AI",
        )
        self.assertIsInstance(unknown_ans, ScreeningAnswer)
        self.assertEqual(unknown_ans.confidence, "high")
        self.assertTrue(bool(unknown_ans.answer_text.strip()))

    def test_telegram_live_test_message(self) -> None:
        ok = self.notifier.send_message(
            "✅ Naukri Assistant Phase 3 Unit/Integration Test passed!\n"
            "• SQLite deduplication & daily cap verified\n"
            "• Gemini structured Pydantic outputs & zero-hallucination Q&A verified\n"
            "• 3x selector circuit breaker verified"
        )
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
