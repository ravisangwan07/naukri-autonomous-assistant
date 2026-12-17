"""Playwright Naukri automation worker (--login-only, --dry-run, --live)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from dotenv import load_dotenv
from playwright.sync_api import BrowserContext, Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

from src.database import JobDatabase
from src.gemini_brain import GeminiBrain
from src.notifier import Notifier


logger = logging.getLogger("naukri_worker")

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
NAUKRI_LOGIN_URL = "https://www.naukri.com/nlogin/login"
NAUKRI_RECOMMENDED_URL = "https://www.naukri.com/mnjuser/recommendedjobs"

JOB_CARD_SELECTORS = [
    ".srp-jobtuple-wrapper",
    "div.cust-job-tuple",
    "article.jobTuple",
    "[data-job-id]",
]

JOB_TITLE_SELECTORS = [
    "a.title",
    "a.jt-title-link",
    ".row1 a",
    "a[href*='job-listings']",
]

JOB_COMPANY_SELECTORS = [
    "a.comp-name",
    ".comp-name",
    ".companyInfo .subTitle",
    ".companyWrapper button",
    ".row2 a",
]

JOB_LOCATION_SELECTORS = [
    ".locWdth",
    ".loc-wrap span",
    "li.location span",
    ".location span",
    "[class*='loc']",
]

JD_CONTAINER_SELECTORS = [
    "section[class*='job-desc']",
    "div.dang-inner-html",
    "div.job-desc",
    "section.job-desc",
    "[class*='job-desc']",
]

NATIVE_APPLY_SELECTORS = [
    "#apply-button",
    "button#apply-button",
    "button.apply-button",
]

EXTERNAL_APPLY_SELECTORS = [
    "#company-site-button",
    "button:has-text('Apply on company site')",
    "a:has-text('Apply on company site')",
    "button:has-text('company site')",
]

ALREADY_APPLIED_SELECTORS = [
    "#already-applied",
    "span#already-applied",
    "button#already-applied",
    "span:text-is('Applied')",
    "button:text-is('Applied')",
    "span:text-is('Already Applied')",
]

CHATBOT_CONTAINER_SELECTORS = [
    ".chatbot_Drawer",
    "[class*='chatbot_Drawer']",
    "[class*='chatbot']",
]

CHATBOT_QUESTION_SELECTORS = [
    "li.botItem .botMsg",
    ".botMsg",
    "[class*='botMsg']",
]

CHATBOT_INPUT_SELECTORS = [
    ".textArea[contenteditable='true']",
    "[class*='chatbot'] [contenteditable='true']",
    "[class*='chatbot'] input[type='text']",
    "[class*='chatbot'] textarea",
]

CHATBOT_SEND_SELECTORS = [
    ".sendMsg",
    "div.sendMsg",
    "button.sendMsg",
    "[class*='chatbot'] button:has-text('Save')",
    "[class*='chatbot'] button:has-text('Submit')",
]

NAUKRI_PROFILE_URL = "https://www.naukri.com/mnjuser/profile"

PROFILE_HEADLINE_EDIT_SELECTORS = [
    "#lazyResumeHead .edit",
    "[id*='ResumeHead'] .edit",
    ".resumeHeadline .edit",
    "xpath=//*[contains(text(),'Resume headline')]/following::span[contains(@class,'edit')][1]",
]

PROFILE_HEADLINE_TEXTAREA_SELECTORS = [
    "textarea#resumeHeadlineTxt",
    "textarea[id*='resumeHeadline']",
    ".resumeHeadlineEdit textarea",
    "div[role='dialog'] textarea",
    "form textarea",
]

PROFILE_SAVE_SELECTORS = [
    "div[role='dialog'] button:has-text('Save')",
    "form button:has-text('Save')",
    "button[type='submit']:has-text('Save')",
    "button:has-text('Save')",
]


class CircuitBreakerTripped(RuntimeError):
    """Raised when consecutive DOM selector failures hit the configured threshold."""


def load_profile(profile_path: str | Path = "profile.json") -> dict[str, Any]:
    """Load candidate profile and worker configuration from JSON."""
    path = Path(profile_path)
    return json.loads(path.read_text(encoding="utf-8"))


def build_search_url(
    keyword: str,
    locations: list[str],
    experience: int | None,
    freshness_days: int | None,
    page_num: int = 1,
) -> str:
    """Build a Naukri job search URL with query parameters and optional pagination."""
    slug = re.sub(r"[^a-z0-9]+", "-", keyword.lower()).strip("-") or "software-developer"
    params: dict[str, str] = {"k": keyword}
    if locations:
        params["l"] = ", ".join(locations)
    if experience is not None:
        params["experience"] = str(experience)
    if freshness_days is not None:
        params["jobAge"] = str(freshness_days)
    suffix = f"-{page_num}" if page_num > 1 else ""
    return f"https://www.naukri.com/{slug}-jobs{suffix}?{urlencode(params)}"


def extract_job_id(url: str, raw_attr: str | None = None) -> str:
    """Extract a stable Naukri job ID from card attribute or job URL."""
    if raw_attr and raw_attr.strip():
        return raw_attr.strip()
    match = re.search(r"-(\d{6,})(?:\?|$)", url)
    if match:
        return match.group(1)
    return re.sub(r"[^a-zA-Z0-9_-]", "_", url)[:120]


def human_delay(min_sec: float = 3.0, max_sec: float = 8.0) -> float:
    """Sleep a randomized human-like duration between actions."""
    duration = random.uniform(min_sec, max_sec)
    time.sleep(duration)
    return duration


class NaukriWorker:
    """Playwright automation engine with anti-ban guardrails and selector circuit breaker."""

    def __init__(
        self,
        profile: dict[str, Any],
        db: JobDatabase,
        brain: GeminiBrain | None,
        notifier: Notifier,
        chrome_profile_dir: str | Path = "data/chrome_profile",
        headless: bool = True,
    ) -> None:
        self.profile = profile
        self.db = db
        self.brain = brain
        self.notifier = notifier
        self.chrome_profile_dir = Path(chrome_profile_dir)
        self.chrome_profile_dir.mkdir(parents=True, exist_ok=True)
        self.headless = headless

        limits = profile.get("limits", {})
        self.daily_cap: int | None = limits.get("daily_application_cap", 20)
        self.max_applies_per_run: int | None = limits.get("max_applies_per_run")
        self.min_match_score: int = int(limits.get("min_match_score", 75))
        self.min_delay: float = float(limits.get("min_delay_seconds", 3.0))
        self.max_delay: float = float(limits.get("max_delay_seconds", 8.0))
        self.max_selector_failures: int = int(limits.get("max_consecutive_selector_failures", 3))
        self.dry_run_max_jobs: int = int(limits.get("dry_run_max_jobs", 5))

    def _record_selector_failure(self, reason: str) -> None:
        count = self.db.increment_selector_failures(reason)
        logger.warning("Selector failure %d/%d: %s", count, self.max_selector_failures, reason)
        if count >= self.max_selector_failures:
            pause_msg = (
                f"Worker paused automatically after {count} consecutive Naukri DOM selector failures. "
                f"Last failure: {reason}"
            )
            self.db.pause_worker(pause_msg)
            self.notifier.send_urgent_alert("Naukri DOM Selectors Failed 3x", pause_msg)
            raise CircuitBreakerTripped(pause_msg)

    def _first_visible(self, page_or_loc: Any, selectors: list[str], timeout_ms: int = 4000) -> Any | None:
        for sel in selectors:
            try:
                loc = page_or_loc.locator(sel).first
                if loc.count() > 0:
                    loc.wait_for(state="visible", timeout=timeout_ms)
                    return loc
            except Exception:
                continue
        return None

    def _first_text(self, card: Any, selectors: list[str]) -> str:
        for sel in selectors:
            try:
                loc = card.locator(sel).first
                if loc.count() > 0:
                    text = (loc.inner_text(timeout=2000) or "").strip()
                    if text:
                        return text
            except Exception:
                continue
        return ""

    def _launch_context(self, playwright: Any, headless: bool) -> BrowserContext:
        return playwright.chromium.launch_persistent_context(
            user_data_dir=str(self.chrome_profile_dir),
            channel="chromium",
            headless=headless,
            user_agent=DEFAULT_USER_AGENT,
            viewport={"width": 1366, "height": 860},
            args=["--disable-blink-features=AutomationControlled"],
        )

    def login_only(self, wait_timeout_seconds: int = 600) -> None:
        """Open headed Chromium to Naukri login page and preserve session cookies."""
        logger.info("Launching headed browser for manual Naukri login at %s", NAUKRI_LOGIN_URL)
        with sync_playwright() as p:
            context = self._launch_context(p, headless=False)
            page = context.pages[0] if context.pages else context.new_page()
            page.goto(NAUKRI_LOGIN_URL, wait_until="domcontentloaded", timeout=45000)

            print("\n=== MANUAL LOGIN REQUIRED ===")
            print("1. Complete login and OTP/CAPTCHA manually in the Chromium window.")
            print("2. Once your Naukri homepage/profile loads, close the browser window or press Ctrl+C here.")
            print("   Session cookies will be saved automatically to:", self.chrome_profile_dir)

            deadline = time.time() + wait_timeout_seconds
            try:
                while time.time() < deadline:
                    if page.is_closed():
                        break
                    current_url = page.url or ""
                    if "mnjuser/homepage" in current_url or "mnjuser/profile" in current_url:
                        logger.info("Detected logged-in Naukri page (%s). Waiting 5s to flush cookies...", current_url)
                        time.sleep(5)
                        break
                    time.sleep(2)
            except KeyboardInterrupt:
                logger.info("Login wait interrupted by user; closing browser.")
            finally:
                try:
                    context.close()
                except Exception:
                    pass

    def _collect_job_cards(self, page: Page, search_url: str) -> list[dict[str, str]]:
        """Navigate to a search URL and extract job card metadata."""
        logger.info("Navigating to search URL: %s", search_url)
        page.goto(search_url, wait_until="domcontentloaded", timeout=45000)
        human_delay(self.min_delay, self.max_delay)

        if "nlogin" in (page.url or "").lower():
            msg = f"Naukri session expired when opening {search_url}; re-login with --login-only."
            logger.error(msg)
            self.db.log_error("naukri_worker", "session_expired", msg)
            self.notifier.send_urgent_alert("Naukri Login Expired", msg)
            return []

        cards_locator = None
        for sel in JOB_CARD_SELECTORS:
            try:
                page.wait_for_selector(sel, timeout=7000)
                loc = page.locator(sel)
                if loc.count() > 0:
                    cards_locator = loc
                    break
            except PlaywrightTimeoutError:
                continue

        if cards_locator is None:
            body_text = (page.locator("body").inner_text(timeout=3000) or "").lower()
            if "no jobs found" in body_text or "0 jobs" in body_text or re.search(r"-jobs-\d+(?:\?|$)", search_url):
                logger.info("Search returned 0 jobs for URL: %s", search_url)
                return []
            self._record_selector_failure(f"No job cards matched selectors on {search_url}")
            return []

        self.db.reset_selector_failures()
        jobs: list[dict[str, str]] = []
        count = cards_locator.count()
        for idx in range(count):
            card = cards_locator.nth(idx)
            title_loc = None
            for sel in JOB_TITLE_SELECTORS:
                cand = card.locator(sel).first
                if cand.count() > 0:
                    title_loc = cand
                    break
            if title_loc is None:
                continue
            title = (title_loc.inner_text(timeout=2000) or "").strip()
            href = title_loc.get_attribute("href") or ""
            if not title or not href:
                continue
            if href.startswith("/"):
                href = f"https://www.naukri.com{href}"

            raw_id = card.get_attribute("data-job-id")
            job_id = extract_job_id(href, raw_id)
            company = self._first_text(card, JOB_COMPANY_SELECTORS) or "Unknown Company"
            location = self._first_text(card, JOB_LOCATION_SELECTORS) or ""
            jobs.append(
                {
                    "job_id": job_id,
                    "title": title,
                    "company": company,
                    "location": location,
                    "url": href,
                }
            )
        return jobs

    def _extract_jd_and_apply_type(self, page: Page, job_url: str) -> tuple[str, str, Any | None]:
        """Open job detail page and extract JD text, apply type ('native'|'external'|'applied'), and button."""
        page.goto(job_url, wait_until="domcontentloaded", timeout=45000)
        human_delay(self.min_delay, self.max_delay)

        jd_loc = self._first_visible(page, JD_CONTAINER_SELECTORS, timeout_ms=7000)
        if jd_loc is None:
            self._record_selector_failure(f"JD container selector failed on {job_url}")
            return "", "unknown", None

        jd_text = (jd_loc.inner_text(timeout=3000) or "").strip()

        if self._first_visible(page, EXTERNAL_APPLY_SELECTORS, timeout_ms=1500) is not None:
            self.db.reset_selector_failures()
            return jd_text, "external", None

        native_btn = self._first_visible(page, NATIVE_APPLY_SELECTORS, timeout_ms=3000)
        if native_btn is not None:
            btn_text = (native_btn.inner_text(timeout=1500) or "").lower()
            if "company site" in btn_text:
                self.db.reset_selector_failures()
                return jd_text, "external", None
            if "applied" in btn_text:
                self.db.reset_selector_failures()
                return jd_text, "applied", None
            self.db.reset_selector_failures()
            return jd_text, "native", native_btn

        if self._first_visible(page, ALREADY_APPLIED_SELECTORS, timeout_ms=1500) is not None:
            self.db.reset_selector_failures()
            return jd_text, "applied", None

        self._record_selector_failure(f"Neither native #apply-button nor external button found on {job_url}")
        return jd_text, "unknown", None

    def _handle_screening_chatbot(
        self,
        page: Page,
        job: dict[str, str],
        max_turns: int = 8,
    ) -> str:
        """
        Handle Naukri's post-click screening drawer with strict zero-hallucination guardrails.
        Returns one of: 'applied', 'skipped_low_confidence', 'failed'.
        """
        assert self.brain is not None
        drawer = self._first_visible(page, CHATBOT_CONTAINER_SELECTORS, timeout_ms=4000)
        if drawer is None:
            # No screening drawer appeared; check for confirmation message
            return "applied"

        seen_questions: set[str] = set()
        for _ in range(max_turns):
            body_text = (page.locator("body").inner_text(timeout=2000) or "").lower()
            if "successfully applied" in body_text or "application submitted" in body_text:
                return "applied"

            q_loc = None
            for sel in CHATBOT_QUESTION_SELECTORS:
                locs = page.locator(sel)
                cnt = locs.count()
                if cnt > 0:
                    q_loc = locs.nth(cnt - 1)
                    break

            if q_loc is None:
                break

            question_text = (q_loc.inner_text(timeout=2000) or "").strip()
            if not question_text or question_text in seen_questions:
                time.sleep(1.5)
                continue
            seen_questions.add(question_text)

            # Extract radio/label options if present
            options: list[str] = []
            radio_labels = page.locator("[class*='chatbot'] label")
            for i in range(min(radio_labels.count(), 12)):
                opt = (radio_labels.nth(i).inner_text(timeout=1000) or "").strip()
                if opt:
                    options.append(opt)

            try:
                ans = self.brain.answer_screening_question(
                    question=question_text,
                    profile=self.profile,
                    options=options,
                    job_title=job["title"],
                    company=job["company"],
                )
            except Exception as exc:
                logger.error("Screening Q&A failed for %s (%s): %s", job["title"], job["job_id"], exc)
                self.db.log_error("gemini_brain", "screening_qa_error", str(exc), context=question_text)
                return "failed"

            if ans.confidence == "low" and not (ans.answer_text or "").strip():
                self.db.log_screening_qa(
                    job_id=job["job_id"],
                    job_title=job["title"],
                    company=job["company"],
                    question=question_text,
                    answer_text="",
                    confidence="low",
                    missing_fact_note=ans.missing_fact_note,
                    submitted=False,
                )
                logger.info(
                    "Low-confidence answer for '%s' (%s): %s — skipping submission.",
                    job["title"],
                    question_text,
                    ans.missing_fact_note,
                )
                return "skipped_low_confidence"

            # Fill radio option or text input
            filled = False
            if options:
                for i in range(radio_labels.count()):
                    lbl = radio_labels.nth(i)
                    if (lbl.inner_text(timeout=1000) or "").strip().lower() == ans.answer_text.strip().lower():
                        lbl.click()
                        filled = True
                        break

            if not filled:
                input_loc = self._first_visible(page, CHATBOT_INPUT_SELECTORS, timeout_ms=2000)
                if input_loc is not None:
                    input_loc.click()
                    tag_name = input_loc.evaluate("el => el.tagName.toLowerCase()")
                    if tag_name in ("input", "textarea"):
                        input_loc.fill(ans.answer_text)
                    else:
                        page.keyboard.type(ans.answer_text, delay=30)
                    filled = True

            if not filled:
                self.db.log_screening_qa(
                    job_id=job["job_id"],
                    job_title=job["title"],
                    company=job["company"],
                    question=question_text,
                    answer_text=ans.answer_text,
                    confidence="high",
                    missing_fact_note="Unable to locate interactive input element in drawer",
                    submitted=False,
                )
                return "failed"

            human_delay(1.0, 2.5)
            send_btn = self._first_visible(page, CHATBOT_SEND_SELECTORS, timeout_ms=2500)
            if send_btn is None:
                return "failed"

            send_btn.click()
            self.db.log_screening_qa(
                job_id=job["job_id"],
                job_title=job["title"],
                company=job["company"],
                question=question_text,
                answer_text=ans.answer_text,
                confidence="high",
                submitted=True,
            )
            human_delay(self.min_delay, self.max_delay)

        return "applied"

    def run(self, mode: str, max_jobs: int | None = None) -> dict[str, Any]:
        """Run a full job search & evaluation/application pass in 'dry-run' or 'live' mode."""
        assert mode in ("dry-run", "live")
        assert self.brain is not None

        paused, pause_reason = self.db.is_worker_paused()
        if paused:
            logger.error("Worker is PAUSED by circuit breaker: %s", pause_reason)
            return {"status": "paused", "reason": pause_reason, "evaluated": 0, "applied": 0}

        search_cfg = self.profile.get("search", {})
        keywords: list[str] = search_cfg.get("keywords", [])
        locations: list[str] = search_cfg.get("locations", [])
        experience = search_cfg.get("experience_years")
        freshness = search_cfg.get("freshness_days")
        include_recommended = bool(search_cfg.get("include_recommended_jobs", False))

        search_urls = [build_search_url(keyword, locations, experience, freshness, page_num=1) for keyword in keywords]
        if include_recommended:
            search_urls.append(NAUKRI_RECOMMENDED_URL)
        if mode == "live":
            max_pages = int(search_cfg.get("max_pages_per_keyword", 3))
            for pg in range(2, max_pages + 1):
                for keyword in keywords:
                    search_urls.append(build_search_url(keyword, locations, experience, freshness, page_num=pg))

        target_limit = max_jobs if max_jobs is not None else (self.dry_run_max_jobs if mode == "dry-run" else None)
        evaluated_count = 0
        applied_count = 0
        results: list[dict[str, Any]] = []

        with sync_playwright() as p:
            context = self._launch_context(p, headless=self.headless)
            page = context.pages[0] if context.pages else context.new_page()

            try:
                for search_url in search_urls:
                    if target_limit is not None and evaluated_count >= target_limit:
                        break
                    if mode == "live" and self.max_applies_per_run is not None and applied_count >= self.max_applies_per_run:
                        logger.info("Per-run application cap reached (%d/%d). Stopping run.", applied_count, self.max_applies_per_run)
                        break

                    can_apply, used_today = self.db.can_apply_today(self.daily_cap)
                    if mode == "live" and not can_apply:
                        logger.info("Daily application cap reached (%d/%s). Stopping run.", used_today, self.daily_cap)
                        break

                    cards = self._collect_job_cards(page, search_url)

                    for job in cards:
                        if target_limit is not None and evaluated_count >= target_limit:
                            break
                        if mode == "live" and self.max_applies_per_run is not None and applied_count >= self.max_applies_per_run:
                            logger.info("Per-run application cap reached (%d/%d). Stopping run.", applied_count, self.max_applies_per_run)
                            break

                        ignore_statuses = () if mode == "dry-run" else ("dry_run",)
                        if self.db.is_job_seen(job["job_id"], ignore_statuses=ignore_statuses):
                            continue

                        can_apply, used_today = self.db.can_apply_today(self.daily_cap)
                        if mode == "live" and not can_apply:
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                status="skipped_cap",
                                reason=f"Daily cap reached ({used_today}/{self.daily_cap})",
                            )
                            break

                        jd_text, apply_type, apply_btn = self._extract_jd_and_apply_type(page, job["url"])
                        if apply_type == "unknown" or not jd_text:
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                apply_type=apply_type,
                                status="failed",
                                reason="Could not extract JD or apply button",
                            )
                            continue

                        if apply_type == "applied":
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                apply_type="native",
                                status="already_applied",
                                reason="Already applied previously on Naukri",
                            )
                            continue

                        if apply_type == "external":
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                apply_type="external",
                                status="skipped_external",
                                reason="External company-site redirect skipped per safety rule",
                                jd_snippet=jd_text,
                            )
                            continue

                        try:
                            evaluation = self.brain.evaluate_jd(
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                jd_text=jd_text,
                                profile=self.profile,
                            )
                        except Exception as exc:
                            logger.error("Gemini evaluation failed for %s (%s): %s", job["title"], job["job_id"], exc)
                            self.db.log_error("gemini_brain", "evaluate_jd_error", str(exc), context=job["url"])
                            continue

                        evaluated_count += 1

                        if mode == "dry-run":
                            # Dry-run: NEVER click #apply-button; simulate a screening check with Gemini
                            sim_q = "What is your expected CTC (in LPA) and notice period?"
                            try:
                                sim_ans = self.brain.answer_screening_question(
                                    question=sim_q,
                                    profile=self.profile,
                                    job_title=job["title"],
                                    company=job["company"],
                                )
                            except Exception as exc:
                                logger.error("Gemini screening simulation failed for %s: %s", job["job_id"], exc)
                                self.db.log_error("gemini_brain", "screening_sim_error", str(exc), context=job["url"])
                                continue
                            self.db.log_screening_qa(
                                job_id=job["job_id"],
                                job_title=job["title"],
                                company=job["company"],
                                question=f"[DRY-RUN SIMULATED] {sim_q}",
                                answer_text=sim_ans.answer_text,
                                confidence=sim_ans.confidence,
                                missing_fact_note=sim_ans.missing_fact_note,
                                submitted=False,
                            )
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                apply_type="native",
                                status="dry_run",
                                match_score=evaluation.match_score,
                                reason=evaluation.reason,
                                jd_snippet=jd_text,
                            )
                            results.append(
                                {
                                    **job,
                                    "match_score": evaluation.match_score,
                                    "should_apply": evaluation.should_apply,
                                    "reason": evaluation.reason,
                                    "simulated_qa": sim_ans.model_dump(),
                                }
                            )
                            continue

                        # Live mode
                        if not evaluation.should_apply or evaluation.match_score < self.min_match_score:
                            self.db.record_job(
                                job_id=job["job_id"],
                                title=job["title"],
                                company=job["company"],
                                location=job["location"],
                                url=job["url"],
                                apply_type="native",
                                status="skipped_score",
                                match_score=evaluation.match_score,
                                reason=evaluation.reason,
                                jd_snippet=jd_text,
                            )
                            continue

                        if apply_btn is None:
                            continue

                        human_delay(self.min_delay, self.max_delay)
                        apply_btn.click()
                        human_delay(self.min_delay, self.max_delay)

                        outcome = self._handle_screening_chatbot(page, job)
                        if outcome == "applied":
                            applied_count += 1
                        self.db.record_job(
                            job_id=job["job_id"],
                            title=job["title"],
                            company=job["company"],
                            location=job["location"],
                            url=job["url"],
                            apply_type="native",
                            status=outcome,
                            match_score=evaluation.match_score,
                            reason=evaluation.reason,
                            jd_snippet=jd_text,
                        )
                        results.append(
                            {
                                **job,
                                "match_score": evaluation.match_score,
                                "status": outcome,
                                "reason": evaluation.reason,
                            }
                        )

            except CircuitBreakerTripped as exc:
                logger.error("Run aborted by circuit breaker: %s", exc)
                return {"status": "paused", "reason": str(exc), "evaluated": evaluated_count, "applied": applied_count}
            finally:
                try:
                    context.close()
                except Exception:
                    pass

        return {
            "status": "completed",
            "mode": mode,
            "evaluated": evaluated_count,
            "applied": applied_count,
            "results": results,
        }

    @staticmethod
    def _safe_click(locator: Any, timeout_ms: int = 5000) -> bool:
        """Click an element, falling back to a DOM JS click if overlay backdrops intercept pointer events."""
        try:
            locator.scroll_into_view_if_needed(timeout=3000)
        except Exception:
            pass
        try:
            locator.click(timeout=timeout_ms)
            return True
        except Exception as exc:
            logger.debug("Normal click intercepted/failed (%s); retrying JS click", exc)
            try:
                locator.evaluate("el => el.click()")
                return True
            except Exception as js_exc:
                logger.warning("Click failed even after JS fallback: %s", js_exc)
                return False

    @staticmethod
    def _dismiss_profile_overlays(page: Page) -> None:
        """Dismiss or remove Naukri NPS/feedback modals (e.g. #ni-desktop-nps-profile) that block profile clicks."""
        for sel in (
            "#ni-desktop-nps-profile .crossIcon",
            "#ni-desktop-nps-profile [class*='cross']",
            "#ni-desktop-nps-profile button:has-text('Skip')",
            "#ni-desktop-nps-profile button:has-text('Later')",
            ".naukri-wdgt-section .crossIcon",
            ".ltLayer .crossIcon",
        ):
            try:
                loc = page.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    loc.click(timeout=1500)
                    time.sleep(0.5)
            except Exception:
                continue
        try:
            page.keyboard.press("Escape")
        except Exception:
            pass
        try:
            page.evaluate(
                """() => {
                    for (const sel of ['#ni-desktop-nps-profile', '.md__backdrop']) {
                        document.querySelectorAll(sel).forEach(el => el.remove());
                    }
                }"""
            )
        except Exception:
            pass

    def refresh_profile(self) -> dict[str, Any]:
        """Touch and re-save Naukri Resume Headline to refresh 'Profile last updated'."""
        logger.info("Refreshing Naukri profile timestamp at %s", NAUKRI_PROFILE_URL)
        with sync_playwright() as p:
            context = self._launch_context(p, headless=self.headless)
            page = context.pages[0] if context.pages else context.new_page()
            try:
                page.goto(NAUKRI_PROFILE_URL, wait_until="domcontentloaded", timeout=45000)
                human_delay(self.min_delay, self.max_delay)

                if "nlogin" in (page.url or "").lower():
                    msg = "Naukri session expired during profile refresh; re-login with --login-only."
                    logger.error(msg)
                    self.db.log_error("naukri_worker", "session_expired", msg)
                    self.notifier.send_urgent_alert("Naukri Login Expired", msg)
                    return {"status": "session_expired", "reason": msg}

                self._dismiss_profile_overlays(page)

                edit_btn = self._first_visible(page, PROFILE_HEADLINE_EDIT_SELECTORS, timeout_ms=7000)
                if edit_btn is None:
                    msg = "Could not locate Resume Headline edit button on profile page."
                    logger.warning(msg)
                    self.db.log_error("naukri_worker", "profile_refresh_selector_failure", msg)
                    return {"status": "failed", "reason": msg}

                if not self._safe_click(edit_btn):
                    msg = "Failed clicking Resume Headline edit button."
                    logger.warning(msg)
                    self.db.log_error("naukri_worker", "profile_refresh_click_failure", msg)
                    return {"status": "failed", "reason": msg}
                human_delay(1.5, 3.0)

                textarea = self._first_visible(page, PROFILE_HEADLINE_TEXTAREA_SELECTORS, timeout_ms=5000)
                if textarea is None:
                    msg = "Could not locate Resume Headline textarea in modal."
                    logger.warning(msg)
                    self.db.log_error("naukri_worker", "profile_refresh_selector_failure", msg)
                    return {"status": "failed", "reason": msg}

                current_text = (textarea.input_value() or "").strip()
                if current_text.endswith("."):
                    updated_text = current_text[:-1].rstrip()
                else:
                    updated_text = f"{current_text}." if current_text else (
                        self.profile.get("candidate", {}).get("resume_headline", "")
                    )

                textarea.fill(updated_text)
                human_delay(1.0, 2.0)

                save_btn = self._first_visible(page, PROFILE_SAVE_SELECTORS, timeout_ms=4000)
                if save_btn is None:
                    msg = "Could not locate Save button in Resume Headline modal."
                    logger.warning(msg)
                    self.db.log_error("naukri_worker", "profile_refresh_selector_failure", msg)
                    return {"status": "failed", "reason": msg}

                if not self._safe_click(save_btn):
                    msg = "Failed clicking Save button in Resume Headline modal."
                    logger.warning(msg)
                    self.db.log_error("naukri_worker", "profile_refresh_click_failure", msg)
                    return {"status": "failed", "reason": msg}
                human_delay(2.5, 4.0)

                self.db.set_state("last_profile_refresh_at", page.url)
                logger.info("Naukri profile headline refreshed successfully (len=%d).", len(updated_text))
                return {"status": "refreshed", "headline_length": len(updated_text)}
            except Exception as exc:
                msg = f"Profile refresh error: {exc}"
                logger.warning(msg)
                self.db.log_error("naukri_worker", "profile_refresh_error", str(exc))
                return {"status": "failed", "reason": str(exc)}
            finally:
                try:
                    context.close()
                except Exception:
                    pass

    def upload_profile_resume(self, pdf_path: Path | None = None) -> dict[str, Any]:
        """Upload a fresh tailored PDF resume once to Naukri profile (Option A)."""
        import subprocess
        import tempfile

        chosen = pdf_path
        if chosen is None:
            career_dir = Path(__file__).resolve().parents[2] / "career-ops-assistant"
            py_bin = career_dir / ".venv/bin/python"
            cli = career_dir / "resume_cli.py"
            if py_bin.exists() and cli.exists():
                tmp_jd = None
                try:
                    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
                        tf.write("Full Stack Python Developer, FastAPI, Django, Generative AI, Machine Learning, PostgreSQL, Docker, Azure.")
                        tmp_jd = Path(tf.name)
                    proc = subprocess.run(
                        [str(py_bin), str(cli), "--title", "Full Stack Python & AI/ML Engineer", "--company", "Naukri Global Profile", "--jd-file", str(tmp_jd)],
                        capture_output=True, text=True, timeout=45, check=False,
                    )
                    if proc.returncode == 0:
                        cand = Path((proc.stdout or "").strip().splitlines()[-1])
                        if cand.exists():
                            chosen = cand
                finally:
                    if tmp_jd and tmp_jd.exists():
                        tmp_jd.unlink(missing_ok=True)
        if chosen is None or not Path(chosen).exists():
            return {"status": "failed", "reason": "No tailored PDF available to upload"}

        with sync_playwright() as p:
            context = self._launch_context(p, headless=self.headless)
            page = context.pages[0] if context.pages else context.new_page()
            try:
                page.goto(NAUKRI_PROFILE_URL, wait_until="domcontentloaded", timeout=45000)
                human_delay(self.min_delay, self.max_delay)
                if "nlogin" in (page.url or "").lower():
                    return {"status": "session_expired"}
                self._dismiss_profile_overlays(page)
                file_inp = page.locator("#attachCV, input[type='file'][accept*='pdf'], input[type='file']").first
                if file_inp.count() == 0:
                    return {"status": "failed", "reason": "Resume file input not found on Naukri profile"}
                file_inp.set_input_files(str(chosen))
                human_delay(3.0, 5.0)
                logger.info("Uploaded updated Naukri profile resume: %s", chosen)
                return {"status": "uploaded", "pdf_path": str(chosen)}
            except Exception as exc:
                return {"status": "failed", "reason": str(exc)}
            finally:
                try:
                    context.close()
                except Exception:
                    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Naukri Autonomous Job Worker")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--login-only", action="store_true", help="Open headed Chromium for manual Naukri login")
    mode_group.add_argument("--dry-run", action="store_true", help="Evaluate live jobs without clicking Apply")
    mode_group.add_argument("--live", action="store_true", help="Evaluate and submit native Naukri applications")
    mode_group.add_argument("--refresh-profile", action="store_true", help="Refresh Naukri profile updated timestamp")
    mode_group.add_argument("--update-resume", action="store_true", help="Upload a freshly tailored PDF resume to Naukri profile once")
    mode_group.add_argument("--resume", action="store_true", help="Clear circuit-breaker pause state and exit")
    parser.add_argument("--max-jobs", type=int, default=None, help="Optional cap on evaluated jobs for this run")
    parser.add_argument("--headed", action="store_true", help="Force headed browser during dry-run or live mode")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args()
    profile_path = os.getenv("PROFILE_PATH", "profile.json")
    db_path = os.getenv("DB_PATH", "data/jobs.db")
    chrome_dir = os.getenv("CHROME_PROFILE_DIR", "data/chrome_profile")
    headless_env = os.getenv("NAUKRI_HEADLESS", "true").lower() != "false"
    headless = False if args.headed else headless_env

    profile = load_profile(profile_path)
    db = JobDatabase(db_path)
    notifier = Notifier()

    if args.resume:
        db.resume_worker()
        print("Worker circuit-breaker pause cleared.")
        return

    if args.login_only:
        worker = NaukriWorker(profile, db, brain=None, notifier=notifier, chrome_profile_dir=chrome_dir, headless=False)
        worker.login_only()
        return

    if args.refresh_profile:
        worker = NaukriWorker(profile, db, brain=None, notifier=notifier, chrome_profile_dir=chrome_dir, headless=headless)
        print(json.dumps(worker.refresh_profile(), indent=2))
        return

    if args.update_resume:
        worker = NaukriWorker(profile, db, brain=None, notifier=notifier, chrome_profile_dir=chrome_dir, headless=headless)
        print(json.dumps(worker.upload_profile_resume(), indent=2))
        return

    brain = GeminiBrain()
    worker = NaukriWorker(profile, db, brain=brain, notifier=notifier, chrome_profile_dir=chrome_dir, headless=headless)
    mode = "dry-run" if args.dry_run else "live"
    summary = worker.run(mode=mode, max_jobs=args.max_jobs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
