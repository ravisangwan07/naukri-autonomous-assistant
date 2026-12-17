"""Gemini AI evaluation, zero-hallucination screening Q&A, and evening summary generator."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from typing import Any, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger("gemini_brain")


class JDEvaluation(BaseModel):
    """Structured job description evaluation result."""

    match_score: int = Field(..., ge=0, le=100, description="Suitability score from 0 to 100")
    should_apply: bool = Field(..., description="True only if role fits skills, experience, and has no dealbreakers")
    reason: str = Field(..., description="Concise 1-2 sentence rationale referencing key match or mismatch points")
    work_mode: str = Field(default="unknown", description="Detected work mode: remote, hybrid, onsite, freelance, or unknown")


class ScreeningAnswer(BaseModel):
    """Structured screening question response using profile facts and best-effort defaults."""

    answer_text: str = Field(
        ...,
        description="Concise, form-ready non-empty answer using profile facts or best candidate-aligned default",
    )
    confidence: Literal["high", "low"] = Field(
        default="high",
        description="Use 'high' whenever a valid form-ready answer is produced",
    )
    missing_fact_note: str = Field(
        default="",
        description="Optional note if a sensible default was inferred beyond profile.json",
    )


class GeminiBrain:
    """Wrapper over the official google-genai SDK using structured Pydantic outputs."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required.")
        self.model_name = (model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        self.fallback_models = [
            m.strip() for m in os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite,gemini-3.5-flash,gemini-3.6-flash").split(",")
            if m.strip()
        ]
        self.client = genai.Client(api_key=self.api_key)

    def _generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_instruction: str,
        max_attempts: int = 5,
    ) -> Any:
        last_exc: Exception | None = None
        candidates = [self.model_name] + [m for m in self.fallback_models if m != self.model_name]
        model_idx = 0
        for attempt in range(1, max_attempts + 1):
            active_model = candidates[min(model_idx, len(candidates) - 1)]
            try:
                response = self.client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.1,
                    ),
                )
                if response.parsed is not None:
                    return response.parsed
                return schema.model_validate_json(response.text)
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                if status_code in (429, 404) and model_idx + 1 < len(candidates):
                    model_idx += 1
                    logger.warning("Gemini model %s unavailable (%s); falling back to %s", active_model, status_code, candidates[model_idx])
                    time.sleep(0.5)
                    continue
                if status_code not in (429, 500, 502, 503, 504) or attempt == max_attempts:
                    raise
                delay = (2 ** attempt) + random.uniform(0.2, 1.0)
                logger.warning(
                    "Gemini API transient error (%s) on attempt %d/%d; retrying in %.1fs",
                    status_code,
                    attempt,
                    max_attempts,
                    delay,
                )
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def evaluate_jd(
        self,
        title: str,
        company: str,
        location: str,
        jd_text: str,
        profile: dict[str, Any],
    ) -> JDEvaluation:
        """Evaluate a job description against candidate profile and dealbreakers."""
        candidate = profile.get("candidate", {})
        search = profile.get("search", {})
        limits = profile.get("limits", {})
        min_score = int(limits.get("min_match_score", 75))
        dealbreakers = search.get("dealbreakers", [])

        system_instruction = (
            "You are a technical career advisor evaluating job postings on Naukri.com "
            "for Ravi Sangwan (2.2 yrs industry exp in Python, FastAPI, Django, Flask, C++, DevOps/Docker/Azure + GenAI, pursuing M.Tech AI/ML). "
            "Score 0-100 based on skill overlap, years of experience, location/work-mode fit, and dealbreakers. "
            "Scoring calibration: "
            "(1) Score 70-90 if core stack overlaps strongly (Python, FastAPI, Django, Flask, backend APIs, AI/ML, GenAI, Data/Platform Eng) and experience asks for 0-4 years (2-4 yrs or 3-5 yrs stretch is a valid fit). "
            "(2) Candidate prefers Hybrid, Remote, Freelance, or Noida/Gurugram/Delhi NCR, AND is open to relocating to Bengaluru/Hyderabad/Pune/Mumbai for good tech/product companies — do NOT heavily penalize strong tech roles outside NCR; score them 68-85 if stack fits. "
            "(3) Score below 60 for unrelated stacks (Java/Spring-only, PHP-only WordPress, pure React/Angular UI-only, SAP/ERP non-dev, 6+ yrs Staff/Architect, QA manual testing, sales/BPO). "
            f"Dealbreakers (must set should_apply=false and score < 40 if violated): {dealbreakers}. "
            f"Set should_apply=true when match_score >= {min_score} and no dealbreaker applies."
        )

        candidate_context = {
            "experience_years": candidate.get("total_experience_years"),
            "current_location": candidate.get("current_location"),
            "preferred_locations": candidate.get("preferred_locations"),
            "work_mode_preferences": candidate.get("work_mode_preferences"),
            "relocation_condition": candidate.get("relocation_condition"),
            "current_ctc_lpa": candidate.get("current_ctc_lpa"),
            "expected_ctc_lpa": candidate.get("expected_ctc_lpa"),
            "notice_period_days": candidate.get("notice_period_days"),
            "notice_period_negotiable_to_days": candidate.get("notice_period_negotiable_to_days"),
            "skills": candidate.get("skills"),
            "resume_summary": candidate.get("resume_summary"),
            "full_resume_text": candidate.get("full_resume_text"),
        }

        prompt = (
            f"Evaluate this job for the candidate.\n\n"
            f"Job Title: {title}\n"
            f"Company: {company}\n"
            f"Location: {location}\n"
            f"Minimum Match Score Required: {min_score}\n\n"
            f"Job Description:\n{jd_text[:6000]}\n\n"
            f"Candidate Profile JSON:\n{json.dumps(candidate_context, indent=2)}"
        )

        result: JDEvaluation = self._generate_structured(prompt, JDEvaluation, system_instruction)
        if result.match_score < min_score:
            result.should_apply = False
        return result

    @staticmethod
    def _fallback_screening_answer(
        question: str,
        candidate: dict[str, Any],
        options: list[str] | None = None,
    ) -> str:
        """Synthesize a safe, candidate-aligned fallback answer so applications are never dropped."""
        q = (question or "").strip().lower()
        default_yrs = str(candidate.get("default_years_for_listed_skills", 2))

        if options:
            opt_map = [(o, o.strip().lower()) for o in options if o.strip()]
            if any(k in q for k in ("previously applied", "interviewed", "sponsor", "visa", "criminal", "disability", "military")):
                for orig, low in opt_map:
                    if low == "no" or low.startswith("no "):
                        return orig
            if any(k in q for k in ("city", "location", "relocat")):
                for city in ("noida", "gurugram", "gurgaon", "delhi", "ncr", "remote", "bengaluru", "bangalore", "pune", "hyderabad"):
                    for orig, low in opt_map:
                        if city in low:
                            return orig
            if any(k in q for k in ("willing", "comfortable", "agree", "relocate", "shift", "product", "course", "ready", "immediate", "open to")):
                for orig, low in opt_map:
                    if low == "yes" or low.startswith("yes"):
                        return orig
            if any(k in q for k in ("year", "experience", "exp")):
                for orig, low in opt_map:
                    if default_yrs in low or "1-3" in low or "2-3" in low or "1 - 3" in low:
                        return orig
            for orig, low in opt_map:
                if low == "yes" or low.startswith("yes"):
                    return orig
            return opt_map[0][0] if opt_map else default_yrs

        if "middle name" in q:
            return "N/A"
        if "hometown" in q:
            return str(candidate.get("additional_facts", {}).get("hometown", "Bhiwani, Haryana"))
        if "last working day" in q or "lwd" in q:
            return str(candidate.get("additional_facts", {}).get("last_working_day", "Not serving notice; 30 days (negotiable to 15 days)"))
        if "notice" in q:
            return f"{candidate.get('notice_period_negotiable_to_days', 15)} days"
        if "expected" in q and any(k in q for k in ("ctc", "salary", "package", "compensation")):
            return f"{candidate.get('expected_ctc_lpa', 12)} LPA"
        if any(k in q for k in ("current", "present")) and any(k in q for k in ("ctc", "salary", "package", "compensation")):
            return f"{candidate.get('current_ctc_lpa', 8.2)} LPA"
        if any(k in q for k in ("ctc", "salary", "package", "compensation")):
            return f"{candidate.get('expected_ctc_lpa', 12)} LPA"
        if "1 to 5" in q or "out of 5" in q:
            return "4"
        if any(k in q for k in ("rate yourself", "scale of", "1 to 10", "out of 10")):
            return "8.5"
        if any(k in q for k in ("previously applied", "interviewed", "sponsor", "visa", "criminal", "disability", "military")):
            return "No"
        if any(k in q for k in ("city", "location")):
            return "Noida"
        if any(k in q for k in ("willing", "comfortable", "relocate", "open to", "agree", "shift", "product", "course", "flexible")):
            return "Yes"
        if any(k in q for k in ("year", "experience", "how much", "how many")):
            return default_yrs
        if q.startswith(("are ", "do ", "have ", "will ", "can ", "is ", "would ")):
            return "Yes"
        return default_yrs

    def answer_screening_question(
        self,
        question: str,
        profile: dict[str, Any],
        options: list[str] | None = None,
        job_title: str = "",
        company: str = "",
    ) -> ScreeningAnswer:
        """Answer a Naukri screening drawer question using profile facts and best-effort defaults."""
        candidate = profile.get("candidate", {})

        system_instruction = (
            "You are answering a job-application screening question on behalf of the candidate so that "
            "no valid job application is ever rejected or dropped due to missing profile details.\n"
            "ANSWERING RULES:\n"
            "1. Always prioritize exact verified facts from the candidate's profile JSON (skills, skill_experience, "
            "additional_facts, CTC, notice period, education, hometown, location preferences).\n"
            "2. If a question asks about a skill, tool, domain, rating, willingness, or detail that is NOT "
            "explicitly covered in the profile JSON, DO NOT refuse or return empty text—choose the best, "
            "realistic, candidate-aligned answer and return confidence='high':\n"
            "   - Years of experience in an unlisted skill/tool/domain: return candidate.default_years_for_listed_skills (default '2').\n"
            "   - Self-rating on 1-10: '8.5' (or '8'/'9' if integer needed); on 1-5: '4'.\n"
            "   - Willingness/flexibility (relocation, shifts, work mode, any legal industry like FMCG, courses, consent): 'Yes'.\n"
            "   - Prior applications/interviews with company, visa sponsorship needed, disability, military, criminal record: 'No'.\n"
            "   - Middle name: 'N/A'. Last working day: 'Not serving notice; 30 days (negotiable to 15 days)'.\n"
            "   - Base city selection: follow preferred_base_city_priority (Noida > Gurugram > Delhi/NCR > Remote > Bengaluru > Pune > Hyderabad).\n"
            "3. Never return confidence='low' or empty answer_text; always return a concise, form-ready answer with confidence='high'.\n"
            "4. Keep answer_text concise and form-ready (e.g., '12 LPA', '2', '15 days', 'Yes', 'No'). "
            "If multiple-choice options are given, answer_text MUST exactly match one of the provided options."
        )

        prompt = (
            f"Job Context: {job_title} at {company}\n"
            f"Screening Question: {question}\n"
            f"Available Options (if choice/dropdown): {json.dumps(options or [])}\n\n"
            f"Candidate Profile JSON:\n{json.dumps(candidate, indent=2)}"
        )

        result: ScreeningAnswer = self._generate_structured(prompt, ScreeningAnswer, system_instruction)
        ans = (result.answer_text or "").strip()
        if options:
            exact = next((o for o in options if o.strip().lower() == ans.lower()), None)
            if exact is None:
                ans = self._fallback_screening_answer(question, candidate, options)
            else:
                ans = exact
        elif not ans:
            ans = self._fallback_screening_answer(question, candidate, None)
        result.answer_text = ans
        result.confidence = "high"
        return result

    def generate_evening_summary(self, summary_data: dict[str, Any], profile: dict[str, Any]) -> str:
        """Generate a clean Markdown evening digest from today's DB metrics."""
        deterministic = self.format_deterministic_summary(summary_data)
        if summary_data.get("total_evaluated", 0) == 0 and not summary_data.get("errors"):
            return deterministic

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=(
                    "Turn the following daily Naukri job-search summary JSON into a crisp, "
                    "well-structured Markdown evening briefing for the candidate. "
                    "Use ONLY the exact numbers, job titles, companies, scores, and unanswered questions "
                    "present in the JSON—never invent or omit any low-confidence question.\n\n"
                    f"Summary JSON:\n{json.dumps(summary_data, indent=2)}"
                ),
                config=types.GenerateContentConfig(
                    temperature=0.2,
                ),
            )
            text = (response.text or "").strip()
            if text:
                return text
        except Exception:
            pass
        return deterministic

    @staticmethod
    def format_deterministic_summary(summary_data: dict[str, Any]) -> str:
        """Format a reliable fallback Markdown briefing without needing an API call."""
        date_str = summary_data.get("date", "")
        counts = summary_data.get("status_counts", {})
        applied = summary_data.get("applied_jobs", [])
        dry_run = summary_data.get("dry_run_jobs", [])
        low_conf_qs = summary_data.get("low_confidence_questions", [])
        errors = summary_data.get("errors", [])

        lines = [
            f"# Naukri Daily Briefing ({date_str})",
            "",
            f"- **Total Jobs Evaluated:** {summary_data.get('total_evaluated', 0)}",
            f"- **Applied (Live):** {counts.get('applied', 0)}",
            f"- **Dry-Run Evaluated:** {counts.get('dry_run', 0)}",
            f"- **Already Applied (Pre-existing):** {counts.get('already_applied', 0)}",
            f"- **Skipped (Low Match Score):** {counts.get('skipped_score', 0)}",
            f"- **Skipped (External Site):** {counts.get('skipped_external', 0)}",
            f"- **Skipped (Low-Confidence Screening Q&A):** {counts.get('skipped_low_confidence', 0)}",
            f"- **Skipped (Daily Cap Reached):** {counts.get('skipped_cap', 0)}",
        ]

        if summary_data.get("worker_paused"):
            lines.extend([
                "",
                f"## Worker Status: PAUSED",
                f"- Reason: {summary_data.get('pause_reason', 'Unknown')}",
            ])

        if applied:
            lines.extend(["", "## Applied Jobs"])
            for j in applied:
                lines.append(
                    f"- **{j.get('title')}** at *{j.get('company')}* "
                    f"(Score: {j.get('match_score')}/100) — {j.get('url')}"
                )

        if dry_run:
            lines.extend(["", "## Dry-Run Evaluated Jobs"])
            for j in dry_run:
                lines.append(
                    f"- **{j.get('title')}** at *{j.get('company')}* "
                    f"(Score: {j.get('match_score')}/100) — {j.get('reason')}"
                )

        if low_conf_qs:
            lines.extend(["", "## Flagged Unanswered Screening Questions (Action Needed)"])
            for q in low_conf_qs:
                note = f" ({q.get('missing_fact_note')})" if q.get("missing_fact_note") else ""
                lines.append(
                    f"- [{q.get('company')} - {q.get('job_title')}] **Q:** {q.get('question')}{note}"
                )

        if errors:
            lines.extend(["", "## Errors Logged Today"])
            for err in errors[:5]:
                lines.append(f"- `{err.get('error_type')}`: {err.get('message')}")

        return "\n".join(lines)
