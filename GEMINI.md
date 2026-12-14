# GEMINI.md — Project Rules & Engineering Standards

This file documents mandatory architecture, safety, and coding rules for all future agent sessions working in this repository.

## 1. Google GenAI SDK Rules
- **Always** use the official `google-genai` SDK: `from google import genai` and `from google.genai import types`.
- **Never** use deprecated `google-generativeai` (`import google.generativeai`).
- **Always** use structured Pydantic outputs via `types.GenerateContentConfig(response_mime_type="application/json", response_schema=...)` for JD evaluation and screening Q&A.
- Read the model name from `GEMINI_MODEL` in `.env` (default: `gemini-3.5-flash-lite`).

## 2. Authentication & Anti-Ban Safety
- **Never** automate username/password login or bypass OTP/CAPTCHAs.
- Always use Playwright `launch_persistent_context` pointing to `./data/chrome_profile`.
- Enforce the daily application cap from `profile.json` (`limits.daily_application_cap`, default `20`) using SQLite counts before every application.
- Keep randomized human-like delays (`3` to `8` seconds by default) between page navigations and clicks.
- Only apply to native Naukri listings (`#apply-button`); skip external company-site redirect listings.

## 3. Best-Effort Screening Q&A Rule
- Gemini prioritizes verified facts in `profile.json` (`skills`, `skill_experience`, `additional_facts`, CTC, notice period, education).
- When a screening question asks for an unlisted skill/domain or preference not explicitly detailed in `profile.json`, Gemini chooses the best candidate-aligned default (`default_years_for_listed_skills`, `Yes`/`No` policy, base-city priority, deterministic fallback) and returns `confidence="high"` so applications are never dropped due to missing info.

## 4. Resilience & Circuit Breaker
- Maintain resilient selector fallbacks for Naukri DOM elements.
- If core Naukri DOM selectors fail `3` consecutive times (`max_consecutive_selector_failures`), pause the worker immediately, persist the failure state in `data/jobs.db`, and send an urgent Telegram alert.

## 5. Git & Secrets Security
- Never commit `.env`, `.venv/`, `data/chrome_profile/`, `data/*.db`, or `data/reports/`.
- Always check `git status` before committing to ensure no secrets or personal session files are staged.
