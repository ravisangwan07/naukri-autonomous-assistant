# Naukri.com Autonomous Job Search & Evening Assistant

An autonomous, safety-first job search assistant for **Naukri.com** powered by **Playwright**, **Google Gemini (`google-genai`)**, **SQLite**, **APScheduler**, and **Telegram**.

---

## Key Features
- **No Credential Automation:** Uses a persistent Chromium profile (`./data/chrome_profile`). You log in manually once (including OTP/CAPTCHA), and the worker reuses your session cookies.
- **Keyword Search + Recommended Jobs:** Searches your configured keywords/locations *and* scans your personalized Naukri **Recommended Jobs** feed (`mnjuser/recommendedjobs`) so relevant roles with different titles aren't missed.
- **Structured AI JD Scoring:** Uses the official `google-genai` SDK (`gemini-3.5-flash-lite` by default) with Pydantic JSON schemas (`response_schema`) to score every job description (`0–100`) against your resume and dealbreakers.
- **Zero-Hallucination Screening Q&A:** Answers Naukri's screening chatbot questions **strictly** from verified facts in `profile.json`:
  - Listed skills without an explicit duration fall back to `default_years_for_listed_skills` (if configured).
  - Unverified/missing skills or facts return `confidence="low"`, skip submitting the application, and log the question for your evening digest.
- **Anti-Ban & Safety Guardrails:**
  - Hard daily application cap (`limits.daily_application_cap`) + per-run cap (`limits.max_applies_per_run`) enforced in `data/jobs.db`.
  - Randomized human-like delays (`3–8` seconds) between clicks and page loads.
  - Native Naukri apply only (`#apply-button`) — automatically skips external company-site redirects.
- **Daily Profile Refresher:** Automatically refreshes your Naukri Resume Headline every morning (`09:45 AM IST`) so your profile stays marked as recently updated.
- **Laptop Sleep & Late-Boot Catch-Up:** Built-in catch-up scheduler (`main.py`) automatically runs missed tasks in priority order (`profile refresh → live job pass → evening briefing`) whenever you boot or wake up your laptop late.
- **Circuit Breaker & Telegram Alerts:** If core Naukri DOM selectors fail `3` times in a row, the worker pauses automatically, persists state in `data/jobs.db`, and sends an urgent Telegram alert.

---

## Project Structure

```text
.
├── .env.example              # Environment variable template (copy to .env)
├── .gitignore                # Excludes .env, .venv/, data/chrome_profile/, data/*.db, logs
├── GEMINI.md                 # Engineering & safety rules for AI coding agents
├── README.md                 # Setup and usage guide
├── main.py                   # APScheduler runner + wake/boot catch-up logic
├── naukri-assistant.service  # Sample Linux systemd user service file
├── profile.example.json      # Candidate profile, search keywords, limits & schedule template
├── requirements.txt          # Python dependencies
├── src/
│   ├── __init__.py
│   ├── database.py           # SQLite persistence (deduplication, daily caps, Q&A, errors)
│   ├── gemini_brain.py       # Gemini JD scorer, zero-hallucination Q&A, summary generator
│   ├── naukri_worker.py      # Playwright automation (--login-only, --dry-run, --live, --refresh-profile)
│   └── notifier.py           # Telegram Bot API sender + local markdown fallback (data/reports/)
└── tests/
    └── test_suite.py         # Automated unit & live integration tests
```

---

## Step-by-Step Setup (Copy & Paste)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ravisangwan07/naukri-autonomous-assistant.git
cd naukri-autonomous-assistant

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
```

### 2. Configure `.env` (API Keys & Telegram)
Copy the template file and open it in an editor:
```bash
cp .env.example .env
nano .env
```
Fill in your values:
- **`GEMINI_API_KEY`**: Get one from [Google AI Studio](https://aistudio.google.com/apikey).
- **`GEMINI_MODEL`**: Default is `gemini-3.5-flash-lite`.
- **`TELEGRAM_BOT_TOKEN`**: Message `@BotFather` on Telegram → `/newbot` → copy the HTTP API token.
- **`TELEGRAM_CHAT_ID`**: Send a message to your new bot, then check `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` (or message `@userinfobot`) to grab your numeric chat ID.

### 3. Customize `profile.json`
Copy the template file and edit `profile.json` with your own resume text, skills, CTC, notice period, search keywords, locations, limits, and schedule:
```bash
cp profile.example.json profile.json
nano profile.json
```
Key sections to review:
- `candidate`: Name, experience, `current_ctc_lpa`, `expected_ctc_lpa`, `notice_period_days`, `skills`, `skill_experience`, `default_years_for_listed_skills`, `full_resume_text`, `additional_facts`.
- `search`: `keywords`, `locations`, `experience_years`, `freshness_days`, `include_recommended_jobs`, `dealbreakers`.
- `limits`: `daily_application_cap` (e.g. `50`), `max_applies_per_run` (e.g. `25`), `min_match_score` (e.g. `75`), `min_delay_seconds` (`3.0`), `max_delay_seconds` (`8.0`).
- `schedule`: `timezone` (`Asia/Kolkata`), `days_of_week` (`mon-sat`), `profile_refresh_time` (`09:45`), `daytime_runs`, `evening_briefing_time` (`19:30`).

### 4. Run Automated Tests
Run offline unit tests:
```bash
.venv/bin/python -m unittest tests.test_suite -v
```
*(Optional)* Run with live Gemini & Telegram verification:
```bash
RUN_LIVE_TESTS=1 .venv/bin/python -m unittest tests.test_suite -v
```

### 5. One-Time Manual Naukri Login
Launch the headed Chromium browser and log into Naukri manually (complete OTP/CAPTCHA if prompted). Once your profile/homepage loads, close the browser window:
```bash
.venv/bin/python -m src.naukri_worker --login-only
```
Your session cookies are saved in `./data/chrome_profile/`.

### 6. Verify with Dry Run & Profile Refresh
Test scoring up to 5 live jobs **without** clicking Apply:
```bash
.venv/bin/python -m src.naukri_worker --dry-run
```
Test refreshing your Naukri profile timestamp:
```bash
.venv/bin/python -m src.naukri_worker --refresh-profile
```
Test sending today's Telegram briefing:
```bash
.venv/bin/python main.py --briefing-now
```

---

## Running Continuously

### Option A: Auto-Start on Linux Boot/Login (`systemd --user` — Recommended)
This keeps the scheduler running even if you close every terminal and restarts automatically on reboot or crash.

Run from inside your project folder (automatically inserts your current directory path):
```bash
mkdir -p ~/.config/systemd/user data
sed "s|/home/ravi-sangwan/Desktop/AI-ML/naukri-autonomous-assistant|$(pwd)|g" naukri-assistant.service > ~/.config/systemd/user/naukri-assistant.service
systemctl --user daemon-reload
systemctl --user enable --now naukri-assistant.service
```

Check status & live logs anytime:
```bash
systemctl --user status naukri-assistant.service
tail -n 40 -f data/scheduler.log
```

Stop or restart the service:
```bash
systemctl --user restart naukri-assistant.service
systemctl --user stop naukri-assistant.service
```

### Option B: Manual Foreground / Background Run
Run in the foreground:
```bash
.venv/bin/python -u main.py
```
Or detach in the background for the current session:
```bash
mkdir -p data
setsid -f .venv/bin/python -u main.py > data/scheduler.log 2>&1 < /dev/null
```

---

## Useful One-Line Commands & Troubleshooting

- **Run a single live pass right now:**
  ```bash
  .venv/bin/python main.py --run-now
  ```
- **Check today's applied / skipped counts in SQLite:**
  ```bash
  .venv/bin/python -c "import sqlite3; c=sqlite3.connect('data/jobs.db'); print(c.execute(\"SELECT status, COUNT(*) FROM jobs WHERE applied_date=date('now','+5 hours','+30 minutes') GROUP BY status\").fetchall())"
  ```
- **Resume after a 3x selector circuit-breaker pause:**
  If Naukri changes its DOM and pauses the worker (sending a Telegram alert), update selectors if needed and clear the pause flag:
  ```bash
  .venv/bin/python -m src.naukri_worker --resume
  ```
- **Re-authenticate if Naukri session cookies expire:**
  ```bash
  .venv/bin/python -m src.naukri_worker --login-only
  ```
