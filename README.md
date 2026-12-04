# FitFlow

## What it is

FitFlow is a multi-agent adaptive fitness coaching system delivered through a Telegram bot. It generates weekly workout plans grounded in each user's goals, equipment, availability windows, and recovery check-ins, validates every plan deterministically in Python code before saving or showing it, adapts plans when workouts are missed or life changes, explains every change from computed facts, and runs a weekly review cycle.

## Architecture

```
Telegram User
     |
     v
POST /telegram/webhook  (FastAPI: app/main.py)
     |  1. Secret header check (X-Telegram-Bot-Api-Secret-Token -> 403 on failure)
     |  2. Filter to private text messages & callback queries
     |  3. Idempotency (processed_updates INSERT ... ON CONFLICT DO NOTHING)
     |  4. Safety red-flag bypass + per-chat sliding-window RateLimiter
     v
python-telegram-bot Handlers  (app/bot/handlers.py, onboarding.py)
     |
     +---> Events table (PostgreSQL) ---> EventDispatcher (per-user lock)
     |                                           |
     |                                           v
     |                                    LangGraph Orchestrator (app/orchestrator/graph.py)
     |                                      - Context Agent   (app/agents/context_agent.py)
     |                                      - Recovery Agent  (app/agents/recovery_agent.py)
     |                                      - Planner Agent   (app/agents/planner_agent.py)
     |                                      - Explainer Agent (app/agents/explainer_agent.py)
     |                                      - Deterministic Validator (app/core/validator.py)
     |                                           |
     |                                           v
     |                                    Groq API (AsyncGroq, JSON mode + Pydantic schemas)
     |
     +---> APScheduler (app/scheduler/jobs.py: daily check-ins, session prompts, 23:59 missed check,
     |                  Sunday weekly review, Monday pending-plan nudge)
     |
     +---> PostgreSQL (SQLAlchemy 2.0 async + psycopg 3 + Alembic)
```

## Requirements

- Python 3.11+ (tested on Python 3.13.5)
- PostgreSQL 15+ (Neon PostgreSQL or local PostgreSQL)
- A Telegram bot token from `@BotFather`
- A Groq API key

## Setup

Create a virtual environment, install FitFlow with dev dependencies, and create `.env`:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
Copy-Item .env.example .env
```

Fill in the required values in `.env` before starting the server.

## Environment variables

| Variable | Description | Where to get it | Optional? |
| --- | --- | --- | --- |
| `TELEGRAM_BOT_TOKEN` | Bot API token used by `python-telegram-bot` | Telegram `@BotFather` | Required |
| `TELEGRAM_WEBHOOK_SECRET` | Secret token verified in `X-Telegram-Bot-Api-Secret-Token` | Generate a random string (e.g. `python -c "import secrets; print(secrets.token_urlsafe(32))"`) | Required |
| `PUBLIC_BASE_URL` | Public HTTPS base URL where Telegram posts webhook updates | Your reverse proxy, tunnel, or hosting provider | Required |
| `GROQ_API_KEY` | API key for Groq LLM calls (`AsyncGroq`) | Groq Console (`console.groq.com`) | Required |
| `GROQ_MODEL` | Groq model identifier (e.g. `llama-3.3-70b-versatile`) | Groq Console model list | Required |
| `DATABASE_URL` | Main PostgreSQL connection string (`postgresql+psycopg://...`) | Neon dashboard (pooled URL) or local PostgreSQL | Required |
| `DIRECT_DATABASE_URL` | Direct (non-pooled) PostgreSQL URL used by Alembic migrations | Neon dashboard (direct URL) | Optional (leave blank if not using a pooler) |
| `DEFAULT_TIMEZONE` | Fallback IANA timezone name for new users (e.g. `UTC`, `Asia/Kolkata`) | IANA timezone database | Required |
| `TEST_DATABASE_URL` | Separate PostgreSQL database URL used exclusively by `pytest` and the simulation | Separate Neon branch or local test database | Optional at runtime; required to run tests or simulation |

## Databases

FitFlow uses two separate PostgreSQL databases:

- **Main database (`DATABASE_URL`):** stores real user data.
- **Test database (`TEST_DATABASE_URL`):** used exclusively by `pytest` and the simulation harness. The test fixtures drop and recreate the `public` schema and truncate tables between tests, protected by a safety guard (`validate_test_database_url` in `tests/conftest.py`) that refuses to run if `TEST_DATABASE_URL` matches `DATABASE_URL` or `DIRECT_DATABASE_URL` (comparing normalized Neon endpoints with `-pooler` stripped).

**Performance note:** Running the test suite or the 20-user/4-week simulation against a **remote** database (such as Neon over the internet) is slow because each test truncates tables and runs many round-trips. Pointing `TEST_DATABASE_URL` at a **local** PostgreSQL instance makes tests and simulations much faster.

## Migrations

Alembic runs against `DIRECT_DATABASE_URL` (use the direct, non-pooled URL for Neon so transactional DDL and enum updates succeed). Never run Alembic against `TEST_DATABASE_URL` by hand — the test suite applies `alembic upgrade head` automatically inside its safety-guarded fixture.

```powershell
# Apply migrations to your main database (not verified against production)
.\.venv\Scripts\alembic.exe upgrade head
```

## Running the server

Start the FastAPI server with Uvicorn `(not verified)`:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000
```

Health check endpoint: `GET /health` returns `{"status": "ok"}`.

## Connecting Telegram

Expose port `8000` over HTTPS (for example with a tunnel matching `PUBLIC_BASE_URL`) and register the webhook with your secret token `(not verified)`:

```powershell
curl -X POST "https://api.telegram.org/bot<TELEGRAM_BOT_TOKEN>/setWebhook" `
  -H "Content-Type: application/json" `
  -d '{"url": "<PUBLIC_BASE_URL>/telegram/webhook", "secret_token": "<TELEGRAM_WEBHOOK_SECRET>"}'
```

## Commands

- `/start` — Start or resume onboarding (includes the medical disclaimer)
- `/plan` — View your active (and upcoming next-week) workout plan
- `/today` — View today's scheduled workout or rest day
- `/history` — View the 5 most recent plan changes with a Details button
- `/restrictions` — View or remove active exercise and muscle-group restrictions
- `/help` — Show available commands and the medical disclaimer
- `/settings` — Placeholder for future settings management

## Running tests

The default `pytest` run executes all unit and integration tests (excluding tests marked `slow`):

```powershell
.\.venv\Scripts\pytest.exe -v
```

To run the full 20-user, 4-week simulation test marked `slow`:

```powershell
.\.venv\Scripts\pytest.exe -m slow -v
```

To run the linter:

```powershell
.\.venv\Scripts\ruff.exe check .
```

## Running the simulation

The simulation runs the real orchestrator, scheduler job functions, deterministic validator, and Telegram handlers against a fake clock, fake Telegram bot, and deterministic fake LLMs:

```powershell
.\.venv\Scripts\python.exe -m tests.simulation.run --users 20 --weeks 4 --seed 42
```

This writes `simulation_report.json` and prints a Markdown summary. It is slow against a remote PostgreSQL database and fast against a local one.

**Real-LLM quality mode (costs Groq API tokens):** requires `--yes`, is capped at 3 users and 2 weeks, and stops with a partial report at `--max-calls` (default 150) `(not verified)`:

```powershell
.\.venv\Scripts\python.exe -m tests.simulation.run --users 3 --weeks 2 --seed 42 --real-llm --yes --max-calls 150
```

## Logging

FitFlow uses Python's standard `logging` configured in `app/core/logging_setup.py` to emit one JSON object per line on `stdout` at `LOG_LEVEL = INFO`.

- **Logged:** `ts` (UTC ISO 8601), `level`, `logger`, `event` (from a fixed 16-event allowlist such as `webhook_received`, `update_duplicate`, `rate_limited`, `agent_call`, `validator_result`, `safety_flag`, `app_error`), numeric IDs (`chat_id`, `user_id`, `update_id`, `plan_version_id`, `event_id`, `change_log_id`), and structured metadata (`error_type`, `where` as `module:function:line`, `violation_codes`, `phrase_count`).
- **Never logged:** user message text, free text, names, profile fields, exercise names, bot tokens, webhook secret, API keys, database URLs, LLM prompts, LLM outputs, exception messages, or tracebacks.

## Safety behaviour

- Every `/start` and `/help` reply includes the medical disclaimer.
- During onboarding, medical limitations trigger a medical clearance gate before continuing.
- In chat, deterministic red-flag phrase matching (`find_chat_red_flags`: sharp pain, severe pain, chest pain, trouble breathing, dizziness, fainting, numbness) immediately pauses all proactive training activity (`users.safety_paused = true`), skips LLM calls and orchestrator runs, bypasses the per-chat rate limiter so a flooded chat can never block a safety pause, and requires the user to tap **I'm okay to continue** to resume.

## Known limits

- Single-process only: the APScheduler job store, per-user event locks, and sliding-window rate limiter live in memory (no Redis or multi-worker coordination).
- Supports at most one workout session per calendar day and plans at most one week ahead.
- English-only message templates and red-flag detection (with basic Hinglish support in the Context Agent).
- No web dashboard, charts, or `/settings` editor yet.
