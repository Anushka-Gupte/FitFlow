"""Phase 8 logging tests: JSON format, event allowlist, zero PII/secrets, and error shape."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, time
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from conftest import RecordingFakeBot, make_text_update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

from app.agents.explainer_agent import generate_explanation
from app.bot.handlers import build_telegram_application
from app.core.logging_setup import ALLOWED_LOG_EVENTS, JsonLogFormatter, log_event
from app.db import repositories as repo
from app.db.models import AvailabilitySource, EquipmentItem, FitnessLevel, Goal, PlanStatus
from app.main import create_app


class _ListJsonHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(JsonLogFormatter())
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


def _attach_capture() -> _ListJsonHandler:
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    handler = _ListJsonHandler()
    app_logger.addHandler(handler)
    return handler


def _detach_capture(handler: _ListJsonHandler) -> None:
    logging.getLogger("app").removeHandler(handler)


@pytest.mark.asyncio
async def test_logging_json_format_allowlist_and_zero_pii_or_secrets(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    secret_sentinel = "SECRET-WEBHOOK-XYZ-999"
    api_key_sentinel = "gsk_API_KEY_SENTINEL_123"
    db_url_sentinel = "postgresql+psycopg://user:pass@secret-host/db"
    user_text_sentinel = "UNIQUE-ONBOARDING-LIMITATION-TEXT-777"
    red_flag_sentinel = "I have sharp pain and UNIQUE-REDFLAG-888"
    free_text_sentinel = "Move workout UNIQUE-FREETEXT-999"

    fake_bot = RecordingFakeBot()
    token_sentinel = fake_bot.token
    capture = _attach_capture()
    try:
        now_fn = lambda tz: datetime(2026, 5, 18, 9, 0, tzinfo=ZoneInfo(tz))  # noqa: E731
        ptb_app = build_telegram_application(
            bot=fake_bot,
            session_factory=db_session_factory,
            default_timezone="UTC",
            now_fn=now_fn,
        )
        fastapi_app = create_app(telegram_app=ptb_app, webhook_secret=secret_sentinel)
        headers = {"X-Telegram-Bot-Api-Secret-Token": secret_sentinel}

        async with fastapi_app.router.lifespan_context(fastapi_app):
            transport = httpx.ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Bad secret triggers webhook_rejected
                r_bad = await client.post(
                    "/telegram/webhook",
                    headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
                    json={"update_id": 1},
                )
                assert r_bad.status_code == 403

                # 2. Onboarding text with recognizable string
                await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json={
                        "update_id": 2,
                        "message": {
                            "message_id": 2,
                            "date": 1700000002,
                            "chat": {"id": 8101, "type": "private"},
                            "from": {"id": 8101, "is_bot": False, "first_name": "SecretName"},
                            "text": "/start",
                            "entities": [{"type": "bot_command", "offset": 0, "length": 6}],
                        },
                    },
                )
                await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json={
                        "update_id": 3,
                        "message": {
                            "message_id": 3,
                            "date": 1700000003,
                            "chat": {"id": 8101, "type": "private"},
                            "from": {"id": 8101, "is_bot": False, "first_name": "SecretName"},
                            "text": user_text_sentinel,
                        },
                    },
                )

                # 3. Seed an onboarded user and send red-flag + free-text change
                async with db_session_factory() as session:
                    u = await repo.create_user(
                        session,
                        telegram_chat_id=8102,
                        timezone="UTC",
                        onboarding_complete=True,
                    )
                    await repo.save_profile(
                        session,
                        u.id,
                        goal=Goal.STRENGTH,
                        level=FitnessLevel.INTERMEDIATE,
                        days_per_week=3,
                        session_length_min=45,
                        reminder_time=time(8, 0),
                    )
                    await repo.replace_user_equipment(session, u.id, [EquipmentItem.BODYWEIGHT])
                    await repo.replace_availability_rules(
                        session,
                        u.id,
                        [
                            {
                                "weekday": 0,
                                "start_time": time(7, 0),
                                "end_time": time(9, 0),
                                "source": AvailabilitySource.ONBOARDING,
                            }
                        ],
                    )
                    await repo.save_plan_version(
                        session,
                        user_id=u.id,
                        version_number=1,
                        week_start_date=date(2026, 5, 18),
                        status=PlanStatus.ACTIVE,
                        plan_json={"week_start_date": "2026-05-18", "sessions": []},
                        created_by_event="onboarding",
                    )
                    await session.commit()

                await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json={
                        "update_id": 4,
                        "message": {
                            "message_id": 4,
                            "date": 1700000004,
                            "chat": {"id": 8102, "type": "private"},
                            "from": {"id": 8102, "is_bot": False, "first_name": "SecretName"},
                            "text": red_flag_sentinel,
                        },
                    },
                )
                await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json={
                        "update_id": 5,
                        "message": {
                            "message_id": 5,
                            "date": 1700000005,
                            "chat": {"id": 8102, "type": "private"},
                            "from": {"id": 8102, "is_bot": False, "first_name": "SecretName"},
                            "text": free_text_sentinel,
                        },
                    },
                )

        # 4. Trigger agent_call failure log in generate_explanation (must not contain prompt text)
        class _BoomClient:
            def __init__(self) -> None:
                self.chat = SimpleNamespace(completions=self)

            async def create(self, **kwargs: Any) -> Any:
                raise RuntimeError(f"leaked {api_key_sentinel} and {db_url_sentinel}")

        await generate_explanation(
            facts={"trigger": "low_readiness", "prompt_secret": "PROMPT-SECRET-TEXT"},
            changes_lines=["Adjusted session."],
            constraint_ids=["muscle_recovery_48h"],
            fallback_summary="Summary.",
            fallback_why=["Why."],
            fallback_impact="Impact.",
            client=_BoomClient(),  # type: ignore[arg-type]
            model="fake-model",
        )

        # 5. Exception inside a handler logs app_error with only error_type and where
        bot_err = RecordingFakeBot()
        ptb_err = ApplicationBuilder().bot(bot_err).updater(None).build()

        async def _boom_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            raise ValueError("SECRET-EXCEPTION-MESSAGE-DO-NOT-LOG")

        ptb_err.add_handler(CommandHandler("crash", _boom_handler))
        err_app = create_app(telegram_app=ptb_err, webhook_secret=secret_sentinel)
        async with err_app.router.lifespan_context(err_app):
            transport = httpx.ASGITransport(app=err_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json=make_text_update(bot_err, 8103, "/crash", update_id=99).to_dict(),
                )
                assert resp.status_code == 200

        # Verify every single captured line!
        assert len(capture.lines) >= 5
        app_error_lines: list[dict[str, Any]] = []
        agent_call_lines: list[dict[str, Any]] = []

        for raw_line in capture.lines:
            parsed = json.loads(raw_line)
            assert set(parsed.keys()) >= {"ts", "level", "logger", "event"}
            assert parsed["event"] in ALLOWED_LOG_EVENTS

            # Ensure zero PII, secrets, or exception messages leaked
            for forbidden in (
                secret_sentinel,
                token_sentinel,
                api_key_sentinel,
                db_url_sentinel,
                user_text_sentinel,
                red_flag_sentinel,
                free_text_sentinel,
                "SecretName",
                "PROMPT-SECRET-TEXT",
                "SECRET-EXCEPTION-MESSAGE-DO-NOT-LOG",
                "Traceback",
            ):
                assert forbidden not in raw_line

            if parsed["event"] == "app_error":
                app_error_lines.append(parsed)
            if parsed["event"] == "agent_call":
                agent_call_lines.append(parsed)

        assert any(
            line.get("error_type") == "ValueError" and ":" in str(line.get("where", ""))
            for line in app_error_lines
        )
        assert any(
            line.get("agent") == "explainer" and line.get("success") is False
            for line in agent_call_lines
        )
    finally:
        _detach_capture(capture)


def test_log_event_rejects_unknown_event_name() -> None:
    with pytest.raises(ValueError, match="Unknown structured log event"):
        log_event(logging.getLogger("app.test"), "not_a_real_event")
