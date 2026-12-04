"""Phase 8 traffic tests: idempotency, rate limiting, webhook order, and medical disclaimer."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from conftest import RecordingFakeBot, make_text_update
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.bot import messages, onboarding
from app.bot.handlers import build_telegram_application
from app.core.rate_limit import RateLimiter
from app.core.rules import (
    PROCESSED_UPDATES_RETENTION_DAYS,
    RATE_LIMIT_IDLE_EVICT_SECONDS,
    RATE_LIMIT_MESSAGES,
)
from app.db import repositories as repo
from app.db.models import ProcessedUpdate
from app.main import create_app

WEBHOOK_SECRET = "phase8-test-secret"


def _msg_payload(chat_id: int, text: str, update_id: int) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "message_id": update_id,
        "date": 1700000000 + update_id,
        "chat": {"id": chat_id, "type": "private"},
        "from": {"id": chat_id, "is_bot": False, "first_name": "Tester"},
        "text": text,
    }
    if text.startswith("/"):
        cmd = text.split()[0]
        msg["entities"] = [{"type": "bot_command", "offset": 0, "length": len(cmd)}]
    return {"update_id": update_id, "message": msg}


def _cb_payload(chat_id: int, data: str, update_id: int) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "callback_query": {
            "id": f"cb-{update_id}",
            "from": {"id": chat_id, "is_bot": False, "first_name": "Tester"},
            "chat_instance": "test-inst",
            "data": data,
            "message": {
                "message_id": update_id,
                "date": 1700000000 + update_id,
                "chat": {"id": chat_id, "type": "private"},
                "text": "prompt",
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Idempotency (Test 2) & Webhook Order (Test 4)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_idempotency_concurrency_rebuild_retention_and_webhook_order(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    now_holder = [datetime(2026, 5, 18, 12, 0, tzinfo=UTC)]
    now_fn = lambda tz: now_holder[0].astimezone(ZoneInfo(tz))  # noqa: E731
    headers = {"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET}

    # Seed one old processed_updates row (older than retention) and one recent row
    async with db_session_factory() as session:
        await repo.record_processed_update(
            session,
            10001,
            received_at=now_holder[0] - timedelta(days=PROCESSED_UPDATES_RETENTION_DAYS + 1),
        )
        await repo.record_processed_update(
            session,
            10002,
            received_at=now_holder[0] - timedelta(hours=1),
        )
        await session.commit()

    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=now_fn,
    )
    limiter = RateLimiter(now_fn=lambda: now_holder[0])
    fastapi_app = create_app(
        telegram_app=ptb_app,
        webhook_secret=WEBHOOK_SECRET,
        rate_limiter=limiter,
    )

    async with fastapi_app.router.lifespan_context(fastapi_app):
        # Startup pruning deleted row older than retention and kept newer row
        async with db_session_factory() as session:
            ids = set((await session.execute(select(ProcessedUpdate.update_id))).scalars().all())
        assert 10001 not in ids
        assert 10002 in ids

        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Webhook order: bad secret -> 403 before DB is touched!
            r_403 = await client.post(
                "/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": "nope"},
                json=_msg_payload(8201, "/help", update_id=20001),
            )
            assert r_403.status_code == 403
            async with db_session_factory() as session:
                ids_after_403 = set(
                    (await session.execute(select(ProcessedUpdate.update_id))).scalars().all()
                )
            assert 20001 not in ids_after_403

            # Same update_id twice -> processed once, returns 200, duplicate not counted by limiter
            r1 = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8201, "/help", update_id=20002),
            )
            r2 = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8201, "/help", update_id=20002),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            assert len(fake_bot.sent_messages) == 1
            assert len(limiter._windows[8201]) == 1

            # Two concurrent identical updates -> processed once
            c1, c2 = await asyncio.gather(
                client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json=_msg_payload(8201, "/help", update_id=20003),
                ),
                client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json=_msg_payload(8201, "/help", update_id=20003),
                ),
            )
            assert c1.status_code == 200 and c2.status_code == 200
            assert len(fake_bot.sent_messages) == 2

            # Different update_id -> both process
            r3 = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8201, "/help", update_id=20004),
            )
            assert r3.status_code == 200
            assert len(fake_bot.sent_messages) == 3

    # Rebuilt Application still rejects already-processed update_id=20002
    fake_bot2 = RecordingFakeBot()
    ptb_app2 = build_telegram_application(
        bot=fake_bot2,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=now_fn,
    )
    fastapi_app2 = create_app(telegram_app=ptb_app2, webhook_secret=WEBHOOK_SECRET)
    async with fastapi_app2.router.lifespan_context(fastapi_app2):
        transport2 = httpx.ASGITransport(app=fastapi_app2)
        async with httpx.AsyncClient(transport=transport2, base_url="http://test") as client:
            r_dup = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8201, "/help", update_id=20002),
            )
            assert r_dup.status_code == 200
            assert fake_bot2.sent_messages == []


# ---------------------------------------------------------------------------
# 2. Rate limiter unit & webhook integration (Test 3)
# ---------------------------------------------------------------------------


def test_rate_limiter_sliding_window_notice_independence_and_eviction() -> None:
    now = [datetime(2026, 5, 18, 12, 0, 0, tzinfo=UTC)]
    rl = RateLimiter(now_fn=lambda: now[0])

    # 20 pass, 21st blocked with notice, 22nd blocked silently
    for _ in range(RATE_LIMIT_MESSAGES):
        allowed, notice = rl.check(100)
        assert allowed is True and notice is False

    allowed, notice = rl.check(100)
    assert allowed is False and notice is True

    allowed, notice = rl.check(100)
    assert allowed is False and notice is False

    # Independent chat 200 is not affected
    allowed_other, notice_other = rl.check(200)
    assert allowed_other is True and notice_other is False

    # After 61 seconds, window slides open again
    now[0] += timedelta(seconds=61)
    allowed_after, notice_after = rl.check(100)
    assert allowed_after is True and notice_after is False

    # Fill again to test notice re-arming after notice interval
    for _ in range(RATE_LIMIT_MESSAGES - 1):
        assert rl.check(100) == (True, False)
    assert rl.check(100) == (False, True)  # notice interval elapsed -> new notice!

    # Idle chat 200 evicted after RATE_LIMIT_IDLE_EVICT_SECONDS
    now[0] += timedelta(seconds=RATE_LIMIT_IDLE_EVICT_SECONDS + 5)
    rl.check(300)
    assert rl.tracked_chat_count() == 1


@pytest.mark.asyncio
async def test_rate_limiter_webhook_callback_and_red_flag_bypass(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    now = [datetime(2026, 5, 18, 12, 0, 0, tzinfo=UTC)]
    now_fn = lambda tz: now[0].astimezone(ZoneInfo(tz))  # noqa: E731
    headers = {"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET}

    async with db_session_factory() as session:
        user = await repo.create_user(
            session, telegram_chat_id=8301, timezone="UTC", onboarding_complete=True
        )
        await session.commit()
        uid = user.id

    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=now_fn,
    )
    limiter = RateLimiter(now_fn=lambda: now[0])
    fastapi_app = create_app(
        telegram_app=ptb_app,
        webhook_secret=WEBHOOK_SECRET,
        rate_limiter=limiter,
    )

    async with fastapi_app.router.lifespan_context(fastapi_app):
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Send 20 /help messages (all pass)
            for idx in range(1, RATE_LIMIT_MESSAGES + 1):
                r = await client.post(
                    "/telegram/webhook",
                    headers=headers,
                    json=_msg_payload(8301, "/help", update_id=30000 + idx),
                )
                assert r.status_code == 200

            assert len(fake_bot.sent_messages) == RATE_LIMIT_MESSAGES

            # 21st text -> rate limited, gets 1 notice, returns 200
            r21 = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8301, "/help", update_id=30021),
            )
            assert r21.status_code == 200
            assert fake_bot.sent_messages[-1]["text"] == messages.RATE_LIMIT_NOTICE_TEXT

            # 22nd text within interval -> dropped silently
            count_before_22 = len(fake_bot.sent_messages)
            r22 = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8301, "/help", update_id=30022),
            )
            assert r22.status_code == 200
            assert len(fake_bot.sent_messages) == count_before_22

            # Blocked callback -> answered with alert and nothing processed
            r_cb = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_cb_payload(8301, "plan:details:1", update_id=30023),
            )
            assert r_cb.status_code == 200
            assert fake_bot.answered_callbacks[-1]["show_alert"] is True
            assert (
                fake_bot.answered_callbacks[-1]["text"]
                == messages.RATE_LIMIT_CALLBACK_ALERT_TEXT
            )

            # Red-flag message BYPASSES rate limiter and still applies safety pause!
            r_rf = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_msg_payload(8301, "I have chest pain right now", update_id=30024),
            )
            assert r_rf.status_code == 200

    async with db_session_factory() as session:
        refreshed = await repo.get_user_by_id(session, uid)
        assert refreshed is not None and refreshed.safety_paused is True


# ---------------------------------------------------------------------------
# 3. Medical disclaimer on /start (all 4 branches) and /help (Test 5)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_medical_disclaimer_in_start_all_branches_and_help(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    await ptb_app.initialize()
    try:
        # 1. /help includes disclaimer exactly once
        await ptb_app.process_update(make_text_update(fake_bot, 8400, "/help", update_id=1))
        help_text = fake_bot.sent_messages[-1]["text"]
        assert help_text.count(messages.MEDICAL_DISCLAIMER_TEXT) == 1

        # 2. /start for NEW user
        b_new = len(fake_bot.sent_messages)
        await ptb_app.process_update(make_text_update(fake_bot, 8401, "/start", update_id=2))
        joined_new = "\n".join(m["text"] for m in fake_bot.sent_messages[b_new:])
        assert joined_new.count(messages.MEDICAL_DISCLAIMER_TEXT) == 1

        # 3. /start for RESUMING user
        b_res = len(fake_bot.sent_messages)
        await ptb_app.process_update(make_text_update(fake_bot, 8401, "/start", update_id=3))
        joined_res = "\n".join(m["text"] for m in fake_bot.sent_messages[b_res:])
        assert joined_res.count(messages.MEDICAL_DISCLAIMER_TEXT) == 1

        # 4. /start for STOPPED user
        async with db_session_factory() as session:
            u = await repo.get_user_by_telegram_chat_id(session, 8401)
            assert u is not None
            await repo.update_user_onboarding(
                session, u.id, onboarding_step=onboarding.STEP_STOPPED, onboarding_complete=False
            )
            await session.commit()
        b_stop = len(fake_bot.sent_messages)
        await ptb_app.process_update(make_text_update(fake_bot, 8401, "/start", update_id=4))
        joined_stop = "\n".join(m["text"] for m in fake_bot.sent_messages[b_stop:])
        assert joined_stop.count(messages.MEDICAL_DISCLAIMER_TEXT) == 1

        # 5. /start for COMPLETED user
        async with db_session_factory() as session:
            u = await repo.get_user_by_telegram_chat_id(session, 8401)
            assert u is not None
            await repo.update_user_onboarding(
                session, u.id, onboarding_step=onboarding.STEP_DONE, onboarding_complete=True
            )
            await session.commit()
        b_done = len(fake_bot.sent_messages)
        await ptb_app.process_update(make_text_update(fake_bot, 8401, "/start", update_id=5))
        joined_done = "\n".join(m["text"] for m in fake_bot.sent_messages[b_done:])
        assert joined_done.count(messages.MEDICAL_DISCLAIMER_TEXT) == 1
    finally:
        await ptb_app.shutdown()
