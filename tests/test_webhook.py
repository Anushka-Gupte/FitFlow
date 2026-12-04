"""Tests for the FastAPI POST /telegram/webhook endpoint."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
from conftest import RecordingFakeBot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

from app.bot import messages
from app.bot.handlers import build_telegram_application
from app.main import create_app

WEBHOOK_SECRET = "test-super-secret-token"


def _private_text_payload(chat_id: int, text: str, update_id: int = 1) -> dict[str, Any]:
    message_dict: dict[str, Any] = {
        "message_id": update_id,
        "date": int(datetime.now(UTC).timestamp()),
        "chat": {"id": chat_id, "type": "private"},
        "from": {"id": chat_id, "is_bot": False, "first_name": "Tester"},
        "text": text,
    }
    if text.startswith("/"):
        command_token = text.split()[0]
        message_dict["entities"] = [
            {"type": "bot_command", "offset": 0, "length": len(command_token)}
        ]
    return {
        "update_id": update_id,
        "message": message_dict,
    }


async def test_webhook_rejects_missing_and_bad_secret(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    fastapi_app = create_app(telegram_app=ptb_app, webhook_secret=WEBHOOK_SECRET)

    async with fastapi_app.router.lifespan_context(fastapi_app):
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp_missing = await client.post(
                "/telegram/webhook", json=_private_text_payload(101, "/help")
            )
            assert resp_missing.status_code == 403

            resp_bad = await client.post(
                "/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": "wrong-secret"},
                json=_private_text_payload(101, "/help"),
            )
            assert resp_bad.status_code == 403

    assert fake_bot.sent_messages == []


async def test_webhook_valid_secret_and_ignored_update_types(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    fastapi_app = create_app(telegram_app=ptb_app, webhook_secret=WEBHOOK_SECRET)
    headers = {"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET}

    async with fastapi_app.router.lifespan_context(fastapi_app):
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Valid private /help message
            resp_ok = await client.post(
                "/telegram/webhook",
                headers=headers,
                json=_private_text_payload(202, "/help", update_id=1),
            )
            assert resp_ok.status_code == 200
            assert len(fake_bot.sent_messages) == 1
            assert fake_bot.sent_messages[0]["text"] == messages.HELP_TEXT

            # Ignored: group message
            group_payload = {
                "update_id": 2,
                "message": {
                    "message_id": 2,
                    "date": int(datetime.now(UTC).timestamp()),
                    "chat": {"id": -500, "type": "group", "title": "Fitness Group"},
                    "from": {"id": 202, "is_bot": False, "first_name": "Tester"},
                    "text": "/help",
                },
            }
            resp_group = await client.post(
                "/telegram/webhook", headers=headers, json=group_payload
            )
            assert resp_group.status_code == 200

            # Ignored: photo message (no text)
            photo_payload = {
                "update_id": 3,
                "message": {
                    "message_id": 3,
                    "date": int(datetime.now(UTC).timestamp()),
                    "chat": {"id": 202, "type": "private"},
                    "from": {"id": 202, "is_bot": False, "first_name": "Tester"},
                    "photo": [
                        {
                            "file_id": "abc",
                            "file_unique_id": "u1",
                            "width": 100,
                            "height": 100,
                        }
                    ],
                },
            }
            resp_photo = await client.post(
                "/telegram/webhook", headers=headers, json=photo_payload
            )
            assert resp_photo.status_code == 200

            # Ignored: edited message
            edited_payload = {
                "update_id": 4,
                "edited_message": {
                    "message_id": 1,
                    "date": int(datetime.now(UTC).timestamp()),
                    "edit_date": int(datetime.now(UTC).timestamp()),
                    "chat": {"id": 202, "type": "private"},
                    "from": {"id": 202, "is_bot": False, "first_name": "Tester"},
                    "text": "/help",
                },
            }
            resp_edited = await client.post(
                "/telegram/webhook", headers=headers, json=edited_payload
            )
            assert resp_edited.status_code == 200

    # Only the valid private /help message produced a reply.
    assert len(fake_bot.sent_messages) == 1


async def test_webhook_returns_200_even_when_handler_raises() -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = ApplicationBuilder().bot(fake_bot).updater(None).build()

    async def crashing_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        raise RuntimeError("Simulated handler failure")

    ptb_app.add_handler(CommandHandler("boom", crashing_handler))
    fastapi_app = create_app(telegram_app=ptb_app, webhook_secret=WEBHOOK_SECRET)

    async with fastapi_app.router.lifespan_context(fastapi_app):
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/telegram/webhook",
                headers={"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET},
                json=_private_text_payload(303, "/boom", update_id=10),
            )
            assert resp.status_code == 200
