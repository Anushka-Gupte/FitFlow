"""Pytest fixtures and test database isolation guard."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import pytest_asyncio
from alembic.config import Config
from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool
from telegram import Bot, Chat, Message, Update
from telegram import User as TelegramUser

from alembic import command
from app.db.models import Base
from app.db.session import create_async_db_engine, create_db_engine

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def normalize_neon_host(hostname: str) -> str:
    """Normalize a Neon hostname by stripping '-pooler' from the first DNS label."""
    host = hostname.strip().lower()
    if not host:
        return ""
    labels = host.split(".")
    if labels[0].endswith("-pooler"):
        labels[0] = labels[0][: -len("-pooler")]
    return ".".join(labels)


def validate_test_database_url(
    test_url: str | None,
    database_url: str | None,
    direct_database_url: str | None = None,
) -> str:
    """Validate TEST_DATABASE_URL so tests can never touch the production database.

    Never includes URLs or credentials in error messages.
    """
    cleaned_test = (test_url or "").strip()
    if not cleaned_test:
        raise RuntimeError(
            "Test database guard failed [missing_test_database_url]: "
            "TEST_DATABASE_URL must be set to run database tests."
        )

    if not cleaned_test.startswith("postgresql+psycopg://"):
        raise RuntimeError(
            "Test database guard failed [invalid_scheme]: "
            "TEST_DATABASE_URL must start with 'postgresql+psycopg://'."
        )

    cleaned_db = (database_url or "").strip()
    cleaned_direct = (direct_database_url or "").strip()

    if cleaned_db and cleaned_test == cleaned_db:
        raise RuntimeError(
            "Test database guard failed [matches_database_url]: "
            "TEST_DATABASE_URL must differ from DATABASE_URL."
        )

    if cleaned_direct and cleaned_test == cleaned_direct:
        raise RuntimeError(
            "Test database guard failed [matches_direct_database_url]: "
            "TEST_DATABASE_URL must differ from DIRECT_DATABASE_URL."
        )

    parsed_test = urlparse(cleaned_test)
    test_db_name = parsed_test.path.lstrip("/").lower()
    test_endpoint = normalize_neon_host(parsed_test.hostname or "")

    if "test" in test_db_name:
        return cleaned_test

    if cleaned_db:
        db_endpoint = normalize_neon_host(urlparse(cleaned_db).hostname or "")
        if test_endpoint == db_endpoint:
            raise RuntimeError(
                "Test database guard failed [same_endpoint_as_database_url]: "
                "TEST_DATABASE_URL targets the same normalized host/Neon endpoint as "
                "DATABASE_URL and its database name does not contain 'test'."
            )

    if cleaned_direct:
        direct_endpoint = normalize_neon_host(urlparse(cleaned_direct).hostname or "")
        if test_endpoint == direct_endpoint:
            raise RuntimeError(
                "Test database guard failed [same_endpoint_as_direct_database_url]: "
                "TEST_DATABASE_URL targets the same normalized host/Neon endpoint as "
                "DIRECT_DATABASE_URL and its database name does not contain 'test'."
            )

    return cleaned_test


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """Load and validate TEST_DATABASE_URL before any DB engine or connection is created."""
    load_dotenv(override=False)
    return validate_test_database_url(
        test_url=os.getenv("TEST_DATABASE_URL"),
        database_url=os.getenv("DATABASE_URL"),
        direct_database_url=os.getenv("DIRECT_DATABASE_URL"),
    )


@pytest.fixture(scope="session")
def migrated_test_db(test_database_url: str) -> str:
    """Reset the test database to an empty schema and run `alembic upgrade head`."""
    sync_engine = create_db_engine(test_database_url, poolclass=NullPool)
    try:
        with sync_engine.begin() as conn:
            conn.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
    finally:
        sync_engine.dispose()

    alembic_ini = Path(__file__).resolve().parent.parent / "alembic.ini"
    alembic_cfg = Config(str(alembic_ini))
    alembic_cfg.attributes["database_url"] = test_database_url
    command.upgrade(alembic_cfg, "head")
    return test_database_url


@pytest_asyncio.fixture
async def db_session(migrated_test_db: str) -> AsyncIterator[AsyncSession]:
    """Provide an isolated AsyncSession starting from clean tables for each test."""
    engine = create_async_db_engine(migrated_test_db, poolclass=NullPool)
    table_names = ", ".join(table.name for table in Base.metadata.sorted_tables)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))

        session_factory = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        async with session_factory() as session:
            yield session
            await session.rollback()
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session_factory(
    migrated_test_db: str,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide a clean-table async_sessionmaker for end-to-end bot/webhook tests."""
    engine = create_async_db_engine(migrated_test_db, pool_size=2, max_overflow=2)
    table_names = ", ".join(table.name for table in Base.metadata.sorted_tables)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))

        yield async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
    finally:
        await engine.dispose()


class RecordingFakeBot(Bot):
    """Recording fake Telegram Bot that never makes network requests."""

    def __init__(self) -> None:
        super().__init__(token="123456:FAKE_TEST_TOKEN")
        self._sent_messages: list[dict[str, Any]] = []
        self._edited_markups: list[dict[str, Any]] = []
        self._answered_callbacks: list[dict[str, Any]] = []
        self._next_message_id = 100

    @property
    def sent_messages(self) -> list[dict[str, Any]]:
        return self._sent_messages

    @property
    def edited_markups(self) -> list[dict[str, Any]]:
        return self._edited_markups

    @property
    def answered_callbacks(self) -> list[dict[str, Any]]:
        return self._answered_callbacks

    async def initialize(self) -> None:
        self._initialized = True
        self._bot_user = TelegramUser(
            id=999999,
            first_name="FitFlowTestBot",
            is_bot=True,
            username="fitflow_test_bot",
        )

    async def shutdown(self) -> None:
        self._initialized = False

    async def _post(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Real Telegram API call attempted in test")

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        reply_markup: Any = None,
        **kwargs: Any,
    ) -> Message:
        self._next_message_id += 1
        record = {
            "message_id": self._next_message_id,
            "chat_id": int(chat_id),
            "text": text,
            "reply_markup": reply_markup,
        }
        self.sent_messages.append(record)
        msg = Message(
            message_id=self._next_message_id,
            date=datetime.now(UTC),
            chat=Chat(id=int(chat_id), type="private"),
            text=text,
            reply_markup=reply_markup,
        )
        msg.set_bot(self)
        return msg

    async def edit_message_reply_markup(
        self,
        chat_id: int | str | None = None,
        message_id: int | None = None,
        reply_markup: Any = None,
        **kwargs: Any,
    ) -> bool:
        self.edited_markups.append(
            {
                "chat_id": int(chat_id) if chat_id is not None else None,
                "message_id": message_id,
                "reply_markup": reply_markup,
            }
        )
        return True

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str | None = None,
        show_alert: bool = False,
        **kwargs: Any,
    ) -> bool:
        self.answered_callbacks.append(
            {
                "callback_query_id": callback_query_id,
                "text": text,
                "show_alert": show_alert,
            }
        )
        return True


def make_text_update(
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    update_id: int = 1,
    message_id: int = 1,
    chat_type: str = "private",
) -> Update:
    """Build a Telegram Update for a text message (including bot_command entity if applicable)."""
    message_dict: dict[str, Any] = {
        "message_id": message_id,
        "date": int(datetime.now(UTC).timestamp()),
        "chat": {"id": chat_id, "type": chat_type},
        "from": {"id": chat_id, "is_bot": False, "first_name": "TestUser"},
        "text": text,
    }
    if text.startswith("/"):
        command_token = text.split()[0]
        message_dict["entities"] = [
            {"type": "bot_command", "offset": 0, "length": len(command_token)}
        ]
    payload: dict[str, Any] = {
        "update_id": update_id,
        "message": message_dict,
    }
    update = Update.de_json(payload, bot)
    assert update is not None
    return update


def make_callback_update(
    bot: Bot,
    chat_id: int,
    data: str,
    *,
    update_id: int = 1,
    message_id: int = 50,
    callback_id: str = "cb-1",
    chat_type: str = "private",
) -> Update:
    """Build a Telegram Update for an inline keyboard callback query."""
    payload: dict[str, Any] = {
        "update_id": update_id,
        "callback_query": {
            "id": callback_id,
            "from": {"id": chat_id, "is_bot": False, "first_name": "TestUser"},
            "chat_instance": "test-instance",
            "data": data,
            "message": {
                "message_id": message_id,
                "date": int(datetime.now(UTC).timestamp()),
                "chat": {"id": chat_id, "type": chat_type},
                "text": "question",
            },
        },
    }
    update = Update.de_json(payload, bot)
    assert update is not None
    return update
