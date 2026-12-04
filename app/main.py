"""FastAPI application entrypoint, Telegram webhook endpoint, and scheduler lifespan."""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Header, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Update
from telegram.constants import ChatType
from telegram.ext import Application, ContextTypes

from app.bot import messages
from app.bot.handlers import build_telegram_application
from app.config import get_settings
from app.core.logging_setup import log_app_error, log_event, setup_logging
from app.core.rate_limit import RateLimiter
from app.core.rules import PROCESSED_UPDATES_RETENTION_DAYS
from app.core.safety import find_chat_red_flags
from app.db import repositories as repo
from app.orchestrator.events import EventDispatcher, set_active_dispatcher
from app.scheduler.jobs import create_scheduler, rebuild_jobs_and_catch_up

logger = logging.getLogger(__name__)


def _should_process_update(update: Update | None) -> bool:
    """Return True only for private-chat text messages or private-chat callback queries."""
    if update is None:
        return False
    if update.message is not None:
        return (
            update.message.chat.type == ChatType.PRIVATE
            and update.message.text is not None
        )
    if update.callback_query is not None:
        chat = update.effective_chat
        return chat is not None and chat.type == ChatType.PRIVATE
    return False


def _update_type_label(update: Update) -> str:
    if update.message is not None:
        return "message"
    if update.callback_query is not None:
        return "callback_query"
    return "other"


async def _log_ptb_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log unhandled exceptions raised inside python-telegram-bot handlers."""
    err = context.error
    chat_id: int | None = None
    update_id: int | None = None
    if isinstance(update, Update):
        update_id = update.update_id
        if update.effective_chat is not None:
            chat_id = update.effective_chat.id
    if err is not None:
        log_app_error(logger, err, chat_id=chat_id, update_id=update_id)


def create_app(
    *,
    telegram_app: Application | None = None,
    webhook_secret: str | None = None,
    scheduler: AsyncIOScheduler | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Create the FastAPI application with Telegram webhook and scheduler lifespan."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        setup_logging()

        if telegram_app is not None:
            ptb_app = telegram_app
            secret = (
                webhook_secret
                if webhook_secret is not None
                else get_settings().TELEGRAM_WEBHOOK_SECRET
            )
        else:
            settings = get_settings()
            ptb_app = build_telegram_application(
                token=settings.TELEGRAM_BOT_TOKEN,
                default_timezone=settings.DEFAULT_TIMEZONE,
            )
            secret = (
                webhook_secret
                if webhook_secret is not None
                else settings.TELEGRAM_WEBHOOK_SECRET
            )

        ptb_app.add_error_handler(_log_ptb_error)
        await ptb_app.initialize()

        now_fn_tz: Callable[[str], datetime] | None = ptb_app.bot_data.get("now_fn")
        utc_now_fn: Callable[[], datetime] = (
            (lambda: now_fn_tz("UTC")) if now_fn_tz is not None else (lambda: datetime.now(UTC))
        )
        active_rate_limiter = (
            rate_limiter if rate_limiter is not None else RateLimiter(now_fn=utc_now_fn)
        )

        session_factory: async_sessionmaker[AsyncSession] | None = ptb_app.bot_data.get(
            "session_factory"
        )
        if session_factory is not None:
            cutoff = utc_now_fn() - timedelta(days=PROCESSED_UPDATES_RETENTION_DAYS)
            async with session_factory() as session:
                await repo.prune_processed_updates(session, cutoff)
                await session.commit()

        active_scheduler: AsyncIOScheduler | None = None
        active_dispatcher: EventDispatcher | None = None
        if "session_factory" in ptb_app.bot_data and "now_fn" in ptb_app.bot_data:
            active_scheduler = (
                scheduler
                if scheduler is not None
                else ptb_app.bot_data.get("scheduler") or create_scheduler()
            )
            ptb_app.bot_data["scheduler"] = active_scheduler

            active_dispatcher = ptb_app.bot_data.get("event_dispatcher") or EventDispatcher(
                session_factory=ptb_app.bot_data["session_factory"],
                bot=ptb_app.bot,
                now_fn=ptb_app.bot_data["now_fn"],
                llm_client=ptb_app.bot_data.get("llm_client"),
                llm_model=ptb_app.bot_data.get("llm_model"),
                scheduler=active_scheduler,
            )
            ptb_app.bot_data["event_dispatcher"] = active_dispatcher
            set_active_dispatcher(active_dispatcher)

            await rebuild_jobs_and_catch_up(
                active_scheduler,
                bot=ptb_app.bot,
                session_factory=ptb_app.bot_data["session_factory"],
                now_fn=ptb_app.bot_data["now_fn"],
                on_event_created=active_dispatcher.dispatch_event,
            )
            active_scheduler.start()
            await active_dispatcher.process_unprocessed_on_startup()

        fastapi_app.state.telegram_app = ptb_app
        fastapi_app.state.webhook_secret = secret
        fastapi_app.state.scheduler = active_scheduler
        fastapi_app.state.event_dispatcher = active_dispatcher
        fastapi_app.state.rate_limiter = active_rate_limiter
        try:
            yield
        finally:
            set_active_dispatcher(None)
            if active_scheduler is not None and active_scheduler.running:
                active_scheduler.shutdown(wait=False)
            await ptb_app.shutdown()

    fastapi_app = FastAPI(title="FitFlow", lifespan=lifespan)

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok"}

    @fastapi_app.post("/telegram/webhook")
    async def telegram_webhook(
        request: Request,
        secret_token: str | None = Header(
            default=None, alias="X-Telegram-Bot-Api-Secret-Token"
        ),
    ) -> dict[str, bool]:
        """Receive and process Telegram webhook updates."""
        # 1. Secret check (403 before touching the database)
        expected_secret: str = getattr(
            request.app.state, "webhook_secret", None
        ) or (
            webhook_secret
            if webhook_secret is not None
            else get_settings().TELEGRAM_WEBHOOK_SECRET
        )
        if not secret_token or not hmac.compare_digest(secret_token, expected_secret):
            log_event(
                logger,
                "webhook_rejected",
                level=logging.WARNING,
                reason="invalid_secret",
            )
            raise HTTPException(status_code=403, detail="Invalid webhook secret")

        try:
            payload = await request.json()
            ptb_app: Application = request.app.state.telegram_app
            update = Update.de_json(payload, ptb_app.bot)

            # 2. Ignore unsupported update types (200)
            if not _should_process_update(update):
                return {"ok": True}
            assert update is not None

            chat_id = update.effective_chat.id if update.effective_chat is not None else None
            log_event(
                logger,
                "webhook_received",
                update_id=update.update_id,
                chat_id=chat_id,
                update_type=_update_type_label(update),
            )

            # 3. Idempotency (before rate limit and handlers)
            session_factory: async_sessionmaker[AsyncSession] | None = ptb_app.bot_data.get(
                "session_factory"
            )
            if session_factory is not None and update.update_id is not None:
                async with session_factory() as session:
                    inserted = await repo.record_processed_update(session, update.update_id)
                    await session.commit()
                if not inserted:
                    log_event(
                        logger,
                        "update_duplicate",
                        update_id=update.update_id,
                        chat_id=chat_id,
                    )
                    return {"ok": True}

            # 4. Rate limit (with safety exemption for red-flag text messages)
            if chat_id is not None:
                red_flags = (
                    find_chat_red_flags(update.message.text)
                    if update.message is not None and update.message.text is not None
                    else []
                )
                if red_flags:
                    log_event(
                        logger,
                        "safety_flag",
                        level=logging.WARNING,
                        chat_id=chat_id,
                        update_id=update.update_id,
                        phrase_count=len(red_flags),
                    )
                else:
                    limiter: RateLimiter = request.app.state.rate_limiter
                    allowed, should_notice = limiter.check(chat_id)
                    if not allowed:
                        log_event(
                            logger,
                            "rate_limited",
                            level=logging.WARNING,
                            chat_id=chat_id,
                            update_id=update.update_id,
                        )
                        if update.callback_query is not None:
                            await ptb_app.bot.answer_callback_query(
                                callback_query_id=update.callback_query.id,
                                text=messages.RATE_LIMIT_CALLBACK_ALERT_TEXT,
                                show_alert=True,
                            )
                        elif should_notice:
                            await ptb_app.bot.send_message(
                                chat_id=chat_id,
                                text=messages.RATE_LIMIT_NOTICE_TEXT,
                            )
                        return {"ok": True}

            # 5. Handlers
            await ptb_app.process_update(update)
        except Exception as exc:
            log_app_error(logger, exc)

        return {"ok": True}

    return fastapi_app


app = create_app()
