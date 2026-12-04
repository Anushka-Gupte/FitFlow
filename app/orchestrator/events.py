"""Orchestrator event types, atomic claiming, per-user locking, and dispatch."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import date, datetime
from typing import Any, Final

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from groq import AsyncGroq
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Bot

from app.bot import messages
from app.core.logging_setup import log_app_error
from app.db import repositories as repo
from app.orchestrator.graph import (
    AdaptationState,
    WeeklyReviewState,
    build_adaptation_graph,
    build_weekly_review_graph,
)

logger = logging.getLogger(__name__)

EVENT_WORKOUT_MISSED: Final[str] = "workout_missed"
EVENT_LOW_READINESS: Final[str] = "low_readiness"
EVENT_SAFETY_FLAG: Final[str] = "safety_flag"
EVENT_SCHEDULE_CHANGED: Final[str] = "schedule_changed"
EVENT_RESTRICTION_ADDED: Final[str] = "restriction_added"
EVENT_EQUIPMENT_CHANGED: Final[str] = "equipment_changed"
EVENT_MOVE_REQUESTED: Final[str] = "move_requested"
EVENT_WEEKLY_REVIEW_DUE: Final[str] = "weekly_review_due"

_MULTI_WEEK_EVENTS: Final[frozenset[str]] = frozenset(
    {EVENT_SCHEDULE_CHANGED, EVENT_RESTRICTION_ADDED, EVENT_EQUIPMENT_CHANGED}
)


class EventDispatcher:
    """In-process event dispatcher with per-user locking and tracked background tasks."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        bot: Bot,
        now_fn: Callable[[str], datetime],
        llm_client: AsyncGroq | None = None,
        llm_model: str | None = None,
        explainer_client: AsyncGroq | None = None,
        scheduler: AsyncIOScheduler | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.bot = bot
        self.now_fn = now_fn
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.explainer_client = explainer_client
        self.scheduler = scheduler
        self._user_locks: dict[int, asyncio.Lock] = {}
        self.background_tasks: set[asyncio.Task[Any]] = set()

    def _lock_for_user(self, user_id: int) -> asyncio.Lock:
        return self._user_locks.setdefault(user_id, asyncio.Lock())

    async def process_event(
        self, event_id: int
    ) -> AdaptationState | WeeklyReviewState | None:
        """Atomically claim and process a single event under the user's lock."""
        async with self.session_factory() as session:
            event = await repo.get_event_by_id(session, event_id)
            if event is None:
                return None
            user_id = event.user_id

        lock = self._lock_for_user(user_id)
        async with lock:
            async with self.session_factory() as session:
                claimed = await repo.claim_event(session, event_id)
                if claimed is None:
                    await session.rollback()
                    return None
                user = await repo.get_user_by_id(session, user_id)
                if user is not None and user.safety_paused:
                    await repo.mark_event_skipped(session, event_id, "safety_pause")
                    await session.commit()
                    return None
                chat_id = user.telegram_chat_id if user is not None else 0
                user_tz = user.timezone if user is not None else "UTC"
                event_type = claimed.type
                payload = dict(claimed.payload_json or {})
                await session.commit()

            try:
                if event_type == EVENT_WEEKLY_REVIEW_DUE:
                    compiled_weekly = build_weekly_review_graph(
                        session_factory=self.session_factory,
                        bot=self.bot,
                        now_fn=self.now_fn,
                        llm_client=self.llm_client,
                        llm_model=self.llm_model,
                        explainer_client=self.explainer_client,
                        scheduler=self.scheduler,
                        on_event_created=self.dispatch_event,
                    )
                    raw_res = await compiled_weekly.ainvoke(
                        WeeklyReviewState(
                            user_id=user_id,
                            chat_id=chat_id,
                            source_plan_version_id=payload.get("plan_version_id"),
                            repeat_previous_week=bool(
                                payload.get("repeat_previous_week", False)
                            ),
                        )
                    )
                    if isinstance(raw_res, WeeklyReviewState):
                        return raw_res
                    return WeeklyReviewState.model_validate(raw_res)

                compiled_graph = build_adaptation_graph(
                    session_factory=self.session_factory,
                    bot=self.bot,
                    now_fn=self.now_fn,
                    llm_client=self.llm_client,
                    llm_model=self.llm_model,
                    explainer_client=self.explainer_client,
                    scheduler=self.scheduler,
                    on_event_created=self.dispatch_event,
                )

                today_local = self.now_fn(user_tz).date()

                if event_type in _MULTI_WEEK_EVENTS:
                    async with self.session_factory() as session:
                        active_rows = await repo.list_active_plans_not_ended(
                            session, user_id, today_local
                        )
                    if not active_rows:
                        return None
                    last_state: AdaptationState | None = None
                    multiple = len(active_rows) > 1
                    for plan_row in active_rows:
                        week_label = (
                            f"Week of {plan_row.week_start_date.isoformat()}"
                            if multiple
                            else None
                        )
                        result = await compiled_graph.ainvoke(
                            AdaptationState(
                                event_id=event_id,
                                user_id=user_id,
                                chat_id=chat_id,
                                plan_version_id=plan_row.id,
                                week_label=week_label,
                            )
                        )
                        last_state = (
                            result
                            if isinstance(result, AdaptationState)
                            else AdaptationState.model_validate(result)
                        )
                    return last_state

                raw_date = (
                    payload.get("from_date")
                    if event_type == EVENT_MOVE_REQUESTED
                    else (payload.get("session_date") or payload.get("date"))
                )
                target_date = date.fromisoformat(raw_date) if raw_date else today_local
                async with self.session_factory() as session:
                    covering = await repo.get_active_plan_for_date(
                        session, user_id, target_date
                    )
                result = await compiled_graph.ainvoke(
                    AdaptationState(
                        event_id=event_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        plan_version_id=covering.id if covering is not None else None,
                    )
                )
                if isinstance(result, AdaptationState):
                    return result
                return AdaptationState.model_validate(result)
            except Exception as exc:
                log_app_error(logger, exc, event_id=event_id, user_id=user_id, chat_id=chat_id)
                async with self.session_factory() as session:
                    await repo.record_event_error(
                        session, event_id, f"{type(exc).__name__}: {exc}"
                    )
                    await session.commit()
                if chat_id:
                    await self.bot.send_message(
                        chat_id=chat_id, text=messages.ADAPTATION_ERROR_UNCHANGED_TEXT
                    )
                return None

    def dispatch_event(self, event_id: int) -> asyncio.Task[Any]:
        """Start processing event_id in the background and keep a strong task reference."""
        task = asyncio.create_task(self.process_event(event_id))
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)
        return task

    async def process_unprocessed_on_startup(self) -> list[int]:
        """Process all unprocessed events oldest first on application startup."""
        async with self.session_factory() as session:
            events = await repo.list_unprocessed_events(session)
        processed_ids: list[int] = []
        for event in events:
            await self.process_event(event.id)
            processed_ids.append(event.id)
        return processed_ids


_active_dispatcher: EventDispatcher | None = None


def set_active_dispatcher(dispatcher: EventDispatcher | None) -> None:
    """Register the active process-wide EventDispatcher."""
    global _active_dispatcher
    _active_dispatcher = dispatcher


def dispatch_event(event_id: int) -> asyncio.Task[Any] | None:
    """Dispatch an event through the active EventDispatcher (no-op if none registered)."""
    if _active_dispatcher is None:
        return None
    return _active_dispatcher.dispatch_event(event_id)
