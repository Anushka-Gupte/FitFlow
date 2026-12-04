"""APScheduler daily check-in, session prompt, and missed-session jobs."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Bot

from app.agents.schemas import Focus, WeeklyPlan
from app.bot import keyboards, messages
from app.core.rules import (
    MISSED_CHECK_TIME,
    SCHEDULER_MISFIRE_GRACE_SECONDS,
    SESSION_PROMPT_DELAY_MINUTES,
)
from app.db import repositories as repo
from app.db.models import PlanStatus, PlanVersion, Profile, User, WorkoutStatus

logger = logging.getLogger(__name__)
_weekly_review_locks: dict[int, asyncio.Lock] = {}


def _weekly_review_lock(user_id: int) -> asyncio.Lock:
    return _weekly_review_locks.setdefault(user_id, asyncio.Lock())


def checkin_job_id(user_id: int) -> str:
    return f"checkin:{user_id}"


def session_prompt_job_id(plan_version_id: int, session_date: date) -> str:
    return f"session_prompt:{plan_version_id}:{session_date.isoformat()}"


def missed_check_job_id(user_id: int) -> str:
    return f"missed_check:{user_id}"


def weekly_review_job_id(plan_version_id: int) -> str:
    return f"weekly_review:{plan_version_id}"


def plan_nudge_job_id(next_week_start: date, user_id: int) -> str:
    return f"plan_nudge:{next_week_start.isoformat()}:{user_id}"


def create_scheduler() -> AsyncIOScheduler:
    """Create an in-memory APScheduler AsyncIOScheduler (no persistent job store)."""
    return AsyncIOScheduler(
        job_defaults={
            "coalesce": True,
            "misfire_grace_time": SCHEDULER_MISFIRE_GRACE_SECONDS,
        }
    )


async def run_daily_checkin_job(
    user_id: int,
    *,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
) -> None:
    """Send the daily check-in prompt if today falls inside an active plan's week."""
    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        if user is None or user.safety_paused:
            return
        today = now_fn(user.timezone).date()
        plan_row = await repo.get_active_plan_for_date(session, user_id, today)
        if plan_row is None:
            return

        plan = WeeklyPlan.model_validate(plan_row.plan_json)

        existing_checkin = await repo.get_recovery_checkin_for_date(session, user_id, today)
        if existing_checkin is not None:
            return

        planned_session = next(
            (s for s in plan.sessions if s.date == today and s.focus != Focus.REST),
            None,
        )
        if planned_session is not None:
            text = messages.format_checkin_training_prompt(planned_session)
        else:
            text = messages.CHECKIN_REST_DAY_PROMPT

        await bot.send_message(
            chat_id=user.telegram_chat_id,
            text=text,
            reply_markup=keyboards.checkin_mood_keyboard(today),
        )


async def run_session_prompt_job(
    user_id: int,
    plan_version_id: int,
    session_date: date,
    *,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Ask the user whether they completed the scheduled session."""
    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        plan_row = await repo.get_plan_version_by_id(session, plan_version_id)
        if (
            user is None
            or user.safety_paused
            or plan_row is None
            or plan_row.status != PlanStatus.ACTIVE
        ):
            return

        existing_log = await repo.get_workout_log_for_session(
            session, plan_version_id, session_date
        )
        if existing_log is not None:
            return

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        planned_session = next(
            (s for s in plan.sessions if s.date == session_date and s.focus != Focus.REST),
            None,
        )
        if planned_session is None:
            return

        await bot.send_message(
            chat_id=user.telegram_chat_id,
            text=messages.format_session_log_prompt(planned_session),
            reply_markup=keyboards.session_log_status_keyboard(plan_version_id, session_date),
        )


async def run_missed_check_job(
    user_id: int,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
    target_date: date | None = None,
    on_event_created: Callable[[int], object] | None = None,
) -> bool:
    """Record a missed session and workout_missed event if unlogged. Returns True if inserted."""
    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        if user is None:
            return False
        check_date = target_date if target_date is not None else now_fn(user.timezone).date()
        plan_row = await repo.get_active_plan_for_date(session, user_id, check_date)
        if plan_row is None:
            return False

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        planned_session = next(
            (s for s in plan.sessions if s.date == check_date and s.focus != Focus.REST),
            None,
        )
        if planned_session is None:
            return False

        inserted = await repo.insert_workout_log_if_absent(
            session,
            user_id=user_id,
            plan_version_id=plan_row.id,
            session_date=check_date,
            status=WorkoutStatus.MISSED,
        )
        if inserted is None:
            await session.rollback()
            return False

        event = await repo.create_event(
            session,
            user_id=user_id,
            event_type="workout_missed",
            payload_json={
                "plan_version_id": plan_row.id,
                "session_date": check_date.isoformat(),
                "focus": planned_session.focus.value,
            },
            processed=False,
        )
        await session.commit()
        event_id = event.id

    if on_event_created is not None:
        on_event_created(event_id)
    return True


def schedule_user_jobs(
    scheduler: AsyncIOScheduler,
    *,
    user: User,
    profile: Profile | None,
    plan_row: PlanVersion,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
    on_event_created: Callable[[int], object] | None = None,
) -> None:
    """Register daily check-in, future session prompts, and 23:59 missed check for one user."""
    tz = ZoneInfo(user.timezone)
    now_local = now_fn(user.timezone)

    if profile is not None and profile.reminder_time is not None:
        scheduler.add_job(
            run_daily_checkin_job,
            trigger=CronTrigger(
                hour=profile.reminder_time.hour,
                minute=profile.reminder_time.minute,
                timezone=tz,
            ),
            id=checkin_job_id(user.id),
            replace_existing=True,
            misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            coalesce=True,
            kwargs={
                "user_id": user.id,
                "bot": bot,
                "session_factory": session_factory,
                "now_fn": now_fn,
            },
        )

    scheduler.add_job(
        run_missed_check_job,
        trigger=CronTrigger(
            hour=MISSED_CHECK_TIME.hour,
            minute=MISSED_CHECK_TIME.minute,
            timezone=tz,
        ),
        id=missed_check_job_id(user.id),
        replace_existing=True,
        misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
        coalesce=True,
        kwargs={
            "user_id": user.id,
            "session_factory": session_factory,
            "now_fn": now_fn,
            "on_event_created": on_event_created,
        },
    )

    plan = WeeklyPlan.model_validate(plan_row.plan_json)
    for planned_session in plan.sessions:
        if planned_session.focus == Focus.REST:
            continue
        session_start = datetime.combine(
            planned_session.date, planned_session.start_time, tzinfo=tz
        )
        prompt_dt = session_start + timedelta(
            minutes=planned_session.duration_min + SESSION_PROMPT_DELAY_MINUTES
        )
        if prompt_dt <= now_local:
            continue
        scheduler.add_job(
            run_session_prompt_job,
            trigger=DateTrigger(run_date=prompt_dt),
            id=session_prompt_job_id(plan_row.id, planned_session.date),
            replace_existing=True,
            misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
            coalesce=True,
            kwargs={
                "user_id": user.id,
                "plan_version_id": plan_row.id,
                "session_date": planned_session.date,
                "bot": bot,
                "session_factory": session_factory,
            },
        )

    if profile is not None and profile.reminder_time is not None:
        sunday_date = plan.week_start_date + timedelta(days=6)
        review_dt = datetime.combine(sunday_date, profile.reminder_time, tzinfo=tz)
        if review_dt > now_local:
            scheduler.add_job(
                run_weekly_review_job,
                trigger=DateTrigger(run_date=review_dt),
                id=weekly_review_job_id(plan_row.id),
                replace_existing=True,
                misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
                coalesce=True,
                kwargs={
                    "user_id": user.id,
                    "plan_version_id": plan_row.id,
                    "session_factory": session_factory,
                    "on_event_created": on_event_created,
                },
            )


async def run_weekly_review_job(
    user_id: int,
    plan_version_id: int,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    on_event_created: Callable[[int], object] | None = None,
) -> int | None:
    """Create and dispatch weekly_review_due once per plan version (respects safety_paused)."""
    lock = _weekly_review_lock(user_id)
    async with lock:
        async with session_factory() as session:
            user = await repo.get_user_by_id(session, user_id)
            if user is None or user.safety_paused:
                return None
            plan_row = await repo.get_plan_version_by_id(session, plan_version_id)
            if (
                plan_row is None
                or plan_row.user_id != user_id
                or plan_row.status != PlanStatus.ACTIVE
            ):
                return None

            already = await repo.has_event_for_plan_version(
                session, user_id, "weekly_review_due", plan_version_id
            )
            if already:
                return None

            next_week_start = plan_row.week_start_date + timedelta(days=7)
            later_version = await repo.get_latest_plan_version_for_week(
                session, user_id, next_week_start
            )
            if later_version is not None:
                return None

            event = await repo.create_event(
                session,
                user_id=user_id,
                event_type="weekly_review_due",
                payload_json={
                    "plan_version_id": plan_version_id,
                    "week_start_date": plan_row.week_start_date.isoformat(),
                },
                processed=False,
            )
            await session.commit()
            event_id = event.id

    if on_event_created is not None:
        on_event_created(event_id)
    return event_id


async def run_plan_nudge_job(
    user_id: int,
    next_week_start: date,
    *,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
) -> bool:
    """Send one Monday nudge if next week's plan is still pending approval."""
    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        if user is None or user.safety_paused:
            return False
        pending = await repo.get_pending_plan_version_for_week(
            session, user_id, next_week_start
        )
        if pending is None:
            return False
        chat_id = user.telegram_chat_id
        pending_id = pending.id

    await bot.send_message(
        chat_id=chat_id,
        text=messages.WEEKLY_PLAN_NUDGE_TEXT,
        reply_markup=keyboards.weekly_review_keyboard(pending_id, allow_repeat=False),
    )
    return True


def schedule_plan_nudge_job(
    scheduler: AsyncIOScheduler,
    *,
    user_id: int,
    next_week_start: date,
    reminder_time: time,
    timezone_name: str,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
) -> None:
    """Schedule a one-shot Monday nudge at reminder_time for a pending next-week plan."""
    tz = ZoneInfo(timezone_name)
    now_local = now_fn(timezone_name)
    nudge_dt = datetime.combine(next_week_start, reminder_time, tzinfo=tz)
    if nudge_dt <= now_local:
        return
    scheduler.add_job(
        run_plan_nudge_job,
        trigger=DateTrigger(run_date=nudge_dt),
        id=plan_nudge_job_id(next_week_start, user_id),
        replace_existing=True,
        misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
        coalesce=True,
        kwargs={
            "user_id": user_id,
            "next_week_start": next_week_start,
            "bot": bot,
            "session_factory": session_factory,
        },
    )


async def run_weekly_review_catchup_for_user(
    user_id: int,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
    on_event_created: Callable[[int], object] | None = None,
) -> int | None:
    """Create weekly_review_due if the user's latest active week ended within the last 7 days."""
    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        if user is None or user.safety_paused:
            return None
        profile = await repo.get_profile_by_user_id(session, user_id)
        active_plans = await repo.list_active_plans(session, user_id)
        if not active_plans:
            return None
        latest = active_plans[-1]
        now_local = now_fn(user.timezone)
        today_local = now_local.date()
        week_end = latest.week_start_date + timedelta(days=6)

        ended_recently = week_end < today_local and (today_local - week_end).days <= 7
        sunday_past_reminder = (
            week_end == today_local
            and profile is not None
            and profile.reminder_time is not None
            and now_local.time() >= profile.reminder_time
        )
        if not (ended_recently or sunday_past_reminder):
            return None
        latest_id = latest.id

    return await run_weekly_review_job(
        user_id,
        latest_id,
        session_factory=session_factory,
        on_event_created=on_event_created,
    )


async def rebuild_user_jobs(
    scheduler: AsyncIOScheduler,
    user_id: int,
    *,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
    on_event_created: Callable[[int], object] | None = None,
) -> None:
    """Remove and recreate a user's jobs for every active plan whose week has not ended."""
    for job in list(scheduler.get_jobs()):
        job_user_id = job.kwargs.get("user_id") if isinstance(job.kwargs, dict) else None
        if job.id == missed_check_job_id(user_id) or (
            job_user_id == user_id
            and (
                job.id.startswith("session_prompt:")
                or job.id.startswith("weekly_review:")
            )
        ):
            scheduler.remove_job(job.id)

    async with session_factory() as session:
        user = await repo.get_user_by_id(session, user_id)
        if user is None or user.safety_paused:
            return
        today_local = now_fn(user.timezone).date()
        active_plans = await repo.list_active_plans_not_ended(
            session, user_id, today_local
        )
        if not active_plans:
            return
        profile = await repo.get_profile_by_user_id(session, user_id)

    for plan_row in active_plans:
        schedule_user_jobs(
            scheduler,
            user=user,
            profile=profile,
            plan_row=plan_row,
            bot=bot,
            session_factory=session_factory,
            now_fn=now_fn,
            on_event_created=on_event_created,
        )


async def rebuild_jobs_and_catch_up(
    scheduler: AsyncIOScheduler,
    *,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    now_fn: Callable[[str], datetime],
    on_event_created: Callable[[int], object] | None = None,
) -> None:
    """Rebuild all active-plan user jobs from DB and run missed-session + weekly-review catch-up."""
    async with session_factory() as session:
        active_entries = await repo.list_active_plans_with_users(session)

    seen_users: set[int] = set()
    for user, profile, plan_row in active_entries:
        seen_users.add(user.id)
        if not user.safety_paused:
            schedule_user_jobs(
                scheduler,
                user=user,
                profile=profile,
                plan_row=plan_row,
                bot=bot,
                session_factory=session_factory,
                now_fn=now_fn,
                on_event_created=on_event_created,
            )

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        today_local = now_fn(user.timezone).date()
        last_catchup_date = min(
            today_local - timedelta(days=1),
            plan.week_start_date + timedelta(days=6),
        )
        curr = plan.week_start_date
        while curr <= last_catchup_date:
            await run_missed_check_job(
                user.id,
                session_factory=session_factory,
                now_fn=now_fn,
                target_date=curr,
                on_event_created=on_event_created,
            )
            curr += timedelta(days=1)

    for uid in sorted(seen_users):
        await run_weekly_review_catchup_for_user(
            uid,
            session_factory=session_factory,
            now_fn=now_fn,
            on_event_created=on_event_created,
        )
