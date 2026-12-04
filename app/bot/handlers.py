"""Telegram command, button, text, and background plan delivery handlers."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from groq import AsyncGroq
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Bot, Update
from telegram.constants import ChatType
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from app.agents.context_agent import interpret_change, validate_context_update
from app.agents.llm_client import LLMCallError, LLMOutputError
from app.agents.planner_agent import (
    NoAvailabilitySlots,
    PlanGenerationFailed,
    generate_validated_plan,
    rules_to_slots,
)
from app.agents.schemas import (
    EquipmentType,
    Focus,
    Intensity,
    MuscleGroup,
    ScheduleOverrideData,
    WeeklyPlan,
)
from app.bot import keyboards, messages, onboarding
from app.config import get_settings
from app.core.diff import diff_plans
from app.core.logging_setup import log_event
from app.core.readiness import compute_readiness
from app.core.rules import (
    HISTORY_PAGE_SIZE,
    MAX_CLARIFICATION_ROUNDS,
    MAX_FREE_TEXT_CHARS,
    MISSED_LOOKBACK_DAYS,
    READINESS_LOW_THRESHOLD,
)
from app.core.safety import find_chat_red_flags
from app.core.validator import validate_plan
from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    EquipmentItem,
    Goal,
    Mood,
    PlanStatus,
    UserDecision,
    WorkoutStatus,
)
from app.db.session import get_async_session_factory
from app.orchestrator.events import (
    EVENT_EQUIPMENT_CHANGED,
    EVENT_LOW_READINESS,
    EVENT_MOVE_REQUESTED,
    EVENT_RESTRICTION_ADDED,
    EVENT_SAFETY_FLAG,
    EVENT_SCHEDULE_CHANGED,
    EVENT_WEEKLY_REVIEW_DUE,
    EVENT_WORKOUT_MISSED,
    EventDispatcher,
    dispatch_event,
)
from app.scheduler.jobs import (
    rebuild_user_jobs,
    run_weekly_review_catchup_for_user,
    schedule_user_jobs,
)

logger = logging.getLogger(__name__)

_PRIVATE_MESSAGE_FILTER = filters.ChatType.PRIVATE & ~filters.UpdateType.EDITED_MESSAGE


def _default_now_in_tz(tz_name: str) -> datetime:
    return datetime.now(ZoneInfo(tz_name))


def _is_private_chat(update: Update) -> bool:
    chat = update.effective_chat
    return chat is not None and chat.type == ChatType.PRIVATE


_EXERCISE_LOG_RE = re.compile(
    r"^\s*([0-9]+)\s*[xX\u00d7]\s*([0-9]+)"
    r"(?:\s*@\s*([0-9]+(?:\.[0-9])?)\s*(?:[kK][gG])?)?\s*$"
)

_VALID_CHECKIN_MUSCLES = frozenset(
    m.value for m in MuscleGroup if m != MuscleGroup.FULL_BODY
)
_VALID_SLEEP_HOURS = frozenset({"4.5", "5.5", "6.5", "7.5", "8.5"})


def parse_exercise_log_text(
    raw: str, *, allow_bodyweight_omission: bool
) -> tuple[int, int, float | None] | None:
    """Parse 'sets x reps @ kg' (with optional '@ kg' for bodyweight exercises)."""
    match = _EXERCISE_LOG_RE.fullmatch(raw)
    if not match:
        return None
    sets = int(match.group(1))
    reps = int(match.group(2))
    weight_str = match.group(3)
    if not (1 <= sets <= 10 and 1 <= reps <= 50):
        return None
    if weight_str is None:
        if not allow_bodyweight_omission:
            return None
        return sets, reps, None
    weight = float(weight_str)
    if not (0.0 <= weight <= 500.0):
        return None
    return sets, reps, weight


def _parse_plan_callback(data: str | None) -> tuple[str, int] | None:
    if not data:
        return None
    parts = data.split(":", 2)
    if len(parts) != 3 or parts[0] != "plan" or not parts[1] or not parts[2].isdigit():
        return None
    return parts[1], int(parts[2])


def _parse_checkin_callback(data: str | None) -> tuple[str, date, str] | None:
    if not data:
        return None
    parts = data.split(":", 3)
    if len(parts) != 4 or parts[0] != "ci":
        return None
    try:
        parsed_date = date.fromisoformat(parts[2])
    except ValueError:
        return None
    return parts[1], parsed_date, parts[3]


def _parse_session_log_callback(data: str | None) -> tuple[str, int, date, str] | None:
    if not data:
        return None
    parts = data.split(":", 4)
    if len(parts) != 5 or parts[0] != "sl" or not parts[2].isdigit():
        return None
    try:
        parsed_date = date.fromisoformat(parts[3])
    except ValueError:
        return None
    return parts[1], int(parts[2]), parsed_date, parts[4]


def _parse_change_callback(data: str | None) -> tuple[str, int] | None:
    if not data:
        return None
    parts = data.split(":", 2)
    if len(parts) != 3 or parts[0] != "chg" or parts[1] not in {"accept", "keep"}:
        return None
    if not parts[2].isdigit():
        return None
    return parts[1], int(parts[2])


def _dispatch_for_app(application: Application, event_id: int) -> None:
    dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
    if dispatcher is not None:
        dispatcher.dispatch_event(event_id)
    else:
        dispatch_event(event_id)


async def _run_initial_plan_generation(
    application: Application,
    bot: Bot,
    chat_id: int,
    user_id: int,
) -> None:
    """Generate and persist version 1 of a user's weekly plan in the background."""
    locks: dict[int, asyncio.Lock] = application.bot_data["plan_locks"]
    lock = locks.setdefault(user_id, asyncio.Lock())
    session_factory: async_sessionmaker[AsyncSession] = application.bot_data["session_factory"]
    llm_client: AsyncGroq | None = application.bot_data.get("llm_client")
    llm_model: str | None = application.bot_data.get("llm_model")
    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]

    async with lock:
        async with session_factory() as session:
            existing = await repo.get_latest_plan_version(session, user_id)
            if existing is not None:
                return

            user = await repo.get_user_by_id(session, user_id)
            profile = await repo.get_profile_by_user_id(session, user_id)
            if user is None or profile is None or profile.goal is None or profile.level is None:
                log_event(
                    logger,
                    "app_error",
                    level=logging.ERROR,
                    user_id=user_id,
                    chat_id=chat_id,
                    error_type="IncompleteProfileError",
                    where="handlers:_run_initial_plan_generation:212",
                )
                return

            equipment_rows = await repo.list_user_equipment(session, user_id)
            equipment = [EquipmentType(row.item.value) for row in equipment_rows]
            rules = await repo.list_availability_rules(session, user_id)
            slots = rules_to_slots(rules)
            today = now_fn(user.timezone).date()
            week_start = onboarding.next_monday_after(today)

            try:
                plan = await generate_validated_plan(
                    goal=profile.goal.value,
                    level=profile.level.value,
                    age=profile.age,
                    limitations_text=profile.limitations_text,
                    days_per_week=profile.days_per_week or 3,
                    session_length_min=profile.session_length_min or 45,
                    equipment=equipment,
                    slots=slots,
                    overrides=(),
                    week_start_date=week_start,
                    intensity_cap=Intensity.HIGH,
                    previous_plan=None,
                    client=llm_client,
                    model=llm_model,
                )
            except PlanGenerationFailed as exc:
                log_event(
                    logger,
                    "validator_result",
                    level=logging.WARNING,
                    user_id=user_id,
                    chat_id=chat_id,
                    passed=False,
                    violation_codes=[v.code for v in exc.violations],
                )
                await bot.send_message(
                    chat_id=chat_id,
                    text=messages.PLAN_GENERATION_FAILED_TEXT,
                    reply_markup=keyboards.plan_retry_keyboard(),
                )
                return
            except (LLMCallError, LLMOutputError, NoAvailabilitySlots) as exc:
                log_event(
                    logger,
                    "agent_call",
                    level=logging.WARNING,
                    user_id=user_id,
                    chat_id=chat_id,
                    agent="planner",
                    success=False,
                    error_type=type(exc).__name__,
                )
                await bot.send_message(
                    chat_id=chat_id,
                    text=messages.PLAN_GENERATION_FAILED_TEXT,
                    reply_markup=keyboards.plan_retry_keyboard(),
                )
                return

            try:
                plan_row = await repo.save_plan_version(
                    session,
                    user_id=user_id,
                    version_number=1,
                    week_start_date=week_start,
                    status=PlanStatus.PENDING_APPROVAL,
                    plan_json=plan.model_dump(mode="json"),
                    created_by_event="onboarding_completed",
                )
                await session.commit()
            except IntegrityError:
                await session.rollback()
                return

            await bot.send_message(
                chat_id=chat_id,
                text=messages.format_plan_summary(plan, PlanStatus.PENDING_APPROVAL),
                reply_markup=keyboards.plan_approval_keyboard(plan_row.id),
            )


def schedule_initial_plan_generation(
    application: Application,
    bot: Bot,
    chat_id: int,
    user_id: int,
) -> asyncio.Task[Any]:
    """Schedule background plan generation and keep a strong task reference."""
    tasks: set[asyncio.Task[Any]] = application.bot_data["background_tasks"]
    task = asyncio.create_task(
        _run_initial_plan_generation(application, bot, chat_id, user_id)
    )
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    chat_id = update.effective_chat.id
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    default_timezone: str = context.application.bot_data["default_timezone"]
    await context.bot.send_message(
        chat_id=chat_id,
        text=messages.MEDICAL_DISCLAIMER_TEXT,
    )
    async with session_factory() as session:
        await onboarding.handle_start_command(
            session=session,
            bot=context.bot,
            chat_id=chat_id,
            default_timezone=default_timezone,
        )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text=messages.HELP_TEXT,
    )


async def settings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text=messages.SETTINGS_UNAVAILABLE_TEXT,
    )


async def plan_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    chat_id = update.effective_chat.id
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    now_fn: Callable[[str], datetime] = context.application.bot_data["now_fn"]
    async with session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)
        if user is None or not user.onboarding_complete:
            await context.bot.send_message(
                chat_id=chat_id, text=messages.SEND_START_TO_BEGIN_TEXT
            )
            return

        today = now_fn(user.timezone).date()
        active_plans = await repo.list_active_plans_not_ended(session, user.id, today)
        if active_plans:
            for active_plan in active_plans:
                plan = WeeklyPlan.model_validate(active_plan.plan_json)
                is_next_week = active_plan.week_start_date > today
                summary_text = messages.format_plan_summary(
                    plan, active_plan.status, next_week_label=is_next_week
                )
                if user.safety_paused:
                    summary_text = f"{messages.SAFETY_PAUSED_NOTICE_LINE}\n\n{summary_text}"
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=summary_text,
                    reply_markup=keyboards.plan_active_keyboard(active_plan.id),
                )
            return

        pending_plan = await repo.get_pending_plan_version(session, user.id)
        if pending_plan is not None:
            plan = WeeklyPlan.model_validate(pending_plan.plan_json)
            is_next_week = pending_plan.week_start_date > today
            summary_text = messages.format_plan_summary(
                plan, pending_plan.status, next_week_label=is_next_week
            )
            if user.safety_paused:
                summary_text = f"{messages.SAFETY_PAUSED_NOTICE_LINE}\n\n{summary_text}"
            await context.bot.send_message(
                chat_id=chat_id,
                text=summary_text,
                reply_markup=keyboards.plan_approval_keyboard(pending_plan.id),
            )
            return

        await context.bot.send_message(
            chat_id=chat_id,
            text=messages.NO_PLAN_YET_TEXT,
            reply_markup=keyboards.plan_create_keyboard(),
        )


async def today_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    chat_id = update.effective_chat.id
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    now_fn: Callable[[str], datetime] = context.application.bot_data["now_fn"]

    async with session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)
        if user is None or not user.onboarding_complete:
            await context.bot.send_message(
                chat_id=chat_id, text=messages.SEND_START_TO_BEGIN_TEXT
            )
            return

        today = now_fn(user.timezone).date()
        plan_row = await repo.get_active_plan_for_date(session, user.id, today)
        if plan_row is None:
            future_active = await repo.list_active_plans_not_ended(session, user.id, today)
            if future_active:
                plan_row = future_active[0]
        if plan_row is None:
            plan_row = await repo.get_pending_plan_version(session, user.id)

        if plan_row is None:
            await context.bot.send_message(chat_id=chat_id, text=messages.NO_PLAN_YET_TEXT)
            return

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        today_text = messages.format_today_message(plan, today, plan_row.status)
        if plan.week_start_date > today:
            today_text = (
                f"Next week's plan starts on {plan.week_start_date.isoformat()}.\n\n"
                f"{today_text}"
            )
        if user.safety_paused:
            today_text = f"{messages.SAFETY_PAUSED_NOTICE_LINE}\n\n{today_text}"
        await context.bot.send_message(chat_id=chat_id, text=today_text)


async def history_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    chat_id = update.effective_chat.id
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    async with session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)
        if user is None or not user.onboarding_complete:
            await context.bot.send_message(
                chat_id=chat_id, text=messages.SEND_START_TO_BEGIN_TEXT
            )
            return

        logs = await repo.list_recent_change_logs(
            session, user.id, limit=HISTORY_PAGE_SIZE
        )

    if not logs:
        await context.bot.send_message(chat_id=chat_id, text=messages.HISTORY_EMPTY_TEXT)
        return

    for log in logs:
        await context.bot.send_message(
            chat_id=chat_id,
            text=messages.format_history_entry(log),
            reply_markup=keyboards.history_details_keyboard(log.id),
        )


async def restrictions_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None:
        return
    chat_id = update.effective_chat.id
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    now_fn: Callable[[str], datetime] = context.application.bot_data["now_fn"]

    async with session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)
        if user is None or not user.onboarding_complete:
            await context.bot.send_message(
                chat_id=chat_id, text=messages.SEND_START_TO_BEGIN_TEXT
            )
            return
        today = now_fn(user.timezone).date()
        active = await repo.list_active_user_restrictions(session, user.id, today)

    if not active:
        await context.bot.send_message(
            chat_id=chat_id, text=messages.NO_ACTIVE_RESTRICTIONS_TEXT
        )
        return

    for row in active:
        await context.bot.send_message(
            chat_id=chat_id,
            text=messages.format_restriction_item(row),
            reply_markup=keyboards.restriction_remove_keyboard(row.id),
        )


async def _handle_exercise_log_text(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    user_id: int,
    flow_state: dict[str, Any],
    text: str,
) -> None:
    exercises: list[dict[str, Any]] = flow_state.get("exercises", [])
    idx: int = flow_state.get("exercise_index", 0)
    plan_version_id: int = flow_state["plan_version_id"]
    session_date = date.fromisoformat(flow_state["session_date"])
    workout_log_id: int = flow_state["workout_log_id"]

    if idx >= len(exercises):
        await repo.update_user_flow_state(session, user_id, None)
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_WEIGHTS_DONE_TEXT)
        return

    current = exercises[idx]
    is_bodyweight = current["equipment_required"] == EquipmentType.BODYWEIGHT.value
    parsed = parse_exercise_log_text(text, allow_bodyweight_omission=is_bodyweight)
    if parsed is None:
        err_msg = (
            messages.SESSION_LOG_INVALID_BODYWEIGHT_ERROR
            if is_bodyweight
            else messages.SESSION_LOG_INVALID_EXERCISE_ERROR
        )
        await bot.send_message(chat_id=chat_id, text=err_msg)
        await bot.send_message(
            chat_id=chat_id,
            text=messages.format_exercise_log_prompt(
                current["name"], is_bodyweight=is_bodyweight
            ),
            reply_markup=keyboards.session_log_exercise_keyboard(plan_version_id, session_date),
        )
        return

    sets, reps, weight_kg = parsed
    await repo.add_exercise_log(
        session,
        workout_log_id,
        exercise_name=current["name"],
        sets=sets,
        reps=reps,
        weight_kg=weight_kg,
    )
    next_idx = idx + 1
    if next_idx < len(exercises):
        new_state = {**flow_state, "exercise_index": next_idx}
        await repo.update_user_flow_state(session, user_id, new_state)
        await session.commit()
        nxt = exercises[next_idx]
        await bot.send_message(
            chat_id=chat_id,
            text=messages.format_exercise_log_prompt(
                nxt["name"],
                is_bodyweight=nxt["equipment_required"] == EquipmentType.BODYWEIGHT.value,
            ),
            reply_markup=keyboards.session_log_exercise_keyboard(plan_version_id, session_date),
        )
    else:
        await repo.update_user_flow_state(session, user_id, None)
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_WEIGHTS_DONE_TEXT)


async def _present_change_confirmation(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    user_id: int,
    action: dict[str, Any],
) -> None:
    nonce = secrets.token_hex(4)
    await repo.update_user_flow_state(
        session,
        user_id,
        {"flow": "change_confirm", "nonce": nonce, "action": action},
    )
    await session.commit()
    await bot.send_message(
        chat_id=chat_id,
        text=messages.format_change_confirmation_card(action),
        reply_markup=keyboards.change_confirm_keyboard(nonce),
    )


async def _handle_free_text_change(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    user: Any,
    text: str,
) -> None:
    if len(text) > MAX_FREE_TEXT_CHARS:
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_TEXT_TOO_LONG_TEXT)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()

    active_plan_row = await repo.get_active_plan_for_date(session, user.id, today)
    if active_plan_row is None:
        active_list = await repo.list_active_plans_not_ended(session, user.id, today)
        active_plan_row = active_list[0] if active_list else None
    if active_plan_row is None:
        pending_row = await repo.get_pending_plan_version(session, user.id)
        if pending_row is not None:
            await bot.send_message(
                chat_id=chat_id, text=messages.CHANGE_NEEDS_APPROVAL_FIRST_TEXT
            )
        else:
            await bot.send_message(
                chat_id=chat_id, text=messages.CHANGE_NEEDS_ACTIVE_PLAN_TEXT
            )
        return

    active_plan = WeeklyPlan.model_validate(active_plan_row.plan_json)

    state = user.flow_state if isinstance(user.flow_state, dict) else None
    clarify_ctx: dict[str, Any] | None = None
    prev_rounds = 0
    original_text = text
    if state and state.get("flow") == "change_clarify":
        prev_rounds = int(state.get("rounds", 0))
        original_text = str(state.get("original_text", text))
        clarify_ctx = {
            "original_text": original_text,
            "last_question": state.get("last_question"),
        }

    try:
        parsed_update = await interpret_change(
            user_text=text,
            today=today,
            active_plan=active_plan,
            clarification_context=clarify_ctx,
            client=application.bot_data.get("llm_client"),
            model=application.bot_data.get("llm_model"),
        )
    except (LLMOutputError, LLMCallError):
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.CHANGE_PARSE_ERROR_TEXT,
            reply_markup=keyboards.change_something_button_keyboard(active_plan_row.id),
        )
        return

    profile = await repo.get_profile_by_user_id(session, user.id)
    equipment_rows = await repo.list_user_equipment(session, user.id)
    workout_logs = await repo.list_workout_logs_for_plan(session, active_plan_row.id)
    logged_dates = {log.session_date for log in workout_logs}

    validation = validate_context_update(
        parsed_update,
        today=today,
        active_plan=active_plan,
        logged_dates=logged_dates,
        current_equipment=[EquipmentType(row.item.value) for row in equipment_rows],
        current_goal=profile.goal.value if profile and profile.goal else None,
        days_per_week=profile.days_per_week if profile and profile.days_per_week else 3,
        session_length_min=(
            profile.session_length_min if profile and profile.session_length_min else 45
        ),
    )

    status = validation["status"]
    if status == "other":
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.CHANGE_OTHER_TEXT,
            reply_markup=keyboards.change_something_button_keyboard(active_plan_row.id),
        )
        return

    if status == "clarify":
        next_rounds = prev_rounds + 1
        if next_rounds > MAX_CLARIFICATION_ROUNDS:
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await bot.send_message(
                chat_id=chat_id,
                text=messages.CHANGE_MENU_TEXT,
                reply_markup=keyboards.change_menu_keyboard(),
            )
            return
        question = str(validation["question"])
        await repo.update_user_flow_state(
            session,
            user.id,
            {
                "flow": "change_clarify",
                "rounds": next_rounds,
                "original_text": original_text,
                "last_question": question,
            },
        )
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=question)
        return

    if status == "need_injury_duration":
        nonce = secrets.token_hex(4)
        await repo.update_user_flow_state(
            session,
            user.id,
            {
                "flow": "injury_duration",
                "nonce": nonce,
                "action": validation["action"],
            },
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.INJURY_DURATION_PROMPT,
            reply_markup=keyboards.injury_duration_keyboard(nonce),
        )
        return

    await _present_change_confirmation(session, bot, chat_id, user.id, validation["action"])


async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_private_chat(update) or update.message is None or update.message.text is None:
        return
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    chat_id = update.effective_chat.id
    text = update.message.text

    async with session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)

        # Step 3: Safety scan on every incoming text EXCEPT onboarding limitations step
        in_limitations_step = (
            user is not None
            and not user.onboarding_complete
            and user.onboarding_step == onboarding.STEP_LIMITATIONS
        )
        if not in_limitations_step:
            matched_flags = find_chat_red_flags(text)
            if matched_flags:
                if user is not None:
                    if not user.safety_paused:
                        await repo.set_user_safety_pause(
                            session,
                            user.id,
                            paused=True,
                            paused_at=datetime.now(UTC),
                        )
                        await repo.create_event(
                            session,
                            user_id=user.id,
                            event_type=EVENT_SAFETY_FLAG,
                            payload_json={"matched_phrases": matched_flags},
                            processed=True,
                        )
                        await session.commit()
                        await context.bot.send_message(
                            chat_id=chat_id,
                            text=messages.SAFETY_PAUSE_MESSAGE,
                            reply_markup=keyboards.safety_resume_keyboard(),
                        )
                    else:
                        await context.bot.send_message(
                            chat_id=chat_id,
                            text=messages.SAFETY_PAUSED_REMINDER_TEXT,
                            reply_markup=keyboards.safety_resume_keyboard(),
                        )
                else:
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=messages.SAFETY_PAUSE_MESSAGE,
                        reply_markup=keyboards.safety_resume_keyboard(),
                    )
                return

        # Step 4: If paused, send pause reminder and stop
        if user is not None and user.safety_paused:
            await context.bot.send_message(
                chat_id=chat_id,
                text=messages.SAFETY_PAUSED_REMINDER_TEXT,
                reply_markup=keyboards.safety_resume_keyboard(),
            )
            return

        # Step 5: Existing onboarding & flow_state handlers
        if user is None or not user.onboarding_complete:
            await onboarding.handle_onboarding_text(
                session=session,
                bot=context.bot,
                chat_id=chat_id,
                text=text,
                llm_client=context.application.bot_data.get("llm_client"),
                llm_model=context.application.bot_data.get("llm_model"),
            )
            return

        state = user.flow_state if isinstance(user.flow_state, dict) else None
        if (
            state is not None
            and state.get("flow") == "session_log"
            and state.get("step") == "exercise"
        ):
            await _handle_exercise_log_text(
                session=session,
                bot=context.bot,
                chat_id=chat_id,
                user_id=user.id,
                flow_state=state,
                text=text,
            )
            return

        if state is not None and state.get("flow") == "change_confirm":
            await context.bot.send_message(
                chat_id=chat_id, text=messages.CHANGE_CONFIRM_PENDING_TEXT
            )
            return

        # Step 6: Free-text change pipeline when flow_state is empty or change_clarify/change_text
        if state is None or state.get("flow") in {"change_clarify", "change_text"}:
            await _handle_free_text_change(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                user=user,
                text=text,
            )
            return

        # Step 7: Fallback
        await context.bot.send_message(
            chat_id=chat_id, text=messages.USE_BUTTONS_ERROR_TEXT
        )


async def _handle_plan_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parsed = _parse_plan_callback(query.data)
    if parsed is None:
        await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return

    action, plan_version_id = parsed
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return

    if action in {"retry", "create"}:
        if not user.onboarding_complete:
            await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.PLAN_GENERATING_TEXT)
        schedule_initial_plan_generation(application, bot, chat_id, user.id)
        return

    plan_row = await repo.get_plan_version_by_id(session, plan_version_id)
    if plan_row is None or plan_row.user_id != user.id:
        await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return

    if action == "approve":
        if plan_row.status != PlanStatus.PENDING_APPROVAL:
            await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return
        plan_row = await repo.update_plan_version_status(session, plan_row.id, PlanStatus.ACTIVE)
        profile = await repo.get_profile_by_user_id(session, user.id)
        await session.commit()
        scheduler: AsyncIOScheduler | None = application.bot_data.get("scheduler")
        if scheduler is not None:
            dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
            schedule_user_jobs(
                scheduler,
                user=user,
                profile=profile,
                plan_row=plan_row,
                bot=bot,
                session_factory=application.bot_data["session_factory"],
                now_fn=application.bot_data["now_fn"],
                on_event_created=(
                    dispatcher.dispatch_event if dispatcher is not None else dispatch_event
                ),
            )
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.PLAN_APPROVED_TEXT)
        return

    if action == "change":
        await query.answer()
        if user.safety_paused:
            await bot.send_message(
                chat_id=chat_id,
                text=messages.SAFETY_PAUSED_REMINDER_TEXT,
                reply_markup=keyboards.safety_resume_keyboard(),
            )
            return
        if plan_row.status == PlanStatus.PENDING_APPROVAL:
            await bot.send_message(chat_id=chat_id, text=messages.PLAN_APPROVE_FIRST_TEXT)
            return
        if plan_row.status == PlanStatus.ACTIVE:
            await bot.send_message(
                chat_id=chat_id,
                text=messages.CHANGE_MENU_TEXT,
                reply_markup=keyboards.change_menu_keyboard(),
            )
            return
        await bot.send_message(chat_id=chat_id, text=messages.PLAN_STALE_BUTTON_ALERT_TEXT)
        return

    if action == "details":
        await query.answer()
        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        training_sessions = sorted(
            (s for s in plan.sessions if s.focus != Focus.REST),
            key=lambda s: (s.date, s.start_time),
        )
        for sess in training_sessions:
            for chunk in messages.format_session_details(sess):
                await bot.send_message(chat_id=chat_id, text=chunk)
        return

    await query.answer(text=messages.PLAN_STALE_BUTTON_ALERT_TEXT, show_alert=True)


async def _handle_checkin_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parsed = _parse_checkin_callback(query.data)
    if parsed is None:
        await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
        return

    cb_step, cb_date, cb_value = parsed
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    if cb_date != today:
        await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
        return

    existing = await repo.get_recovery_checkin_for_date(session, user.id, today)
    if existing is not None:
        await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
        return

    if cb_step == "mood":
        try:
            mood = Mood(cb_value)
        except ValueError:
            await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
            return

        if mood in (Mood.GREAT, Mood.OKAY):
            missed_count = await repo.count_missed_workouts_in_window(
                session, user.id, today, MISSED_LOOKBACK_DAYS
            )
            score, _ = compute_readiness(
                mood=mood.value,
                soreness_json={},
                sleep_hours=None,
                missed_count=missed_count,
            )
            checkin = await repo.save_recovery_checkin(
                session,
                user_id=user.id,
                checkin_date=today,
                mood=mood,
                readiness_score=score,
                sleep_hours=None,
                soreness_json={},
            )
            low_event_id: int | None = None
            if score < READINESS_LOW_THRESHOLD:
                event = await repo.create_event(
                    session,
                    user_id=user.id,
                    event_type=EVENT_LOW_READINESS,
                    payload_json={
                        "checkin_id": checkin.id,
                        "date": today.isoformat(),
                        "readiness": score,
                    },
                    processed=False,
                )
                low_event_id = event.id
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(
                chat_id=chat_id, text=messages.format_readiness_reply(score)
            )
            if low_event_id is not None:
                _dispatch_for_app(application, low_event_id)
            return

        # Tired/Sore -> start multi-step check-in flow
        new_state: dict[str, Any] = {
            "flow": "checkin",
            "step": "muscles",
            "date": today.isoformat(),
            "mood": mood.value,
            "muscles": [],
        }
        await repo.update_user_flow_state(session, user.id, new_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(
            chat_id=chat_id,
            text=messages.CHECKIN_MUSCLES_PROMPT,
            reply_markup=keyboards.checkin_muscles_keyboard(today, []),
        )
        return

    state = user.flow_state
    if (
        not isinstance(state, dict)
        or state.get("flow") != "checkin"
        or state.get("step") != cb_step
        or state.get("date") != today.isoformat()
    ):
        await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
        return

    if cb_step == "muscles":
        selected: list[str] = list(state.get("muscles", []))
        if cb_value == "done":
            if not selected:
                await query.answer()
                await bot.send_message(chat_id=chat_id, text=messages.CHECKIN_NO_MUSCLES_ERROR)
                return
            next_state = {**state, "step": "soreness", "muscles": selected}
            await repo.update_user_flow_state(session, user.id, next_state)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(
                chat_id=chat_id,
                text=messages.CHECKIN_SORENESS_PROMPT,
                reply_markup=keyboards.checkin_soreness_keyboard(today),
            )
            return

        if cb_value not in _VALID_CHECKIN_MUSCLES:
            await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
            return
        if cb_value in selected:
            selected.remove(cb_value)
        else:
            selected.append(cb_value)
        updated_state = {**state, "muscles": selected}
        await repo.update_user_flow_state(session, user.id, updated_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(
                reply_markup=keyboards.checkin_muscles_keyboard(today, selected)
            )
        return

    if cb_step == "soreness":
        if not cb_value.isdigit() or not (1 <= int(cb_value) <= 5):
            await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
            return
        next_state = {**state, "step": "sleep", "soreness_level": int(cb_value)}
        await repo.update_user_flow_state(session, user.id, next_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(
            chat_id=chat_id,
            text=messages.CHECKIN_SLEEP_PROMPT,
            reply_markup=keyboards.checkin_sleep_keyboard(today),
        )
        return

    if cb_step == "sleep":
        if cb_value not in _VALID_SLEEP_HOURS:
            await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)
            return
        sleep_hours = float(cb_value)
        soreness_level = int(state["soreness_level"])
        soreness_json = {m: soreness_level for m in state.get("muscles", [])}
        missed_count = await repo.count_missed_workouts_in_window(
            session, user.id, today, MISSED_LOOKBACK_DAYS
        )
        score, _ = compute_readiness(
            mood=Mood.TIRED_SORE.value,
            soreness_json=soreness_json,
            sleep_hours=sleep_hours,
            missed_count=missed_count,
        )
        checkin = await repo.save_recovery_checkin(
            session,
            user_id=user.id,
            checkin_date=today,
            mood=Mood.TIRED_SORE,
            readiness_score=score,
            sleep_hours=sleep_hours,
            soreness_json=soreness_json,
        )
        low_event_id = None
        if score < READINESS_LOW_THRESHOLD:
            event = await repo.create_event(
                session,
                user_id=user.id,
                event_type=EVENT_LOW_READINESS,
                payload_json={
                    "checkin_id": checkin.id,
                    "date": today.isoformat(),
                    "readiness": score,
                },
                processed=False,
            )
            low_event_id = event.id
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(
            chat_id=chat_id, text=messages.format_readiness_reply(score)
        )
        if low_event_id is not None:
            _dispatch_for_app(application, low_event_id)
        return

    await query.answer(text=messages.CHECKIN_STALE_ALERT, show_alert=True)


async def _handle_session_log_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parsed = _parse_session_log_callback(query.data)
    if parsed is None:
        await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
        return

    cb_step, plan_version_id, session_date, cb_value = parsed
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
        return

    plan_row = await repo.get_plan_version_by_id(session, plan_version_id)
    if plan_row is None or plan_row.user_id != user.id:
        await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
        return

    if cb_step == "status":
        status_map = {
            "done": WorkoutStatus.DONE,
            "skipped": WorkoutStatus.SKIPPED,
            "partial": WorkoutStatus.PARTIAL,
        }
        status = status_map.get(cb_value)
        if status is None:
            await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
            return

        inserted = await repo.insert_workout_log_if_absent(
            session,
            user_id=user.id,
            plan_version_id=plan_version_id,
            session_date=session_date,
            status=status,
        )
        if inserted is None:
            await session.rollback()
            await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
            return

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        planned_session = next((s for s in plan.sessions if s.date == session_date), None)

        if status == WorkoutStatus.SKIPPED:
            missed_event = await repo.create_event(
                session,
                user_id=user.id,
                event_type=EVENT_WORKOUT_MISSED,
                payload_json={
                    "plan_version_id": plan_version_id,
                    "session_date": session_date.isoformat(),
                    "focus": planned_session.focus.value if planned_session else "unknown",
                    "reason": "skipped",
                },
                processed=False,
            )
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_SKIPPED_TEXT)
            _dispatch_for_app(application, missed_event.id)
            return

        if status == WorkoutStatus.PARTIAL:
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_PARTIAL_TEXT)
            return

        # DONE -> start session_log flow at RPE step
        new_state: dict[str, Any] = {
            "flow": "session_log",
            "step": "rpe",
            "plan_version_id": plan_version_id,
            "session_date": session_date.isoformat(),
            "workout_log_id": inserted.id,
        }
        await repo.update_user_flow_state(session, user.id, new_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(
            chat_id=chat_id,
            text=messages.SESSION_LOG_RPE_PROMPT,
            reply_markup=keyboards.session_log_rpe_keyboard(plan_version_id, session_date),
        )
        return

    expected_step = "exercise" if cb_step == "ex" else cb_step
    state = user.flow_state
    if (
        not isinstance(state, dict)
        or state.get("flow") != "session_log"
        or state.get("step") != expected_step
        or state.get("plan_version_id") != plan_version_id
        or state.get("session_date") != session_date.isoformat()
    ):
        await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
        return

    if cb_step == "rpe":
        if not cb_value.isdigit() or not (1 <= int(cb_value) <= 10):
            await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
            return
        await repo.update_workout_log_rpe(session, int(state["workout_log_id"]), int(cb_value))
        next_state = {**state, "step": "weights"}
        await repo.update_user_flow_state(session, user.id, next_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(
            chat_id=chat_id,
            text=messages.SESSION_LOG_WEIGHTS_PROMPT,
            reply_markup=keyboards.session_log_weights_keyboard(plan_version_id, session_date),
        )
        return

    if cb_step == "weights":
        if cb_value == "skip":
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_SAVED_TEXT)
            return
        if cb_value != "yes":
            await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)
            return

        plan = WeeklyPlan.model_validate(plan_row.plan_json)
        planned_session = next((s for s in plan.sessions if s.date == session_date), None)
        rep_exercises = (
            [
                {
                    "name": ex.name,
                    "equipment_required": ex.equipment_required.value,
                }
                for ex in planned_session.exercises
                if ex.reps is not None
            ]
            if planned_session is not None
            else []
        )
        if not rep_exercises:
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(chat_id=chat_id, text=messages.SESSION_LOG_SAVED_TEXT)
            return

        next_state = {
            **state,
            "step": "exercise",
            "exercise_index": 0,
            "exercises": rep_exercises,
        }
        await repo.update_user_flow_state(session, user.id, next_state)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        first = rep_exercises[0]
        await bot.send_message(
            chat_id=chat_id,
            text=messages.format_exercise_log_prompt(
                first["name"],
                is_bodyweight=first["equipment_required"] == EquipmentType.BODYWEIGHT.value,
            ),
            reply_markup=keyboards.session_log_exercise_keyboard(plan_version_id, session_date),
        )
        return

    if cb_step == "ex":
        if cb_value == "stop":
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            await bot.send_message(
                chat_id=chat_id, text=messages.SESSION_LOG_WEIGHTS_STOPPED_TEXT
            )
            return
        if cb_value == "skip":
            exercises: list[dict[str, Any]] = state.get("exercises", [])
            next_idx = int(state.get("exercise_index", 0)) + 1
            await query.answer()
            if query.message is not None:
                await query.edit_message_reply_markup(reply_markup=None)
            if next_idx < len(exercises):
                next_state = {**state, "exercise_index": next_idx}
                await repo.update_user_flow_state(session, user.id, next_state)
                await session.commit()
                nxt = exercises[next_idx]
                await bot.send_message(
                    chat_id=chat_id,
                    text=messages.format_exercise_log_prompt(
                        nxt["name"],
                        is_bodyweight=(
                            nxt["equipment_required"] == EquipmentType.BODYWEIGHT.value
                        ),
                    ),
                    reply_markup=keyboards.session_log_exercise_keyboard(
                        plan_version_id, session_date
                    ),
                )
            else:
                await repo.update_user_flow_state(session, user.id, None)
                await session.commit()
                await bot.send_message(
                    chat_id=chat_id, text=messages.SESSION_LOG_WEIGHTS_DONE_TEXT
                )
            return

    await query.answer(text=messages.SESSION_LOG_STALE_ALERT, show_alert=True)


async def _handle_change_proposal_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parsed = _parse_change_callback(query.data)
    if parsed is None:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    action, change_log_id = parsed
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    change_log = await repo.get_change_log_by_id(session, change_log_id)
    if (
        change_log is None
        or change_log.user_id != user.id
        or change_log.user_decision != UserDecision.PENDING
    ):
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    to_version = await repo.get_plan_version_by_id(session, change_log.to_version_id)
    if to_version is None or to_version.status != PlanStatus.PENDING_APPROVAL:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    if action == "accept":
        if change_log.from_version_id is not None:
            await repo.update_plan_version_status(
                session, change_log.from_version_id, PlanStatus.SUPERSEDED
            )
        await repo.update_plan_version_status(session, to_version.id, PlanStatus.ACTIVE)
        await repo.update_change_log_decision(session, change_log.id, UserDecision.ACCEPTED)
        await session.commit()

        scheduler: AsyncIOScheduler | None = application.bot_data.get("scheduler")
        if scheduler is not None:
            dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
            await rebuild_user_jobs(
                scheduler,
                user.id,
                bot=bot,
                session_factory=application.bot_data["session_factory"],
                now_fn=application.bot_data["now_fn"],
                on_event_created=(
                    dispatcher.dispatch_event if dispatcher is not None else dispatch_event
                ),
            )
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.ADAPTATION_ACCEPTED_TEXT)
        return

    # action == "keep"
    await repo.update_plan_version_status(session, to_version.id, PlanStatus.REJECTED)
    await repo.update_change_log_decision(session, change_log.id, UserDecision.REJECTED)
    await session.commit()
    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    await bot.send_message(chat_id=chat_id, text=messages.ADAPTATION_KEPT_ORIGINAL_TEXT)


async def _handle_safety_resume_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None or not user.safety_paused:
        await query.answer(text=messages.SAFETY_RESUME_STALE_ALERT, show_alert=True)
        return
    await repo.set_user_safety_pause(session, user.id, paused=False)
    await session.commit()
    user_id = user.id

    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    await bot.send_message(chat_id=chat_id, text=messages.SAFETY_RESUMED_TEXT)

    session_factory: async_sessionmaker[AsyncSession] = application.bot_data[
        "session_factory"
    ]
    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
    on_event = dispatcher.dispatch_event if dispatcher is not None else dispatch_event

    scheduler: AsyncIOScheduler | None = application.bot_data.get("scheduler")
    if scheduler is not None:
        await rebuild_user_jobs(
            scheduler,
            user_id,
            bot=bot,
            session_factory=session_factory,
            now_fn=now_fn,
            on_event_created=on_event,
        )

    await run_weekly_review_catchup_for_user(
        user_id,
        session_factory=session_factory,
        now_fn=now_fn,
        on_event_created=on_event,
    )


async def _handle_restriction_callback(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "rst" or parts[1] != "remove" or not parts[2].isdigit():
        await query.answer(text=messages.RESTRICTION_STALE_ALERT, show_alert=True)
        return
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.RESTRICTION_STALE_ALERT, show_alert=True)
        return
    cancelled = await repo.cancel_user_restriction(
        session, user.id, int(parts[2]), datetime.now(UTC)
    )
    if cancelled is None:
        await query.answer(text=messages.RESTRICTION_STALE_ALERT, show_alert=True)
        return
    await session.commit()
    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    await bot.send_message(chat_id=chat_id, text=messages.RESTRICTION_REMOVED_TEXT)


def _action_has_past_date(action: dict[str, Any], today: date) -> bool:
    for key in ("start_date", "end_date", "from_date", "to_date"):
        val = action.get(key)
        if val and date.fromisoformat(val) < today:
            return True
    for raw_d in action.get("unavailable_dates", []):
        if date.fromisoformat(raw_d) < today:
            return True
    return False


async def _apply_confirmed_change(
    session: AsyncSession,
    user_id: int,
    action: dict[str, Any],
    today: date,
) -> tuple[int | None, str]:
    """Persist a confirmed change in one transaction. Returns (event_id_or_None, reply_text)."""
    intent = action["intent"]
    event_id: int | None = None

    if intent == "schedule_override":
        for raw_d in action.get("unavailable_dates", []):
            d = date.fromisoformat(raw_d)
            await repo.create_schedule_override(
                session,
                user_id=user_id,
                start_date=d,
                end_date=d,
                unavailable=True,
                note="user_change",
            )
        if action.get("max_duration_min") is not None:
            await repo.create_schedule_override(
                session,
                user_id=user_id,
                start_date=date.fromisoformat(action["start_date"]),
                end_date=date.fromisoformat(action["end_date"]),
                max_duration_min=int(action["max_duration_min"]),
                unavailable=False,
                note="user_change",
            )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_SCHEDULE_CHANGED,
            payload_json={"date": today.isoformat(), "intent": intent},
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "shorten_sessions":
        await repo.create_schedule_override(
            session,
            user_id=user_id,
            start_date=date.fromisoformat(action["start_date"]),
            end_date=date.fromisoformat(action["end_date"]),
            max_duration_min=int(action["max_duration_min"]),
            unavailable=False,
            note="shorten_sessions",
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_SCHEDULE_CHANGED,
            payload_json={"date": today.isoformat(), "intent": intent},
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "availability_change":
        rules_payload = []
        for win in action["windows"]:
            sh, sm = (int(p) for p in win["start"].split(":"))
            eh, em = (int(p) for p in win["end"].split(":"))
            rules_payload.append(
                {
                    "weekday": int(win["weekday"]),
                    "start_time": time(sh, sm),
                    "end_time": time(eh, em),
                    "source": AvailabilitySource.USER_CHANGE,
                }
            )
        await repo.replace_availability_rules(session, user_id, rules_payload)
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_SCHEDULE_CHANGED,
            payload_json={"date": today.isoformat(), "intent": intent},
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "equipment_change":
        items = [EquipmentItem(e) for e in action["resulting_equipment"]]
        await repo.replace_user_equipment(session, user_id, items)
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_EQUIPMENT_CHANGED,
            payload_json={"date": today.isoformat(), "equipment": action["resulting_equipment"]},
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "exercise_restriction":
        end_d = date.fromisoformat(action["end_date"]) if action.get("end_date") else None
        await repo.create_user_restriction(
            session,
            user_id=user_id,
            kind="exercise",
            terms=action["terms"],
            start_date=date.fromisoformat(action.get("start_date", today.isoformat())),
            end_date=end_d,
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_RESTRICTION_ADDED,
            payload_json={"date": today.isoformat(), "kind": "exercise", "terms": action["terms"]},
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "injury_report":
        start_d = date.fromisoformat(action.get("start_date", today.isoformat()))
        end_d = date.fromisoformat(action["end_date"]) if action.get("end_date") else None
        await repo.create_user_restriction(
            session,
            user_id=user_id,
            kind="muscle_group",
            terms=action["muscle_groups"],
            start_date=start_d,
            end_date=end_d,
        )
        if action.get("terms"):
            await repo.create_user_restriction(
                session,
                user_id=user_id,
                kind="exercise",
                terms=action["terms"],
                start_date=start_d,
                end_date=end_d,
            )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_RESTRICTION_ADDED,
            payload_json={
                "date": today.isoformat(),
                "kind": "muscle_group",
                "muscle_groups": action["muscle_groups"],
            },
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    elif intent == "goal_change":
        await repo.save_profile(session, user_id, goal=Goal(action["new_goal"]))
        reply = messages.CHANGE_GOAL_SAVED_TEXT

    elif intent == "move_session":
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_MOVE_REQUESTED,
            payload_json={
                "date": today.isoformat(),
                "from_date": action["from_date"],
                "to_date": action["to_date"],
            },
        )
        event_id = ev.id
        reply = messages.CHANGE_APPLIED_WAIT_TEXT

    else:
        reply = messages.CHANGE_CANCELLED_TEXT

    await repo.update_user_flow_state(session, user_id, None)
    await session.commit()
    return event_id, reply


async def _handle_ctx_confirm_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "ctx" or parts[1] not in {"confirm", "cancel"}:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    decision, nonce = parts[1], parts[2]
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    if user.safety_paused:
        await query.answer()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.SAFETY_PAUSED_REMINDER_TEXT,
            reply_markup=keyboards.safety_resume_keyboard(),
        )
        return

    state = user.flow_state
    if (
        not isinstance(state, dict)
        or state.get("flow") != "change_confirm"
        or state.get("nonce") != nonce
    ):
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return

    if decision == "cancel":
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_CANCELLED_TEXT)
        return

    # Re-check active plan and no past dates on Confirm
    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    active_plans = await repo.list_active_plans_not_ended(session, user.id, today)
    active_plan = active_plans[0] if active_plans else None
    action: dict[str, Any] = state["action"]

    if active_plan is None or _action_has_past_date(action, today):
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        return

    event_id, reply_text = await _apply_confirmed_change(session, user.id, action, today)
    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    await bot.send_message(chat_id=chat_id, text=reply_text)
    if event_id is not None:
        _dispatch_for_app(application, event_id)


async def _handle_injury_duration_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "inj":
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    choice, nonce = parts[1], parts[2]
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    state = user.flow_state
    if (
        not isinstance(state, dict)
        or state.get("flow") != "injury_duration"
        or state.get("nonce") != nonce
    ):
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return

    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)

    if choice == "cancel":
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_CANCELLED_TEXT)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    action = dict(state["action"])
    action["start_date"] = today.isoformat()
    if choice == "until":
        action["end_date"] = None
    elif choice in {"3", "7", "14"}:
        days = int(choice)
        action["duration_days"] = days
        action["end_date"] = (today + timedelta(days=days - 1)).isoformat()
    else:
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        return

    await _present_change_confirmation(session, bot, chat_id, user.id, action)


async def _handle_change_menu_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 1)
    if len(parts) != 2 or parts[0] != "menu":
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    choice = parts[1]
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    if user.safety_paused:
        await query.answer()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.SAFETY_PAUSED_REMINDER_TEXT,
            reply_markup=keyboards.safety_resume_keyboard(),
        )
        return

    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)

    if choice == "cancel":
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_CANCELLED_TEXT)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    active_plan_row = await repo.get_active_plan_for_date(session, user.id, today)
    if active_plan_row is None:
        active_list = await repo.list_active_plans_not_ended(session, user.id, today)
        active_plan_row = active_list[0] if active_list else None
    if active_plan_row is None:
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_NEEDS_ACTIVE_PLAN_TEXT)
        return

    plan = WeeklyPlan.model_validate(active_plan_row.plan_json)
    logs = await repo.list_workout_logs_for_plan(session, active_plan_row.id)
    logged_dates = {log.session_date for log in logs}
    nonce = secrets.token_hex(4)

    if choice == "move":
        movable = [
            s
            for s in sorted(plan.sessions, key=lambda x: x.date)
            if s.focus != Focus.REST and s.date >= today and s.date not in logged_dates
        ]
        if not movable:
            await bot.send_message(chat_id=chat_id, text=messages.GUIDE_NO_MOVABLE_SESSIONS_TEXT)
            return
        options = [
            (
                f"{messages.format_date_human(s.date)} ({messages.FOCUS_LABELS[s.focus]})",
                s.date.isoformat(),
            )
            for s in movable
        ]
        await repo.update_user_flow_state(
            session, user.id, {"flow": "guide_move", "step": "mfrom", "nonce": nonce}
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_MOVE_FROM_PROMPT,
            reply_markup=keyboards.guide_dates_keyboard("mfrom", options, nonce),
        )
        return

    if choice == "shorten":
        await repo.update_user_flow_state(
            session, user.id, {"flow": "guide_shorten", "step": "sdur", "nonce": nonce}
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_SHORTEN_DURATION_PROMPT,
            reply_markup=keyboards.guide_shorten_duration_keyboard(nonce),
        )
        return

    if choice == "swap":
        upcoming = [
            s
            for s in sorted(plan.sessions, key=lambda x: x.date)
            if s.focus != Focus.REST
            and s.date >= today
            and s.date not in logged_dates
            and s.exercises
        ]
        if not upcoming:
            await bot.send_message(chat_id=chat_id, text=messages.GUIDE_NO_MOVABLE_SESSIONS_TEXT)
            return
        options = [
            (
                f"{messages.format_date_human(s.date)} ({messages.FOCUS_LABELS[s.focus]})",
                s.date.isoformat(),
            )
            for s in upcoming
        ]
        await repo.update_user_flow_state(
            session, user.id, {"flow": "guide_swap", "step": "sdate", "nonce": nonce}
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_SWAP_DATE_PROMPT,
            reply_markup=keyboards.guide_dates_keyboard("sdate", options, nonce),
        )
        return

    if choice == "injury":
        await repo.update_user_flow_state(session, user.id, {"flow": "change_text"})
        await session.commit()
        await bot.send_message(chat_id=chat_id, text=messages.INJURY_FREE_TEXT_PROMPT)
        return

    if choice == "goal":
        await repo.update_user_flow_state(
            session, user.id, {"flow": "guide_goal", "step": "goal", "nonce": nonce}
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_GOAL_PROMPT,
            reply_markup=keyboards.guide_goal_keyboard(nonce),
        )
        return


async def _handle_guided_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 3)
    if len(parts) != 4 or parts[0] != "g":
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    step, val, nonce = parts[1], parts[2], parts[3]
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    if user.safety_paused:
        await query.answer()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.SAFETY_PAUSED_REMINDER_TEXT,
            reply_markup=keyboards.safety_resume_keyboard(),
        )
        return

    state = user.flow_state
    if not isinstance(state, dict) or state.get("nonce") != nonce:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return

    if step == "cancel":
        await repo.update_user_flow_state(session, user.id, None)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.CHANGE_CANCELLED_TEXT)
        return

    if state.get("step") != step:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    active_plan_row = await repo.get_active_plan_for_date(session, user.id, today)
    if active_plan_row is None:
        active_list = await repo.list_active_plans_not_ended(session, user.id, today)
        active_plan_row = active_list[0] if active_list else None
    if active_plan_row is None:
        await query.answer(text=messages.CHANGE_STALE_ALERT, show_alert=True)
        return
    plan = WeeklyPlan.model_validate(active_plan_row.plan_json)

    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)

    if step == "mfrom":
        from_d = date.fromisoformat(val)
        week_end = plan.week_start_date + timedelta(days=6)
        targets = [
            plan.week_start_date + timedelta(days=i)
            for i in range(7)
            if (plan.week_start_date + timedelta(days=i)) >= today
            and (plan.week_start_date + timedelta(days=i)) != from_d
            and (plan.week_start_date + timedelta(days=i)) <= week_end
        ]
        if not targets:
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            await bot.send_message(chat_id=chat_id, text=messages.GUIDE_NO_TARGET_DATES_TEXT)
            return
        options = [(messages.format_date_human(d), d.isoformat()) for d in targets]
        await repo.update_user_flow_state(
            session,
            user.id,
            {**state, "step": "mto", "from_date": val},
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_MOVE_TO_PROMPT,
            reply_markup=keyboards.guide_dates_keyboard("mto", options, nonce),
        )
        return

    if step == "mto":
        action = {
            "intent": "move_session",
            "from_date": state["from_date"],
            "to_date": val,
        }
        await _present_change_confirmation(session, bot, chat_id, user.id, action)
        return

    if step == "sdur" and val in {"15", "20", "30"}:
        await repo.update_user_flow_state(
            session,
            user.id,
            {**state, "step": "sscope", "max_duration_min": int(val)},
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_SHORTEN_SCOPE_PROMPT,
            reply_markup=keyboards.guide_shorten_scope_keyboard(nonce),
        )
        return

    if step == "sscope" and val in {"today", "week"}:
        week_end = plan.week_start_date + timedelta(days=6)
        end_d = today if val == "today" else max(today, week_end)
        action = {
            "intent": "shorten_sessions",
            "max_duration_min": int(state["max_duration_min"]),
            "start_date": today.isoformat(),
            "end_date": end_d.isoformat(),
        }
        await _present_change_confirmation(session, bot, chat_id, user.id, action)
        return

    if step == "sdate":
        chosen_date = date.fromisoformat(val)
        sess = next((s for s in plan.sessions if s.date == chosen_date), None)
        if sess is None or not sess.exercises:
            await repo.update_user_flow_state(session, user.id, None)
            await session.commit()
            return
        ex_names = [ex.name for ex in sess.exercises]
        await repo.update_user_flow_state(
            session,
            user.id,
            {**state, "step": "sex", "exercise_names": ex_names},
        )
        await session.commit()
        await bot.send_message(
            chat_id=chat_id,
            text=messages.GUIDE_SWAP_EXERCISE_PROMPT,
            reply_markup=keyboards.guide_exercises_keyboard(ex_names, nonce),
        )
        return

    if step == "sex" and val.isdigit():
        names: list[str] = state.get("exercise_names", [])
        idx = int(val)
        if not (0 <= idx < len(names)):
            return
        action = {
            "intent": "exercise_restriction",
            "terms": [names[idx].strip().lower()],
            "start_date": today.isoformat(),
            "end_date": None,
        }
        await _present_change_confirmation(session, bot, chat_id, user.id, action)
        return

    if step == "goal":
        try:
            goal_enum = Goal(val)
        except ValueError:
            return
        action = {"intent": "goal_change", "new_goal": goal_enum.value}
        await _present_change_confirmation(session, bot, chat_id, user.id, action)
        return


async def _handle_history_callback(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "hist" or parts[1] != "show" or not parts[2].isdigit():
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    change_log_id = int(parts[2])
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    change_log = await repo.get_change_log_by_id(session, change_log_id)
    if change_log is None or change_log.user_id != user.id:
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    await query.answer()
    expl = change_log.explanation_json if isinstance(change_log.explanation_json, dict) else {}
    if expl.get("summary") or expl.get("changes"):
        chunks = messages.format_explanation_message(expl)
    else:
        raw_text = str(expl.get("text") or messages.format_history_entry(change_log))
        chunks = messages._split_long_message(raw_text)
    for chunk in chunks:
        await bot.send_message(chat_id=chat_id, text=chunk)


async def _handle_undo_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 1)
    if len(parts) != 2 or parts[0] != "undo" or not parts[1].isdigit():
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    change_log_id = int(parts[1])
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    change_log = await repo.get_change_log_by_id(session, change_log_id)
    if change_log is None or change_log.user_id != user.id:
        await query.answer(text=messages.UNDO_NOT_FOUND_TEXT, show_alert=True)
        return

    if change_log.user_decision != UserDecision.AUTO_APPLIED:
        await query.answer(text=messages.UNDO_NOT_AUTO_APPLIED_TEXT, show_alert=True)
        return

    to_version = await repo.get_plan_version_by_id(session, change_log.to_version_id)
    from_version = (
        await repo.get_plan_version_by_id(session, change_log.from_version_id)
        if change_log.from_version_id is not None
        else None
    )
    if (
        to_version is None
        or to_version.status != PlanStatus.ACTIVE
        or from_version is None
    ):
        await query.answer(text=messages.UNDO_SUPERSEDED_TEXT, show_alert=True)
        return

    now_fn: Callable[[str], datetime] = application.bot_data["now_fn"]
    today = now_fn(user.timezone).date()
    week_start = to_version.week_start_date
    week_end = week_start + timedelta(days=6)
    if today > week_end:
        await query.answer(text=messages.UNDO_WEEK_ENDED_TEXT, show_alert=True)
        return

    # Re-validate the previous plan under current constraints before restoring.
    from_plan = WeeklyPlan.model_validate(from_version.plan_json)
    to_plan = WeeklyPlan.model_validate(to_version.plan_json)
    profile = await repo.get_profile_by_user_id(session, user.id)
    equipment_rows = await repo.list_user_equipment(session, user.id)
    rules = await repo.list_availability_rules(session, user.id)
    override_rows = await repo.list_schedule_overrides(
        session, user.id, start_date=week_start, end_date=week_end
    )
    active_restrictions = await repo.list_active_user_restrictions(
        session, user.id, max(today, week_start)
    )

    slots = rules_to_slots(rules)
    overrides = [
        ScheduleOverrideData(
            start_date=ov.start_date,
            end_date=ov.end_date,
            max_duration_min=ov.max_duration_min,
            unavailable=ov.unavailable,
            note=ov.note,
        )
        for ov in override_rows
    ]
    restricted_terms: list[str] = []
    avoid_by_date: dict[date, set[MuscleGroup]] = {}
    for r in active_restrictions:
        if r.start_date > week_end:
            continue
        if r.kind == "exercise":
            for term in r.terms:
                low = term.strip().lower()
                if low and low not in restricted_terms:
                    restricted_terms.append(low)
        elif r.kind == "muscle_group":
            r_start = max(today, week_start, r.start_date)
            r_end = min(week_end, r.end_date) if r.end_date is not None else week_end
            curr = r_start
            while curr <= r_end:
                bucket = avoid_by_date.setdefault(curr, set())
                for m_str in r.terms:
                    try:
                        bucket.add(MuscleGroup(m_str))
                    except ValueError:
                        pass
                curr += timedelta(days=1)

    violations = validate_plan(
        from_plan,
        week_start_date=week_start,
        days_per_week=(profile.days_per_week if profile and profile.days_per_week else 3),
        session_length_min=(
            profile.session_length_min if profile and profile.session_length_min else 45
        ),
        slots=slots,
        overrides=overrides,
        equipment=[EquipmentType(row.item.value) for row in equipment_rows],
        intensity_cap=Intensity.HIGH,
        avoid_by_date=avoid_by_date,
        first_changeable_date=max(today, week_start),
        restricted_exercise_terms=restricted_terms,
    )
    if violations:
        await query.answer(text=messages.UNDO_INVALID_NOW_TEXT, show_alert=True)
        return

    undo_diff = diff_plans(to_plan, from_plan)
    next_version_number = await repo.get_next_plan_version_number(session, user.id)
    await repo.update_plan_version_status(session, to_version.id, PlanStatus.SUPERSEDED)
    restored_row = await repo.save_plan_version(
        session,
        user_id=user.id,
        version_number=next_version_number,
        week_start_date=week_start,
        status=PlanStatus.ACTIVE,
        plan_json=from_version.plan_json,
        created_by_event="undo",
    )
    await repo.update_change_log_decision(session, change_log.id, UserDecision.UNDONE)
    await repo.create_change_log(
        session,
        user_id=user.id,
        from_version_id=to_version.id,
        to_version_id=restored_row.id,
        diff_json=undo_diff.model_dump(mode="json"),
        explanation_json={
            "source": "template",
            "summary": messages.UNDO_SUCCESS_TEXT,
            "changes": [c.details for c in undo_diff.changes if c.details],
            "why": ["You tapped Undo on the previous automatic update."],
            "constraints": [],
            "impact": "Your earlier schedule for this week has been restored.",
        },
        user_decision=UserDecision.AUTO_APPLIED,
    )
    await session.commit()

    scheduler: AsyncIOScheduler | None = application.bot_data.get("scheduler")
    if scheduler is not None:
        dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
        await rebuild_user_jobs(
            scheduler,
            user.id,
            bot=bot,
            session_factory=application.bot_data["session_factory"],
            now_fn=now_fn,
            on_event_created=(
                dispatcher.dispatch_event if dispatcher is not None else dispatch_event
            ),
        )

    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    await bot.send_message(chat_id=chat_id, text=messages.UNDO_SUCCESS_TEXT)


async def _handle_weekly_review_callback(
    session: AsyncSession,
    application: Application,
    bot: Bot,
    chat_id: int,
    query: Any,
) -> None:
    parts = (query.data or "").split(":", 2)
    if len(parts) != 3 or parts[0] != "wk" or parts[1] not in {"ok", "repeat", "retry"}:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    action, target = parts[1], parts[2]
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    if action == "ok":
        if not target.isdigit():
            await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
            return
        plan_row = await repo.get_plan_version_by_id(session, int(target))
        if (
            plan_row is None
            or plan_row.user_id != user.id
            or plan_row.status != PlanStatus.PENDING_APPROVAL
        ):
            await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
            return

        # Only supersede an existing active plan for the SAME week (never the current week).
        existing_same_week = await repo.get_active_plan_for_date(
            session, user.id, plan_row.week_start_date
        )
        if existing_same_week is not None and existing_same_week.id != plan_row.id:
            await repo.update_plan_version_status(
                session, existing_same_week.id, PlanStatus.SUPERSEDED
            )

        await repo.update_plan_version_status(session, plan_row.id, PlanStatus.ACTIVE)
        change_log = await repo.get_change_log_for_to_version(session, plan_row.id)
        if change_log is not None and change_log.user_decision == UserDecision.PENDING:
            await repo.update_change_log_decision(
                session, change_log.id, UserDecision.ACCEPTED
            )
        await session.commit()

        scheduler: AsyncIOScheduler | None = application.bot_data.get("scheduler")
        if scheduler is not None:
            dispatcher: EventDispatcher | None = application.bot_data.get("event_dispatcher")
            await rebuild_user_jobs(
                scheduler,
                user.id,
                bot=bot,
                session_factory=application.bot_data["session_factory"],
                now_fn=application.bot_data["now_fn"],
                on_event_created=(
                    dispatcher.dispatch_event if dispatcher is not None else dispatch_event
                ),
            )

        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        await bot.send_message(chat_id=chat_id, text=messages.WEEKLY_REVIEW_ACCEPTED_TEXT)
        return

    if action == "repeat":
        if not target.isdigit():
            await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
            return
        plan_row = await repo.get_plan_version_by_id(session, int(target))
        if (
            plan_row is None
            or plan_row.user_id != user.id
            or plan_row.status != PlanStatus.PENDING_APPROVAL
        ):
            await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
            return
        source_week_start = plan_row.week_start_date - timedelta(days=7)
        source_plan = await repo.get_active_plan_for_date(
            session, user.id, source_week_start
        )
        if source_plan is None:
            source_plan = await repo.get_latest_plan_version_for_week(
                session, user.id, source_week_start
            )
        if source_plan is None:
            await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
            return

        ev = await repo.create_event(
            session,
            user_id=user.id,
            event_type=EVENT_WEEKLY_REVIEW_DUE,
            payload_json={
                "plan_version_id": source_plan.id,
                "week_start_date": source_week_start.isoformat(),
                "repeat_previous_week": True,
            },
            processed=False,
        )
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(reply_markup=None)
        _dispatch_for_app(application, ev.id)
        return

    # action == "retry"
    try:
        next_week_start = date.fromisoformat(target)
    except ValueError:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    source_week_start = next_week_start - timedelta(days=7)
    source_plan = await repo.get_active_plan_for_date(session, user.id, source_week_start)
    if source_plan is None:
        source_plan = await repo.get_latest_plan_version_for_week(
            session, user.id, source_week_start
        )
    if source_plan is None:
        await query.answer(text=messages.ADAPTATION_STALE_BUTTON_ALERT, show_alert=True)
        return

    ev = await repo.create_event(
        session,
        user_id=user.id,
        event_type=EVENT_WEEKLY_REVIEW_DUE,
        payload_json={
            "plan_version_id": source_plan.id,
            "week_start_date": source_week_start.isoformat(),
            "retry": True,
        },
        processed=False,
    )
    await session.commit()
    await query.answer()
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)
    _dispatch_for_app(application, ev.id)


async def callback_query_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if query is None or not _is_private_chat(update):
        return
    session_factory: async_sessionmaker[AsyncSession] = context.application.bot_data[
        "session_factory"
    ]
    chat_id = update.effective_chat.id

    async with session_factory() as session:
        if query.data == "safety:resume":
            await _handle_safety_resume_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("undo:"):
            await _handle_undo_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("hist:"):
            await _handle_history_callback(
                session=session,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("wk:"):
            await _handle_weekly_review_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("rst:"):
            await _handle_restriction_callback(
                session=session,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("ctx:"):
            await _handle_ctx_confirm_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("inj:"):
            await _handle_injury_duration_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("menu:"):
            await _handle_change_menu_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("g:"):
            await _handle_guided_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("plan:"):
            await _handle_plan_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("ci:"):
            await _handle_checkin_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("sl:"):
            await _handle_session_log_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return
        if query.data and query.data.startswith("chg:"):
            await _handle_change_proposal_callback(
                session=session,
                application=context.application,
                bot=context.bot,
                chat_id=chat_id,
                query=query,
            )
            return

        confirmed_user_id = await onboarding.handle_onboarding_callback(
            session=session,
            bot=context.bot,
            chat_id=chat_id,
            query=query,
        )

    if confirmed_user_id is not None:
        schedule_initial_plan_generation(
            context.application, context.bot, chat_id, confirmed_user_id
        )


def build_telegram_application(
    *,
    bot: Bot | None = None,
    token: str | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    default_timezone: str | None = None,
    llm_client: AsyncGroq | None = None,
    llm_model: str | None = None,
    now_fn: Callable[[str], datetime] | None = None,
    scheduler: AsyncIOScheduler | None = None,
    event_dispatcher: EventDispatcher | None = None,
) -> Application:
    """Create a webhook-mode python-telegram-bot Application with all handlers registered."""
    builder = ApplicationBuilder().updater(None)
    if bot is not None:
        builder = builder.bot(bot)
    else:
        resolved_token = token if token is not None else get_settings().TELEGRAM_BOT_TOKEN
        builder = builder.token(resolved_token)

    application = builder.build()
    application.bot_data["session_factory"] = (
        session_factory if session_factory is not None else get_async_session_factory()
    )
    application.bot_data["default_timezone"] = (
        default_timezone if default_timezone is not None else get_settings().DEFAULT_TIMEZONE
    )
    application.bot_data["llm_client"] = llm_client
    application.bot_data["llm_model"] = llm_model
    application.bot_data["now_fn"] = now_fn if now_fn is not None else _default_now_in_tz
    application.bot_data["plan_locks"] = {}
    application.bot_data["background_tasks"] = set()
    application.bot_data["scheduler"] = scheduler
    application.bot_data["event_dispatcher"] = event_dispatcher

    application.add_handler(CommandHandler("start", start_command, filters=_PRIVATE_MESSAGE_FILTER))
    application.add_handler(CommandHandler("help", help_command, filters=_PRIVATE_MESSAGE_FILTER))
    application.add_handler(
        CommandHandler("settings", settings_command, filters=_PRIVATE_MESSAGE_FILTER)
    )
    application.add_handler(CommandHandler("plan", plan_command, filters=_PRIVATE_MESSAGE_FILTER))
    application.add_handler(CommandHandler("today", today_command, filters=_PRIVATE_MESSAGE_FILTER))
    application.add_handler(
        CommandHandler("history", history_command, filters=_PRIVATE_MESSAGE_FILTER)
    )
    application.add_handler(
        CommandHandler("restrictions", restrictions_command, filters=_PRIVATE_MESSAGE_FILTER)
    )
    application.add_handler(CallbackQueryHandler(callback_query_handler))
    application.add_handler(
        MessageHandler(
            _PRIVATE_MESSAGE_FILTER & filters.TEXT & ~filters.COMMAND,
            text_message_handler,
        )
    )
    return application
