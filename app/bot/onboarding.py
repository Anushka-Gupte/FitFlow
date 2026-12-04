"""Telegram onboarding state machine and input validators."""

from __future__ import annotations

import re
from datetime import date, time, timedelta
from typing import Final

from groq import AsyncGroq
from sqlalchemy.ext.asyncio import AsyncSession
from telegram import Bot, CallbackQuery

from app.agents.context_agent import (
    check_availability_feasibility,
    parse_availability,
    validate_and_merge_windows,
)
from app.agents.llm_client import LLMCallError, LLMOutputError
from app.agents.planner_agent import rules_to_slots
from app.bot import keyboards, messages
from app.core.safety import find_red_flags
from app.db import repositories as repo
from app.db.models import AvailabilitySource, EquipmentItem, FitnessLevel, Goal

STEP_GOAL: Final[str] = "goal"
STEP_LEVEL: Final[str] = "level"
STEP_AGE: Final[str] = "age"
STEP_WEIGHT: Final[str] = "weight"
STEP_HEIGHT: Final[str] = "height"
STEP_EQUIPMENT: Final[str] = "equipment"
STEP_DAYS: Final[str] = "days"
STEP_SESSION_LENGTH: Final[str] = "session_length"
STEP_BUSY_TIMES: Final[str] = "busy_times"
STEP_AVAILABILITY_CONFIRM: Final[str] = "availability_confirm"
STEP_LIMITATIONS: Final[str] = "limitations"
STEP_MEDICAL_GATE: Final[str] = "medical_gate"
STEP_REMINDER_TIME: Final[str] = "reminder_time"
STEP_SUMMARY: Final[str] = "summary"
STEP_DONE: Final[str] = "done"
STEP_STOPPED: Final[str] = "stopped"

BUTTON_ONLY_STEPS: Final[frozenset[str]] = frozenset(
    {
        STEP_GOAL,
        STEP_LEVEL,
        STEP_EQUIPMENT,
        STEP_DAYS,
        STEP_SESSION_LENGTH,
        STEP_AVAILABILITY_CONFIRM,
        STEP_MEDICAL_GATE,
        STEP_SUMMARY,
    }
)

_AGE_RE = re.compile(r"^[0-9]+$")
_DECIMAL_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")
_TIME_24H_RE = re.compile(r"^([0-9]{1,2}):([0-9]{2})$")
_TIME_12H_RE = re.compile(r"^([0-9]{1,2}):([0-9]{2}) ?([AaPp][Mm])$")

_VALID_DAYS: Final[frozenset[int]] = frozenset({2, 3, 4, 5})
_VALID_SESSION_LENGTHS: Final[frozenset[int]] = frozenset({30, 45, 60})


def next_monday_after(today: date) -> date:
    """Return the first Monday strictly after `today`."""
    days_ahead = (7 - today.weekday()) % 7 or 7
    return today + timedelta(days=days_ahead)


def parse_age(raw: str) -> int | None:
    """Parse age: ASCII digits only, 14..80 inclusive."""
    text = raw.strip()
    if not _AGE_RE.fullmatch(text):
        return None
    value = int(text)
    if 14 <= value <= 80:
        return value
    return None


def parse_weight_kg(raw: str) -> float | None:
    """Parse weight in kg: digits with at most one decimal point, 30..250 inclusive."""
    text = raw.strip()
    if not _DECIMAL_RE.fullmatch(text):
        return None
    value = float(text)
    if 30.0 <= value <= 250.0:
        return value
    return None


def parse_height_cm(raw: str) -> float | None:
    """Parse height in cm: digits with at most one decimal point, 120..230 inclusive."""
    text = raw.strip()
    if not _DECIMAL_RE.fullmatch(text):
        return None
    value = float(text)
    if 120.0 <= value <= 230.0:
        return value
    return None


def parse_reminder_time(raw: str) -> time | None:
    """Parse 24-hour (H:MM / HH:MM) or 12-hour (H:MM AM/PM) reminder time."""
    text = raw.strip()

    match_24 = _TIME_24H_RE.fullmatch(text)
    if match_24:
        hour = int(match_24.group(1))
        minute = int(match_24.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return time(hour=hour, minute=minute)
        return None

    match_12 = _TIME_12H_RE.fullmatch(text)
    if match_12:
        hour = int(match_12.group(1))
        minute = int(match_12.group(2))
        meridiem = match_12.group(3).lower()
        if not (1 <= hour <= 12 and 0 <= minute <= 59):
            return None
        if meridiem == "am":
            hour_24 = 0 if hour == 12 else hour
        else:
            hour_24 = 12 if hour == 12 else hour + 12
        return time(hour=hour_24, minute=minute)

    return None


def parse_callback_data(data: str | None) -> tuple[str, str] | None:
    """Parse `ob:<step>:<value>` callback data."""
    if not data:
        return None
    parts = data.split(":", 2)
    if len(parts) != 3 or parts[0] != "ob" or not parts[1] or not parts[2]:
        return None
    return parts[1], parts[2]


async def send_step_prompt(
    bot: Bot,
    chat_id: int,
    step: str,
    session: AsyncSession,
    user_id: int,
) -> None:
    """Send the prompt (and keyboard, if applicable) for the given onboarding step."""
    if step == STEP_GOAL:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_GOAL,
            reply_markup=keyboards.goal_keyboard(),
        )
    elif step == STEP_LEVEL:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_LEVEL,
            reply_markup=keyboards.level_keyboard(),
        )
    elif step == STEP_AGE:
        await bot.send_message(chat_id=chat_id, text=messages.QUESTION_AGE)
    elif step == STEP_WEIGHT:
        await bot.send_message(chat_id=chat_id, text=messages.QUESTION_WEIGHT)
    elif step == STEP_HEIGHT:
        await bot.send_message(chat_id=chat_id, text=messages.QUESTION_HEIGHT)
    elif step == STEP_EQUIPMENT:
        selected = [row.item for row in await repo.list_user_equipment(session, user_id)]
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_EQUIPMENT,
            reply_markup=keyboards.equipment_keyboard(selected),
        )
    elif step == STEP_DAYS:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_DAYS,
            reply_markup=keyboards.days_keyboard(),
        )
    elif step == STEP_SESSION_LENGTH:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_SESSION_LENGTH,
            reply_markup=keyboards.session_length_keyboard(),
        )
    elif step == STEP_BUSY_TIMES:
        await bot.send_message(chat_id=chat_id, text=messages.QUESTION_BUSY_TIMES)
    elif step == STEP_AVAILABILITY_CONFIRM:
        rules = await repo.list_availability_rules(session, user_id)
        slots = rules_to_slots(rules)
        if not slots:
            await repo.update_user_onboarding(session, user_id, onboarding_step=STEP_BUSY_TIMES)
            await session.commit()
            await bot.send_message(chat_id=chat_id, text=messages.QUESTION_BUSY_TIMES)
            return
        await bot.send_message(
            chat_id=chat_id,
            text=messages.format_availability_confirm(slots),
            reply_markup=keyboards.availability_confirm_keyboard(),
        )
    elif step == STEP_LIMITATIONS:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.QUESTION_LIMITATIONS,
            reply_markup=keyboards.limitations_keyboard(),
        )
    elif step == STEP_MEDICAL_GATE:
        await bot.send_message(
            chat_id=chat_id,
            text=messages.MEDICAL_GATE_TEXT,
            reply_markup=keyboards.medical_gate_keyboard(),
        )
    elif step == STEP_REMINDER_TIME:
        await bot.send_message(chat_id=chat_id, text=messages.QUESTION_REMINDER_TIME)
    elif step == STEP_SUMMARY:
        profile = await repo.get_profile_by_user_id(session, user_id)
        selected = [row.item for row in await repo.list_user_equipment(session, user_id)]
        slots = rules_to_slots(await repo.list_availability_rules(session, user_id))
        if profile is None:
            await repo.update_user_onboarding(session, user_id, onboarding_step=STEP_GOAL)
            await session.commit()
            await send_step_prompt(bot, chat_id, STEP_GOAL, session, user_id)
            return
        await bot.send_message(
            chat_id=chat_id,
            text=messages.format_summary(profile, selected, slots),
            reply_markup=keyboards.summary_keyboard(),
        )


async def handle_start_command(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    default_timezone: str,
) -> None:
    """Handle /start in a private chat."""
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)

    if user is None:
        user = await repo.create_user(
            session,
            telegram_chat_id=chat_id,
            timezone=default_timezone,
            onboarding_step=STEP_GOAL,
            onboarding_complete=False,
        )
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_GOAL, session, user.id)
        return

    if user.onboarding_complete or user.onboarding_step == STEP_DONE:
        await bot.send_message(chat_id=chat_id, text=messages.ALREADY_ONBOARDED_TEXT)
        return

    if user.onboarding_step == STEP_STOPPED:
        await repo.reset_user_onboarding_data(session, user.id)
        await repo.update_user_onboarding(
            session,
            user.id,
            onboarding_step=STEP_GOAL,
            onboarding_complete=False,
        )
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_GOAL, session, user.id)
        return

    step = user.onboarding_step or STEP_GOAL
    if user.onboarding_step is None:
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_GOAL)
        await session.commit()
    await send_step_prompt(bot, chat_id, step, session, user.id)


async def handle_onboarding_text(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    llm_client: AsyncGroq | None = None,
    llm_model: str | None = None,
) -> None:
    """Handle free-text messages during onboarding."""
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None or user.onboarding_step == STEP_STOPPED:
        await bot.send_message(chat_id=chat_id, text=messages.SEND_START_TO_BEGIN_TEXT)
        return

    if user.onboarding_complete or user.onboarding_step == STEP_DONE:
        await bot.send_message(chat_id=chat_id, text=messages.ALREADY_ONBOARDED_TEXT)
        return

    step = user.onboarding_step or STEP_GOAL

    if step in BUTTON_ONLY_STEPS:
        await bot.send_message(chat_id=chat_id, text=messages.USE_BUTTONS_ERROR_TEXT)
        await send_step_prompt(bot, chat_id, step, session, user.id)
        return

    if step == STEP_AGE:
        age = parse_age(text)
        if age is None:
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_INVALID_AGE)
            await send_step_prompt(bot, chat_id, STEP_AGE, session, user.id)
            return
        await repo.save_profile(session, user.id, age=age)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_WEIGHT)
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_WEIGHT, session, user.id)
        return

    if step == STEP_WEIGHT:
        weight = parse_weight_kg(text)
        if weight is None:
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_INVALID_WEIGHT)
            await send_step_prompt(bot, chat_id, STEP_WEIGHT, session, user.id)
            return
        await repo.save_profile(session, user.id, weight_kg=weight)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_HEIGHT)
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_HEIGHT, session, user.id)
        return

    if step == STEP_HEIGHT:
        height = parse_height_cm(text)
        if height is None:
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_INVALID_HEIGHT)
            await send_step_prompt(bot, chat_id, STEP_HEIGHT, session, user.id)
            return
        await repo.save_profile(session, user.id, height_cm=height)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_EQUIPMENT)
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_EQUIPMENT, session, user.id)
        return

    if step == STEP_BUSY_TIMES:
        if not text.strip():
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_EMPTY_TEXT)
            await send_step_prompt(bot, chat_id, STEP_BUSY_TIMES, session, user.id)
            return
        profile = await repo.save_profile(session, user.id, busy_times_text=text)
        await session.commit()

        try:
            parsed = await parse_availability(text, client=llm_client, model=llm_model)
        except (LLMOutputError, LLMCallError):
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_AVAILABILITY_PARSE_FAILED)
            await send_step_prompt(bot, chat_id, STEP_BUSY_TIMES, session, user.id)
            return

        if parsed.needs_clarification:
            question = parsed.clarification_question or messages.QUESTION_BUSY_TIMES
            await bot.send_message(chat_id=chat_id, text=question)
            return

        slots = validate_and_merge_windows(parsed)
        await repo.delete_availability_rules_by_source(
            session, user.id, AvailabilitySource.ONBOARDING
        )
        for slot in slots:
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=slot.weekday,
                start_time=slot.start_time,
                end_time=slot.end_time,
                source=AvailabilitySource.ONBOARDING,
            )

        feasibility_error = check_availability_feasibility(
            slots,
            days_per_week=profile.days_per_week or 1,
            session_length_min=profile.session_length_min or 30,
        )
        if feasibility_error is not None:
            await repo.delete_availability_rules_by_source(
                session, user.id, AvailabilitySource.ONBOARDING
            )
            await session.commit()
            await bot.send_message(chat_id=chat_id, text=feasibility_error)
            await send_step_prompt(bot, chat_id, STEP_BUSY_TIMES, session, user.id)
            return

        await repo.update_user_onboarding(
            session, user.id, onboarding_step=STEP_AVAILABILITY_CONFIRM
        )
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_AVAILABILITY_CONFIRM, session, user.id)
        return

    if step == STEP_LIMITATIONS:
        if not text.strip():
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_EMPTY_TEXT)
            await send_step_prompt(bot, chat_id, STEP_LIMITATIONS, session, user.id)
            return
        await repo.save_profile(session, user.id, limitations_text=text)
        flags = find_red_flags(text)
        if flags:
            await repo.update_user_onboarding(
                session, user.id, onboarding_step=STEP_MEDICAL_GATE
            )
            await session.commit()
            await send_step_prompt(bot, chat_id, STEP_MEDICAL_GATE, session, user.id)
        else:
            await repo.update_user_onboarding(
                session, user.id, onboarding_step=STEP_REMINDER_TIME
            )
            await session.commit()
            await send_step_prompt(bot, chat_id, STEP_REMINDER_TIME, session, user.id)
        return

    if step == STEP_REMINDER_TIME:
        parsed_time = parse_reminder_time(text)
        if parsed_time is None:
            await bot.send_message(chat_id=chat_id, text=messages.ERROR_INVALID_REMINDER_TIME)
            await send_step_prompt(bot, chat_id, STEP_REMINDER_TIME, session, user.id)
            return
        await repo.save_profile(session, user.id, reminder_time=parsed_time)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_SUMMARY)
        await session.commit()
        await send_step_prompt(bot, chat_id, STEP_SUMMARY, session, user.id)
        return


async def _clear_keyboard(query: CallbackQuery) -> None:
    if query.message is not None:
        await query.edit_message_reply_markup(reply_markup=None)


async def handle_onboarding_callback(
    session: AsyncSession,
    bot: Bot,
    chat_id: int,
    query: CallbackQuery,
) -> int | None:
    """Handle `ob:<step>:<value>` callbacks. Returns user_id if plan generation should start."""
    parsed = parse_callback_data(query.data)
    if parsed is None:
        await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return None

    cb_step, cb_value = parsed
    user = await repo.get_user_by_telegram_chat_id(session, chat_id)
    if user is None or user.onboarding_step != cb_step:
        await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return None

    if cb_step == STEP_GOAL:
        try:
            goal = Goal(cb_value)
        except ValueError:
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None
        await repo.save_profile(session, user.id, goal=goal)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_LEVEL)
        await session.commit()
        await query.answer()
        await _clear_keyboard(query)
        await send_step_prompt(bot, chat_id, STEP_LEVEL, session, user.id)
        return None

    if cb_step == STEP_LEVEL:
        try:
            level = FitnessLevel(cb_value)
        except ValueError:
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None
        await repo.save_profile(session, user.id, level=level)
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_AGE)
        await session.commit()
        await query.answer()
        await _clear_keyboard(query)
        await send_step_prompt(bot, chat_id, STEP_AGE, session, user.id)
        return None

    if cb_step == STEP_EQUIPMENT:
        if cb_value == "done":
            selected = [row.item for row in await repo.list_user_equipment(session, user.id)]
            if not selected:
                await query.answer()
                await bot.send_message(
                    chat_id=chat_id, text=messages.ERROR_NO_EQUIPMENT_SELECTED
                )
                await send_step_prompt(bot, chat_id, STEP_EQUIPMENT, session, user.id)
                return None
            await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_DAYS)
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await send_step_prompt(bot, chat_id, STEP_DAYS, session, user.id)
            return None

        try:
            item = EquipmentItem(cb_value)
        except ValueError:
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None

        _, selected_items = await repo.toggle_user_equipment(session, user.id, item)
        await session.commit()
        await query.answer()
        if query.message is not None:
            await query.edit_message_reply_markup(
                reply_markup=keyboards.equipment_keyboard(selected_items)
            )
        return None

    if cb_step == STEP_DAYS:
        if not cb_value.isdigit() or int(cb_value) not in _VALID_DAYS:
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None
        await repo.save_profile(session, user.id, days_per_week=int(cb_value))
        await repo.update_user_onboarding(
            session, user.id, onboarding_step=STEP_SESSION_LENGTH
        )
        await session.commit()
        await query.answer()
        await _clear_keyboard(query)
        await send_step_prompt(bot, chat_id, STEP_SESSION_LENGTH, session, user.id)
        return None

    if cb_step == STEP_SESSION_LENGTH:
        if not cb_value.isdigit() or int(cb_value) not in _VALID_SESSION_LENGTHS:
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None
        await repo.save_profile(session, user.id, session_length_min=int(cb_value))
        await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_BUSY_TIMES)
        await session.commit()
        await query.answer()
        await _clear_keyboard(query)
        await send_step_prompt(bot, chat_id, STEP_BUSY_TIMES, session, user.id)
        return None

    if cb_step == STEP_AVAILABILITY_CONFIRM:
        if cb_value == "confirm":
            await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_LIMITATIONS)
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await send_step_prompt(bot, chat_id, STEP_LIMITATIONS, session, user.id)
            return None
        if cb_value == "reenter":
            await repo.delete_availability_rules_by_source(
                session, user.id, AvailabilitySource.ONBOARDING
            )
            await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_BUSY_TIMES)
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await send_step_prompt(bot, chat_id, STEP_BUSY_TIMES, session, user.id)
            return None
        await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return None

    if cb_step == STEP_LIMITATIONS:
        if cb_value != "none":
            await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
            return None
        await repo.save_profile(session, user.id, limitations_text="None")
        await repo.update_user_onboarding(
            session, user.id, onboarding_step=STEP_REMINDER_TIME
        )
        await session.commit()
        await query.answer()
        await _clear_keyboard(query)
        await send_step_prompt(bot, chat_id, STEP_REMINDER_TIME, session, user.id)
        return None

    if cb_step == STEP_MEDICAL_GATE:
        if cb_value == "continue":
            await repo.save_profile(session, user.id, medical_clearance=True)
            await repo.update_user_onboarding(
                session, user.id, onboarding_step=STEP_REMINDER_TIME
            )
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await send_step_prompt(bot, chat_id, STEP_REMINDER_TIME, session, user.id)
            return None
        if cb_value == "stop":
            await repo.save_profile(session, user.id, medical_clearance=False)
            await repo.update_user_onboarding(session, user.id, onboarding_step=STEP_STOPPED)
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await bot.send_message(chat_id=chat_id, text=messages.STOPPED_TEXT)
            return None
        await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return None

    if cb_step == STEP_SUMMARY:
        if cb_value == "confirm":
            await repo.update_user_onboarding(
                session,
                user.id,
                onboarding_step=STEP_DONE,
                onboarding_complete=True,
            )
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await bot.send_message(chat_id=chat_id, text=messages.PLAN_GENERATING_TEXT)
            return user.id
        if cb_value == "restart":
            await repo.reset_user_onboarding_data(session, user.id)
            await repo.update_user_onboarding(
                session,
                user.id,
                onboarding_step=STEP_GOAL,
                onboarding_complete=False,
            )
            await session.commit()
            await query.answer()
            await _clear_keyboard(query)
            await send_step_prompt(bot, chat_id, STEP_GOAL, session, user.id)
            return None
        await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
        return None

    await query.answer(text=messages.STALE_BUTTON_ALERT_TEXT, show_alert=True)
    return None
