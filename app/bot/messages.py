"""User-facing Telegram message templates."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any, Final

from app.agents.explainer_agent import CONSTRAINT_MESSAGES
from app.agents.schemas import (
    AvailabilitySlot,
    Focus,
    PlanDiff,
    Session,
    Violation,
    WeeklyPlan,
    WeeklyStats,
)
from app.db.models import (
    ChangeLog,
    EquipmentItem,
    FitnessLevel,
    Goal,
    PlanStatus,
    Profile,
    UserDecision,
    UserRestriction,
)

MAX_TELEGRAM_MESSAGE_LEN: Final[int] = 4000

WEEKDAY_NAMES: Final[tuple[str, ...]] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

WEEKDAY_SHORT: Final[tuple[str, ...]] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

MONTH_SHORT: Final[tuple[str, ...]] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

MEDICAL_DISCLAIMER_TEXT: Final[str] = (
    "This bot gives general fitness guidance and is not medical advice. "
    "If you have a health condition or feel unwell, talk to a doctor before exercising. "
    "Stop and get medical help if you feel sharp pain, dizziness, chest pain or trouble breathing."
)

RATE_LIMIT_NOTICE_TEXT: Final[str] = (
    "You're sending messages too quickly. Please wait a minute and try again."
)

RATE_LIMIT_CALLBACK_ALERT_TEXT: Final[str] = (
    "Too many taps too quickly. Please wait a minute and try again."
)

HELP_TEXT = (
    "Available commands:\n"
    "/start - Start or resume onboarding\n"
    "/plan - View your weekly workout plan\n"
    "/today - View today's scheduled workout\n"
    "/history - View recent plan changes\n"
    "/restrictions - View or remove active exercise/injury restrictions\n"
    "/help - Show available commands\n"
    "/settings - Manage your settings\n\n"
    f"{MEDICAL_DISCLAIMER_TEXT}"
)

SETTINGS_UNAVAILABLE_TEXT = "Settings are not available yet."

ALREADY_ONBOARDED_TEXT = "Your profile is already set up."

SEND_START_TO_BEGIN_TEXT = "Please send /start to set up your profile."

USE_BUTTONS_ERROR_TEXT = "Please use the buttons below to answer this question."

STALE_BUTTON_ALERT_TEXT = "That question is no longer active."

QUESTION_GOAL = "What is your main fitness goal?"
QUESTION_LEVEL = "What is your current training experience level?"
QUESTION_AGE = "How old are you? (Enter a whole number between 14 and 80.)"
QUESTION_WEIGHT = "What is your weight in kg? (30 to 250, use a dot for decimals if needed.)"
QUESTION_HEIGHT = "What is your height in cm? (120 to 230, use a dot for decimals if needed.)"
QUESTION_EQUIPMENT = "What equipment do you have access to? Tap all that apply, then tap Done."
QUESTION_DAYS = "How many days per week do you want to train?"
QUESTION_SESSION_LENGTH = "How long should each workout session be?"
QUESTION_BUSY_TIMES = (
    "Tell me about your usual busy and free times during the week "
    "(e.g. 'Busy Mon-Fri 9am-6pm, free mornings before 8am or evenings after 7pm')."
)
QUESTION_LIMITATIONS = (
    "Do you have any injuries, pain, or medical conditions I should know about? "
    "Type them below, or tap None."
)
QUESTION_REMINDER_TIME = (
    "What time would you like your daily reminder? "
    "(Examples: 7:30 AM or 19:05)"
)

ERROR_INVALID_AGE = "Please enter a whole number between 14 and 80 (digits only)."
ERROR_INVALID_WEIGHT = (
    "Please enter a valid weight in kg between 30 and 250 "
    "(digits with at most one decimal point, e.g. 72 or 72.5)."
)
ERROR_INVALID_HEIGHT = (
    "Please enter a valid height in cm between 120 and 230 "
    "(digits with at most one decimal point, e.g. 175 or 175.5)."
)
ERROR_NO_EQUIPMENT_SELECTED = "Please select at least one equipment option before tapping Done."
ERROR_EMPTY_TEXT = "Please enter a non-empty response."
ERROR_INVALID_REMINDER_TIME = (
    "Please enter a valid time with minutes (examples: 7:30 AM or 19:05)."
)
ERROR_AVAILABILITY_PARSE_FAILED = (
    "I could not read your schedule from that message. "
    "Please share your free days and times again."
)

MEDICAL_GATE_TEXT = (
    "Please note: this bot provides general fitness guidance only and is not medical advice. "
    "Because you mentioned a potentially serious health or medical condition, "
    "you should consult a doctor before starting a workout program."
)

STOPPED_TEXT = (
    "Understood — we will stop for now. "
    "Send /start whenever you want to begin again."
)

PLAN_GENERATING_TEXT = "Your profile is saved! Building your weekly workout plan now..."

PLAN_GENERATION_FAILED_TEXT = (
    "Sorry, I could not build your workout plan right now. Please tap Try again."
)

PLAN_APPROVED_TEXT = "Your weekly workout plan is now active! Use /today or /plan anytime."

PLAN_CHANGES_UNAVAILABLE_TEXT = "Plan changes are not available yet."

PLAN_STALE_BUTTON_ALERT_TEXT = "That plan action is no longer valid."

NO_PLAN_YET_TEXT = "You don't have a workout plan yet."

PLAN_PENDING_NOTE_TEXT = "Note: this plan is still awaiting your approval (/plan)."

CHECKIN_REST_DAY_PROMPT = "Today is a rest day. How are you feeling?"
CHECKIN_MUSCLES_PROMPT = "Which muscle groups feel sore? Tap all that apply, then tap Done."
CHECKIN_NO_MUSCLES_ERROR = "Please select at least one muscle group before tapping Done."
CHECKIN_SORENESS_PROMPT = "How sore do they feel overall? (1 = mild, 5 = very sore)"
CHECKIN_SLEEP_PROMPT = "How much sleep did you get last night?"
CHECKIN_STALE_ALERT = "This check-in is no longer active."

SESSION_LOG_RPE_PROMPT = "How hard was the session? Rate RPE from 1 (very easy) to 10 (max effort)."
SESSION_LOG_WEIGHTS_PROMPT = "Log weights?"
SESSION_LOG_SAVED_TEXT = "Workout logged. Nice work!"
SESSION_LOG_SKIPPED_TEXT = "Got it — marked today's session as skipped."
SESSION_LOG_PARTIAL_TEXT = "Got it — marked today's session as partially completed."
SESSION_LOG_WEIGHTS_DONE_TEXT = "All exercises logged. Great job!"
SESSION_LOG_WEIGHTS_STOPPED_TEXT = "Stopped logging exercises. Your workout log is saved."
SESSION_LOG_STALE_ALERT = "This workout log action is no longer active."
SESSION_LOG_INVALID_EXERCISE_ERROR = (
    "Invalid format. Use 'sets x reps @ kg' (e.g. 3 x 10 @ 40). "
    "Sets 1-10, reps 1-50, weight 0-500 with at most one decimal."
)
SESSION_LOG_INVALID_BODYWEIGHT_ERROR = (
    "Invalid format. Use 'sets x reps' or 'sets x reps @ kg' (e.g. 3 x 12). "
    "Sets 1-10, reps 1-50, weight 0-500 with at most one decimal."
)

ADAPTATION_ERROR_UNCHANGED_TEXT = (
    "I ran into an issue while checking your plan, so your current plan stays unchanged."
)
ADAPTATION_NO_CHANGE_TEXT = "Your current plan already fits well, so no changes are needed."
ADAPTATION_ACCEPTED_TEXT = "Plan update accepted! Your updated weekly plan is now active."
ADAPTATION_KEPT_ORIGINAL_TEXT = "Understood — keeping your original weekly plan."
ADAPTATION_STALE_BUTTON_ALERT = "That plan change proposal is no longer active."

SAFETY_PAUSE_MESSAGE = (
    "Please stop exercising now. Seek medical help right away if you have chest pain, "
    "trouble breathing, dizziness, fainting, numbness, or severe pain.\n\n"
    "Workout reminders and plan changes are paused. "
    "Tap the button below when you are ready to continue."
)
SAFETY_PAUSED_REMINDER_TEXT = (
    "Training reminders and plan changes are currently paused for your safety. "
    "Tap the button below when you are ready to continue."
)
SAFETY_RESUMED_TEXT = (
    "Workout reminders and plan changes are back on. "
    "If anything still worries you, please have it checked with a doctor."
)
SAFETY_PAUSED_NOTICE_LINE = "Note: training messages and plan changes are currently paused."
SAFETY_RESUME_STALE_ALERT = "Your training messages are not currently paused."

PLAN_APPROVE_FIRST_TEXT = "Tap Looks good first, then changes can be made."
CHANGE_NEEDS_ACTIVE_PLAN_TEXT = "You need an active plan before making changes."
CHANGE_NEEDS_APPROVAL_FIRST_TEXT = (
    "Your plan is still awaiting approval. Tap Looks good first, then changes can be made."
)
CHANGE_TEXT_TOO_LONG_TEXT = (
    "That message is a bit too long. Please shorten it to 500 characters or fewer."
)
CHANGE_PARSE_ERROR_TEXT = (
    "Sorry, I could not process that request right now. You can try again using Change something."
)
CHANGE_OTHER_TEXT = (
    "I can help you move a session, shorten workouts, update your free times or equipment, "
    "avoid an exercise, report an injury or soreness, or change your goal."
)
CHANGE_MENU_TEXT = "What would you like to change?"
CHANGE_CANCELLED_TEXT = "Change cancelled. Your current plan stays unchanged."
CHANGE_CONFIRM_PENDING_TEXT = (
    "Please tap Confirm or Cancel on the change card above first."
)
CHANGE_STALE_ALERT = "That change request is no longer active."
CHANGE_GOAL_SAVED_TEXT = (
    "Your goal has been updated. It will take effect when next week's plan is made."
)
CHANGE_ALREADY_FITS_TEXT = "Your plan already fits this change, so no edits are needed."
CHANGE_APPLIED_WAIT_TEXT = "Got it — checking your plan now..."

INJURY_DURATION_PROMPT = "How long should we avoid this area?"
INJURY_FREE_TEXT_PROMPT = "Tell me what hurts or feels sore, and for how long."
GUIDE_MOVE_FROM_PROMPT = "Which upcoming workout would you like to move?"
GUIDE_MOVE_TO_PROMPT = "Which day would you like to move it to?"
GUIDE_NO_MOVABLE_SESSIONS_TEXT = "There are no upcoming unlogged workouts left this week to move."
GUIDE_NO_TARGET_DATES_TEXT = "There are no other upcoming dates left in this plan week."
GUIDE_SHORTEN_DURATION_PROMPT = "How long should your workouts be?"
GUIDE_SHORTEN_SCOPE_PROMPT = "Apply this shorter duration to:"
GUIDE_SWAP_DATE_PROMPT = "Which upcoming workout has the exercise you want to swap?"
GUIDE_SWAP_EXERCISE_PROMPT = "Which exercise would you like to avoid?"
GUIDE_GOAL_PROMPT = "Which new goal would you like?"

NO_ACTIVE_RESTRICTIONS_TEXT = "You have no active exercise or injury restrictions."
RESTRICTION_REMOVED_TEXT = (
    "Restriction removed. Your current plan is unchanged, and future plans may include it again."
)
RESTRICTION_STALE_ALERT = "That restriction is already removed."

_VIOLATION_PLAIN_MAP: dict[str, str] = {
    "NO_SLOT": "there is no free time slot on that day",
    "SESSION_EXCEEDS_SLOT": "the workout is longer than the available time slot",
    "SAME_MUSCLE_TOO_SOON": "the same muscle group would be trained hard too close together",
    "TOO_MANY_CONSECUTIVE_DAYS": "it would create too many training days in a row",
    "TOO_FEW_REST_DAYS": "it would leave too few rest days in the week",
    "TWO_SESSIONS_SAME_DAY": "there is already another workout scheduled on that day",
    "AVOIDED_MUSCLE_TRAINED": "that day avoids a sore or injured muscle group",
    "RESTRICTED_EXERCISE": "an exercise on that day is restricted",
    "INTENSITY_ABOVE_CAP": "the workout intensity exceeds your recovery limit for that day",
    "EQUIPMENT_MISMATCH": "required equipment is not available",
    "VOLUME_JUMP": "weekly training volume would jump too much",
    "DAYS_MISMATCH": "the number of training days would not match your weekly target",
    "DATE_OUTSIDE_WEEK": "that date is outside your current plan week",
    "TOO_MANY_CHANGES": "it would require changing too many days",
}

GOAL_LABELS: dict[Goal, str] = {
    Goal.FAT_LOSS: "Fat loss",
    Goal.MUSCLE_GAIN: "Muscle gain",
    Goal.STRENGTH: "Strength",
    Goal.GENERAL_FITNESS: "General fitness",
}

LEVEL_LABELS: dict[FitnessLevel, str] = {
    FitnessLevel.BEGINNER: "Beginner",
    FitnessLevel.INTERMEDIATE: "Intermediate",
    FitnessLevel.ADVANCED: "Advanced",
}

EQUIPMENT_LABELS: dict[EquipmentItem, str] = {
    EquipmentItem.GYM: "Gym",
    EquipmentItem.DUMBBELLS: "Dumbbells",
    EquipmentItem.BANDS: "Bands",
    EquipmentItem.BODYWEIGHT: "Bodyweight only",
}

FOCUS_LABELS: dict[Focus, str] = {
    Focus.UPPER: "Upper",
    Focus.LOWER: "Lower",
    Focus.FULL_BODY: "Full body",
    Focus.PUSH: "Push",
    Focus.PULL: "Pull",
    Focus.LEGS: "Legs",
    Focus.CORE: "Core",
    Focus.CARDIO: "Cardio",
    Focus.MOBILITY: "Mobility",
    Focus.REST: "Rest",
}


def format_availability_lines(slots: Sequence[AvailabilitySlot]) -> list[str]:
    """Format availability slots grouped by weekday name."""
    by_day: dict[int, list[str]] = {}
    for slot in sorted(slots, key=lambda s: (s.weekday, s.start_time)):
        window_str = f"{slot.start_time.strftime('%H:%M')}-{slot.end_time.strftime('%H:%M')}"
        by_day.setdefault(slot.weekday, []).append(window_str)
    return [
        f"- {WEEKDAY_NAMES[weekday]}: {', '.join(windows)}"
        for weekday, windows in sorted(by_day.items())
    ]


def format_availability_confirm(slots: Sequence[AvailabilitySlot]) -> str:
    """Format the availability confirmation message."""
    lines = ["Here are the free workout windows I understood:"]
    lines.extend(format_availability_lines(slots))
    lines.append("\nDoes this look right?")
    return "\n".join(lines)


def format_summary(
    profile: Profile,
    equipment_items: Sequence[EquipmentItem],
    slots: Sequence[AvailabilitySlot] = (),
) -> str:
    """Format the onboarding confirmation summary message."""
    goal_str = GOAL_LABELS.get(profile.goal, "Not set") if profile.goal else "Not set"
    level_str = LEVEL_LABELS.get(profile.level, "Not set") if profile.level else "Not set"
    equipment_str = (
        ", ".join(EQUIPMENT_LABELS[item] for item in equipment_items)
        if equipment_items
        else "None"
    )
    reminder_str = profile.reminder_time.strftime("%H:%M") if profile.reminder_time else "Not set"

    lines = [
        "Please review your profile:",
        f"- Goal: {goal_str}",
        f"- Experience: {level_str}",
        f"- Age: {profile.age}",
        f"- Weight: {profile.weight_kg} kg",
        f"- Height: {profile.height_cm} cm",
        f"- Equipment: {equipment_str}",
        f"- Training days/week: {profile.days_per_week}",
        f"- Session length: {profile.session_length_min} min",
    ]
    if slots:
        lines.append("- Free windows:")
        lines.extend(f"  {line}" for line in format_availability_lines(slots))
    else:
        lines.append(f"- Busy/free times: {profile.busy_times_text}")
    lines.append(f"- Limitations: {profile.limitations_text}")
    if profile.medical_clearance is True:
        lines.append("- Medical clearance: Confirmed")
    lines.append(f"- Daily reminder: {reminder_str}")
    lines.append("\nConfirm to save, or tap Start over to redo.")
    return "\n".join(lines)


def format_plan_summary(
    plan: WeeklyPlan,
    status: PlanStatus,
    *,
    next_week_label: bool = False,
) -> str:
    """Build a deterministic weekly plan summary (no LLM)."""
    sessions_by_date: dict[date, Session] = {s.date: s for s in plan.sessions}
    status_label = (
        "Pending approval" if status == PlanStatus.PENDING_APPROVAL else status.value.capitalize()
    )
    prefix = "Next Week's Plan" if next_week_label else "Weekly Plan"
    lines = [
        f"{prefix} (week of {plan.week_start_date.isoformat()}) — {status_label}",
        "",
    ]
    for offset in range(7):
        day_date = plan.week_start_date + timedelta(days=offset)
        day_label = f"{WEEKDAY_SHORT[day_date.weekday()]} {day_date.isoformat()}"
        session = sessions_by_date.get(day_date)
        if session is None or session.focus == Focus.REST:
            lines.append(f"- {day_label}: Rest")
        else:
            focus_str = FOCUS_LABELS.get(session.focus, session.focus.value)
            start_str = session.start_time.strftime("%H:%M")
            lines.append(
                f"- {day_label}: {start_str} | {focus_str} | {session.duration_min} min"
            )
    return "\n".join(lines)


def _split_long_message(text: str, max_len: int = MAX_TELEGRAM_MESSAGE_LEN) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    for line in text.splitlines():
        if len(line) > max_len:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            for start in range(0, len(line), max_len):
                chunks.append(line[start : start + max_len])
            continue
        added_len = len(line) + (1 if current_lines else 0)
        if current_len + added_len > max_len:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added_len
    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def format_session_details(session: Session) -> list[str]:
    """Format one training session's exercises, split so every chunk is <= 4000 chars."""
    day_label = f"{WEEKDAY_NAMES[session.date.weekday()]} {session.date.isoformat()}"
    focus_str = FOCUS_LABELS.get(session.focus, session.focus.value)
    lines = [
        f"{day_label} — {session.start_time.strftime('%H:%M')} | "
        f"{focus_str} ({session.duration_min} min, {session.intensity.value})"
    ]
    for idx, ex in enumerate(session.exercises, start=1):
        prescription = (
            f"{ex.sets}x{ex.reps} reps"
            if ex.reps is not None
            else f"{ex.sets}x{ex.duration_sec}s"
        )
        line = f"{idx}. {ex.name}: {prescription}, rest {ex.rest_sec}s"
        if ex.notes:
            line += f" ({ex.notes})"
        lines.append(line)
    return _split_long_message("\n".join(lines))


def format_today_message(plan: WeeklyPlan, today: date, status: PlanStatus) -> str:
    """Format the /today response for a given date in the user's timezone."""
    week_end = plan.week_start_date + timedelta(days=6)
    lines: list[str] = []
    if status == PlanStatus.PENDING_APPROVAL:
        lines.append(PLAN_PENDING_NOTE_TEXT)

    if today < plan.week_start_date or today > week_end:
        lines.append(
            f"Today ({today.isoformat()}) is outside your current plan week "
            f"({plan.week_start_date.isoformat()} to {week_end.isoformat()})."
        )
        return "\n".join(lines)

    session = next((s for s in plan.sessions if s.date == today), None)
    if session is None or session.focus == Focus.REST:
        lines.append(f"Today ({today.isoformat()}) is a rest day.")
        return "\n".join(lines)

    focus_str = FOCUS_LABELS.get(session.focus, session.focus.value)
    lines.append(
        f"Today's workout ({today.isoformat()}): "
        f"{focus_str} at {session.start_time.strftime('%H:%M')} "
        f"({session.duration_min} min)."
    )
    return "\n".join(lines)


def format_checkin_training_prompt(session: Session) -> str:
    """Format the daily check-in prompt on a training day."""
    focus_str = FOCUS_LABELS.get(session.focus, session.focus.value)
    return (
        f"Good morning! Today's workout: {focus_str} at "
        f"{session.start_time.strftime('%H:%M')} ({session.duration_min} min). "
        "How are you feeling?"
    )


def format_readiness_reply(score: int) -> str:
    """Format the readiness score confirmation message (pure template)."""
    if score >= 80:
        line = "You look well recovered today."
    elif score >= 60:
        line = "Solid baseline — listen to your body."
    elif score >= 40:
        line = "Recovery is a bit low — take it steady today."
    else:
        line = "Recovery is low — prioritize rest and light mobility."
    return f"Readiness score: {score}/100. {line}"


def format_session_log_prompt(session: Session) -> str:
    """Format the post-session logging prompt."""
    focus_str = FOCUS_LABELS.get(session.focus, session.focus.value)
    return f"How did today's {focus_str} session go?"


def format_exercise_log_prompt(exercise_name: str, *, is_bodyweight: bool) -> str:
    """Format the per-exercise weight logging prompt."""
    if is_bodyweight:
        return (
            f"Log {exercise_name}: enter sets x reps (or sets x reps @ kg, e.g. 3 x 12)."
        )
    return f"Log {exercise_name}: enter sets x reps @ kg (e.g. 3 x 10 @ 40)."


def format_adaptation_no_change(readiness_score: int | None) -> str:
    """Format the no-change adaptation reply."""
    if readiness_score is not None:
        return (
            f"Your readiness score is {readiness_score}/100. "
            "Your current plan already fits your recovery, so it stays as it is."
        )
    return ADAPTATION_NO_CHANGE_TEXT


def format_adaptation_failed(unplaced_sessions: Sequence[str]) -> str:
    """Format the plain message when adaptation fails after MAX_PLANNER_RETRIES."""
    if unplaced_sessions:
        listed = ", ".join(unplaced_sessions)
        return (
            f"I could not fit the session(s) ({listed}) into the remaining week safely, "
            "so your current plan stays as it is."
        )
    return (
        "I could not find a safe adjustment for the remaining week, "
        "so your current plan stays as it is."
    )


def format_adaptation_explanation(
    *,
    diff: PlanDiff,
    readiness_score: int | None,
    missed_dates: Sequence[date],
    auto_applied: bool,
    requested_change: str | None = None,
    fallback_prefix: str | None = None,
) -> str:
    """Build the Phase 5/6 explanation template from diff, readiness, and missed dates."""
    lines: list[str] = []
    if fallback_prefix:
        lines.append(fallback_prefix)
        lines.append("")
    if requested_change:
        lines.append(f"Requested change: {requested_change}")
        lines.append("")

    header = (
        "I adjusted your weekly plan automatically:"
        if auto_applied
        else "I prepared an update to your weekly plan:"
    )
    lines.extend([header, "", "What changed:"])
    for change in diff.changes:
        desc = change.details or f"{change.type} on {change.date.isoformat()}"
        lines.append(f"- {desc}")

    reasons: list[str] = []
    if missed_dates:
        date_list = ", ".join(d.isoformat() for d in sorted(missed_dates))
        reasons.append(f"missed session on {date_list}")
    if readiness_score is not None:
        reasons.append(f"readiness score {readiness_score}/100")
    if requested_change:
        reasons.append(requested_change)
    why_str = "; ".join(reasons) if reasons else "your recent update"

    lines.extend(
        [
            "",
            f"Why: {why_str}.",
            (
                f"Impact: weekly volume {diff.total_volume_before:.0f} -> "
                f"{diff.total_volume_after:.0f}."
            ),
        ]
    )
    if not auto_applied:
        lines.append("\nTap Accept to apply these changes, or Keep original.")
    return "\n".join(lines)


def format_date_human(d: date) -> str:
    """Format a date as e.g. 'Tue 10 Dec'."""
    return f"{WEEKDAY_SHORT[d.weekday()]} {d.day} {MONTH_SHORT[d.month - 1]}"


def describe_violations_plain(violations: Sequence[Violation]) -> str:
    """Map violation codes to plain English reasons (never expose raw codes)."""
    seen: set[str] = set()
    phrases: list[str] = []
    for v in violations:
        phrase = _VIOLATION_PLAIN_MAP.get(v.code, "a scheduling or recovery rule would be broken")
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return "; ".join(phrases) if phrases else "it does not fit your current constraints"


def format_change_confirmation_card(action: dict[str, Any]) -> str:
    """Build a deterministic confirmation card from a validated action dict."""
    intent = action["intent"]
    lines = ["Please confirm this change:"]

    if intent == "schedule_override":
        unavail = [date.fromisoformat(d) for d in action.get("unavailable_dates", [])]
        if unavail:
            formatted = ", ".join(format_date_human(d) for d in unavail)
            lines.append(f"- Mark unavailable: {formatted}")
        if action.get("max_duration_min") is not None:
            s_d = date.fromisoformat(action["start_date"])
            e_d = date.fromisoformat(action["end_date"])
            date_range = (
                format_date_human(s_d)
                if s_d == e_d
                else f"{format_date_human(s_d)} to {format_date_human(e_d)}"
            )
            lines.append(
                f"- Cap workout length to {action['max_duration_min']} min on {date_range}"
            )
    elif intent == "shorten_sessions":
        s_d = date.fromisoformat(action["start_date"])
        e_d = date.fromisoformat(action["end_date"])
        date_range = (
            format_date_human(s_d)
            if s_d == e_d
            else f"{format_date_human(s_d)} to {format_date_human(e_d)}"
        )
        lines.append(
            f"- Shorten workouts to {action['max_duration_min']} min on {date_range}"
        )
    elif intent == "availability_change":
        lines.append("- Replace weekly free windows with:")
        for win in action.get("windows", []):
            lines.append(
                f"  • {WEEKDAY_NAMES[win['weekday']]}: {win['start']}-{win['end']}"
            )
    elif intent == "equipment_change":
        added = action.get("add_equipment", [])
        removed = action.get("remove_equipment", [])
        if added:
            lines.append(f"- Add equipment: {', '.join(added)}")
        if removed:
            lines.append(f"- Remove equipment: {', '.join(removed)}")
    elif intent == "exercise_restriction":
        terms = ", ".join(action.get("terms", []))
        if action.get("end_date"):
            end_d = date.fromisoformat(action["end_date"])
            lines.append(f"- Avoid exercise(s): {terms} through {format_date_human(end_d)}")
        else:
            lines.append(f"- Avoid exercise(s): {terms} (will be avoided from now on)")
    elif intent == "injury_report":
        muscles = ", ".join(action.get("muscle_groups", []))
        if action.get("end_date"):
            end_d = date.fromisoformat(action["end_date"])
            lines.append(
                f"- Avoid muscle group(s): {muscles} through {format_date_human(end_d)}"
            )
        else:
            lines.append(f"- Avoid muscle group(s): {muscles} (until you tell me)")
        if action.get("terms"):
            lines.append(f"- Also avoid exercises: {', '.join(action['terms'])}")
        lines.append("\nPlease see a doctor if the pain persists.")
    elif intent == "goal_change":
        goal_enum = Goal(action["new_goal"])
        lines.append(f"- Update goal to: {GOAL_LABELS[goal_enum]}")
        lines.append("This will take effect when next week's plan is made.")
    elif intent == "move_session":
        from_d = date.fromisoformat(action["from_date"])
        to_d = date.fromisoformat(action["to_date"])
        lines.append(
            f"- Move workout from {format_date_human(from_d)} to {format_date_human(to_d)}"
        )

    lines.append("\nTap Confirm to apply, or Cancel.")
    return "\n".join(lines)


def format_restriction_item(row: UserRestriction) -> str:
    """Format a single active restriction for /restrictions."""
    kind_label = "Exercise" if row.kind == "exercise" else "Muscle group"
    terms_str = ", ".join(row.terms)
    until_str = (
        f"until {format_date_human(row.end_date)}"
        if row.end_date is not None
        else "until you remove it"
    )
    return f"{kind_label}: {terms_str} ({until_str})"


UNDO_SUCCESS_TEXT: Final[str] = (
    "You undid the earlier change. Your previous plan is active again."
)
UNDO_NOT_FOUND_TEXT: Final[str] = "That change could not be found."
UNDO_NOT_AUTO_APPLIED_TEXT: Final[str] = (
    "Only automatically applied changes can be undone."
)
UNDO_SUPERSEDED_TEXT: Final[str] = (
    "A newer change has already been applied, so this one can no longer be undone."
)
UNDO_WEEK_ENDED_TEXT: Final[str] = (
    "That week has already ended, so this change can no longer be undone."
)
UNDO_INVALID_NOW_TEXT: Final[str] = (
    "Your earlier plan no longer fits your current schedule or restrictions, "
    "so it cannot be restored."
)

HISTORY_EMPTY_TEXT: Final[str] = "You have no plan changes recorded yet."

DECISION_LABELS: Final[dict[UserDecision, str]] = {
    UserDecision.ACCEPTED: "accepted",
    UserDecision.AUTO_APPLIED: "auto-applied",
    UserDecision.REJECTED: "rejected",
    UserDecision.PENDING: "pending",
    UserDecision.UNDONE: "undone",
}

WEEKLY_REVIEW_FAILED_TEXT: Final[str] = (
    "I could not generate next week's plan right now. Tap Try again to retry."
)
WEEKLY_REVIEW_ACCEPTED_TEXT: Final[str] = (
    "Next week's plan is approved and scheduled!"
)
WEEKLY_PLAN_NUDGE_TEXT: Final[str] = (
    "Reminder: next week's plan is still waiting for your approval. "
    "Tap Looks good to activate it."
)


def format_explanation_message(
    explanation_json: dict[str, Any],
    *,
    requested_change: str | None = None,
    fallback_prefix: str | None = None,
    week_label: str | None = None,
    footer: str | None = None,
) -> list[str]:
    """Render a stored explanation_json dict into <= 4000-char Telegram chunks."""
    lines: list[str] = []
    if fallback_prefix:
        lines.append(fallback_prefix)
        lines.append("")
    if week_label:
        lines.append(week_label)
        lines.append("")
    if requested_change:
        lines.append(f"Requested change: {requested_change}")
        lines.append("")

    summary = str(explanation_json.get("summary", "")).strip()
    if summary:
        lines.append(summary)
        lines.append("")

    changes = explanation_json.get("changes") or []
    lines.append("What changed:")
    if changes:
        for item in changes:
            lines.append(f"- {item}")
    else:
        lines.append("- No changes to your sessions.")

    why_items = explanation_json.get("why") or []
    if why_items:
        lines.append("")
        lines.append("Why:")
        for item in why_items:
            lines.append(f"- {item}")

    constraint_ids = explanation_json.get("constraints") or []
    constraint_texts = [
        CONSTRAINT_MESSAGES[cid] for cid in constraint_ids if cid in CONSTRAINT_MESSAGES
    ]
    if constraint_texts:
        lines.append("")
        lines.append("Constraints applied:")
        for text in constraint_texts:
            lines.append(f"- {text}")

    impact = str(explanation_json.get("impact", "")).strip()
    if impact:
        lines.append("")
        lines.append(f"Impact: {impact}")

    if footer:
        lines.append("")
        lines.append(footer)

    return _split_long_message("\n".join(lines))


def format_history_entry(change_log: ChangeLog) -> str:
    """Format a compact single-entry summary for /history."""
    created_str = change_log.created_at.strftime("%Y-%m-%d")
    decision_str = DECISION_LABELS.get(
        change_log.user_decision, change_log.user_decision.value
    )
    summary = ""
    if isinstance(change_log.explanation_json, dict):
        summary = str(change_log.explanation_json.get("summary", "")).strip()
        if not summary:
            text_fallback = str(change_log.explanation_json.get("text", "")).strip()
            if text_fallback:
                summary = text_fallback.splitlines()[0][:120]
    if not summary:
        summary = "Plan update"
    return f"{created_str} [{decision_str}] — {summary}"


def format_weekly_stats(stats: WeeklyStats) -> str:
    """Format the deterministic Monday-to-Saturday weekly review summary."""
    lines = [
        f"Weekly Review (week of {stats.week_start_date.isoformat()}, Mon–Sat):",
        f"- Completed: {stats.completed}/{stats.planned} sessions ({stats.adherence_pct}%)",
    ]
    if stats.partial:
        lines.append(f"- Partial: {stats.partial}")
    if stats.skipped:
        lines.append(f"- Skipped: {stats.skipped}")
    if stats.missed:
        lines.append(f"- Missed: {stats.missed}")
    if stats.avg_rpe is not None:
        lines.append(f"- Average RPE: {stats.avg_rpe:.1f}/10")
    if stats.avg_readiness is not None:
        lines.append(f"- Average readiness: {stats.avg_readiness:.0f}/100")
    if stats.volume_change_pct is not None:
        sign = "+" if stats.volume_change_pct > 0 else ""
        lines.append(f"- Planned volume vs previous week: {sign}{stats.volume_change_pct:.1f}%")
    return "\n".join(lines)
