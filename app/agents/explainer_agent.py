"""Plan change explanation agent with deterministic fact verification and template fallback."""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import date, datetime
from typing import Any

from groq import AsyncGroq

from app.agents.llm_client import generate_structured_output
from app.agents.schemas import (
    Explanation,
    MuscleGroup,
    PlanDiff,
    WeeklyStats,
)
from app.core.logging_setup import log_event
from app.core.rules import (
    EXPLAIN_BANNED_WORDS,
    EXPLAIN_IMPACT_MAX_CHARS,
    EXPLAIN_SUMMARY_MAX_CHARS,
    EXPLAIN_WHY_ITEM_MAX_CHARS,
    EXPLAIN_WHY_MAX_ITEMS,
)

logger = logging.getLogger(__name__)

CONSTRAINT_MESSAGES: dict[str, str] = {
    "muscle_recovery_48h": "48-hour recovery between hard sessions for the same muscle group.",
    "days_per_week": "Kept your target number of training days per week.",
    "availability_slots": "Placed workouts only inside your available time slots.",
    "session_length": "Kept each session within your maximum session length.",
    "schedule_override": "Respected your temporary schedule changes.",
    "readiness_cap": "Capped workout intensity based on your readiness check-in.",
    "avoid_sore_muscles": "Avoided sore muscle groups while they recover.",
    "restriction": "Respected your active exercise and muscle restrictions.",
    "equipment": "Used only the equipment you currently have available.",
    "volume_cap": "Kept weekly training volume within the safe progression cap.",
    "rest_days": "Kept at least one rest day and no more than 3 training days in a row.",
    "minimal_changes": "Kept edits minimal to preserve the rest of your week.",
}

VIOLATION_TO_CONSTRAINT_ID: dict[str, str] = {
    "SAME_MUSCLE_TOO_SOON": "muscle_recovery_48h",
    "TOO_FEW_REST_DAYS": "rest_days",
    "TOO_MANY_CONSECUTIVE_DAYS": "rest_days",
    "SESSION_EXCEEDS_SLOT": "session_length",
    "NO_SLOT": "availability_slots",
    "UNAVAILABLE_EQUIPMENT": "equipment",
    "INTENSITY_ABOVE_CAP": "readiness_cap",
    "VOLUME_JUMP": "volume_cap",
    "WRONG_DAYS_PER_WEEK": "days_per_week",
    "TWO_SESSIONS_SAME_DAY": "availability_slots",
    "AVOIDED_MUSCLE_TRAINED": "avoid_sore_muscles",
    "TOO_MANY_CHANGES": "minimal_changes",
    "RESTRICTED_EXERCISE_USED": "restriction",
}

EXPLAINER_SYSTEM_PROMPT = (
    "You are a concise fitness coaching explainer. Return your answer strictly as JSON.\n"
    "You are given structured FACTS computed by code about a workout plan change.\n"
    "Rules:\n"
    "- Write ONLY about facts explicitly present in the input JSON.\n"
    "- NEVER invent dates, weekdays, numbers, percentages, readiness scores, muscle groups, "
    "or exercise names that are not in the input facts.\n"
    "- NEVER give medical advice or use medical words (diagnose, diagnosis, treat, treatment, "
    "cure, heal, healing, prescribe, medication).\n"
    "- Keep summary <= 200 characters, why = 1 to 3 short items (each <= 160 characters), "
    "and impact <= 200 characters.\n"
    "- Keep tone warm, clear, and plain English."
)

_WEEKDAY_FULL = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
_WEEKDAY_ABBR = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WEEKDAY_ABBR_TO_FULL = dict(zip(_WEEKDAY_ABBR, _WEEKDAY_FULL, strict=True))

_MONTH_NAMES: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY_RE = re.compile(
    r"\b("
    + "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
    + r")\.?\s+(\d{1,2})\b",
    re.IGNORECASE,
)
_WEEKDAY_RE = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"mon|tue|wed|thu|fri|sat|sun)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

# Unambiguous common exercise names used to catch hallucinated exercises in LLM text.
_KNOWN_EXERCISES: tuple[str, ...] = (
    "barbell squat",
    "goblet squat",
    "front squat",
    "back squat",
    "split squat",
    "bulgarian split squat",
    "box squat",
    "squats",
    "squat",
    "romanian deadlift",
    "sumo deadlift",
    "trap bar deadlift",
    "deadlifts",
    "deadlift",
    "bench press",
    "incline bench press",
    "incline press",
    "overhead press",
    "shoulder press",
    "military press",
    "arnold press",
    "leg press",
    "chest press",
    "floor press",
    "dumbbell press",
    "barbell row",
    "dumbbell row",
    "bent-over row",
    "bent over row",
    "seated row",
    "cable row",
    "inverted row",
    "pendlay row",
    "t-bar row",
    "push-ups",
    "push-up",
    "pushups",
    "pushup",
    "pull-ups",
    "pull-up",
    "pullups",
    "pullup",
    "chin-ups",
    "chin-up",
    "chinups",
    "chinup",
    "lat pulldown",
    "face pull",
    "lunges",
    "lunge",
    "reverse lunge",
    "walking lunge",
    "planks",
    "plank",
    "side plank",
    "burpees",
    "burpee",
    "bicep curl",
    "bicep curls",
    "hammer curl",
    "hammer curls",
    "hamstring curl",
    "leg curl",
    "tricep dip",
    "tricep dips",
    "tricep extension",
    "leg extension",
    "back extension",
    "lateral raise",
    "lateral raises",
    "front raise",
    "calf raise",
    "calf raises",
    "leg raise",
    "hip thrust",
    "glute bridge",
    "kettlebell swing",
    "dumbbell fly",
    "chest fly",
    "reverse fly",
    "skull crusher",
    "step-ups",
    "step-up",
    "box jump",
    "mountain climber",
    "mountain climbers",
    "jumping jack",
    "jumping jacks",
    "wall sit",
    "sit-ups",
    "sit-up",
    "crunches",
    "crunch",
    "russian twist",
    "thrusters",
    "thruster",
    "clean and jerk",
    "snatch",
    "shrugs",
    "shrug",
)


def derive_constraint_ids(
    *,
    has_availability_slots: bool = True,
    has_session_length: bool = True,
    has_schedule_overrides: bool = False,
    has_readiness_cap: bool = False,
    has_avoid_muscles: bool = False,
    has_restrictions: bool = False,
    has_equipment_limit: bool = False,
    has_volume_cap: bool = False,
    violation_codes: Iterable[str] = (),
) -> list[str]:
    """Derive an ordered, deduplicated list of constraint IDs from active inputs and violations."""
    ids: list[str] = ["muscle_recovery_48h", "days_per_week"]

    def _add(cid: str) -> None:
        if cid in CONSTRAINT_MESSAGES and cid not in ids:
            ids.append(cid)

    if has_availability_slots:
        _add("availability_slots")
    if has_session_length:
        _add("session_length")
    if has_schedule_overrides:
        _add("schedule_override")
    if has_readiness_cap:
        _add("readiness_cap")
    if has_avoid_muscles:
        _add("avoid_sore_muscles")
    if has_restrictions:
        _add("restriction")
    if has_equipment_limit:
        _add("equipment")
    if has_volume_cap:
        _add("volume_cap")

    for code in violation_codes:
        mapped = VIOLATION_TO_CONSTRAINT_ID.get(code)
        if mapped:
            _add(mapped)

    return ids


def format_date_short(d: date) -> str:
    """Format a date as e.g. 'Mon May 18'."""
    return f"{d.strftime('%a')} {d.strftime('%b')} {d.day}"


def format_weekday(d: date) -> str:
    """Format a date's weekday name, e.g. 'Monday'."""
    return d.strftime("%A")


def format_diff_lines(
    diff: PlanDiff,
    *,
    weekday_only: bool = False,
) -> list[str]:
    """Render deterministic 'What changed' bullet lines from a PlanDiff."""
    if not diff.changes:
        return ["No changes to your sessions."]

    lines: list[str] = []
    for ch in diff.changes:
        if weekday_only:
            day_label = format_weekday(ch.date)
            from_label = format_weekday(ch.from_date) if ch.from_date else day_label
            to_label = format_weekday(ch.to_date) if ch.to_date else day_label
        else:
            day_label = format_date_short(ch.date)
            from_label = format_date_short(ch.from_date) if ch.from_date else day_label
            to_label = format_date_short(ch.to_date) if ch.to_date else day_label

        if ch.type == "session_moved":
            lines.append(f"Moved session from {from_label} to {to_label}.")
        elif ch.type == "session_removed":
            focus = (ch.old_value or "workout").replace("_", " ")
            lines.append(f"Removed {focus} session on {day_label}.")
        elif ch.type == "session_added":
            focus = (ch.new_value or "workout").replace("_", " ")
            lines.append(f"Added {focus} session on {day_label}.")
        elif ch.type == "intensity_changed":
            lines.append(
                f"Changed {day_label} intensity from {ch.old_value} to {ch.new_value}."
            )
        elif ch.type == "duration_changed":
            lines.append(
                f"Changed {day_label} duration from {ch.old_value} to {ch.new_value} min."
            )
        elif ch.type == "exercise_swapped":
            lines.append(
                f"Swapped {ch.old_value} to {ch.new_value} on {day_label}."
            )
        else:
            lines.append(f"Adjusted exercises on {day_label}.")
    return lines


def build_explainer_facts(
    *,
    trigger: str,
    week_start_date: date,
    diff: PlanDiff,
    constraint_ids: Sequence[str],
    weekday_only: bool = False,
    readiness_score: int | None = None,
    intensity_cap: str | None = None,
    avoided_muscles: Collection[str] = (),
    overrides_summary: Sequence[Mapping[str, Any]] = (),
    restrictions_summary: Sequence[Mapping[str, Any]] = (),
    equipment_list: Sequence[str] = (),
    max_volume_increase_pct: int | None = None,
    weekly_stats: WeeklyStats | None = None,
) -> dict[str, Any]:
    """Build a strictly structured facts dict for the Explainer Agent (never user free text)."""
    changes_facts: list[dict[str, Any]] = []
    for ch in diff.changes:
        entry: dict[str, Any] = {
            "type": ch.type,
            "weekday": format_weekday(ch.date),
            "old_value": ch.old_value,
            "new_value": ch.new_value,
        }
        if not weekday_only:
            entry["date"] = ch.date.isoformat()
            entry["date_label"] = format_date_short(ch.date)
        if ch.from_date is not None:
            entry["from_weekday"] = format_weekday(ch.from_date)
            if not weekday_only:
                entry["from_date"] = ch.from_date.isoformat()
                entry["from_date_label"] = format_date_short(ch.from_date)
        if ch.to_date is not None:
            entry["to_weekday"] = format_weekday(ch.to_date)
            if not weekday_only:
                entry["to_date"] = ch.to_date.isoformat()
                entry["to_date_label"] = format_date_short(ch.to_date)
        changes_facts.append(entry)

    vol_before = round(diff.total_volume_before, 1)
    vol_after = round(diff.total_volume_after, 1)
    vol_change_pct: float | None = None
    if diff.total_volume_before > 0:
        vol_change_pct = round(
            ((diff.total_volume_after - diff.total_volume_before) / diff.total_volume_before)
            * 100.0,
            1,
        )

    facts: dict[str, Any] = {
        "trigger": trigger,
        "week_start_date": week_start_date.isoformat(),
        "week_start_label": format_date_short(week_start_date),
        "changes": changes_facts,
        "constraints": [
            {"id": cid, "text": CONSTRAINT_MESSAGES[cid]}
            for cid in constraint_ids
            if cid in CONSTRAINT_MESSAGES
        ],
        "volume": {
            "before": vol_before,
            "after": vol_after,
            "change_pct": vol_change_pct,
            "max_increase_pct": max_volume_increase_pct,
        },
    }

    if readiness_score is not None or intensity_cap is not None or avoided_muscles:
        facts["readiness"] = {
            "score": readiness_score,
            "intensity_cap": intensity_cap,
            "avoided_muscles": sorted(set(avoided_muscles)),
        }

    if overrides_summary:
        # Strip any potential free-text fields; keep only structured fields.
        facts["overrides"] = [
            {
                k: v
                for k, v in ov.items()
                if k in {"date", "start_date", "end_date", "unavailable", "max_duration_min"}
            }
            for ov in overrides_summary
        ]

    if restrictions_summary:
        # Strip any user note; keep only kind, terms, and dates.
        facts["restrictions"] = [
            {
                k: v
                for k, v in r.items()
                if k in {"kind", "terms", "start_date", "end_date"}
            }
            for r in restrictions_summary
        ]

    if equipment_list:
        facts["equipment"] = sorted(set(equipment_list))

    if weekly_stats is not None:
        facts["weekly_stats"] = weekly_stats.model_dump(mode="json")

    return facts


def _walk_values(obj: Any) -> Iterable[Any]:
    if isinstance(obj, Mapping):
        for v in obj.values():
            yield from _walk_values(v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            yield from _walk_values(item)
    else:
        yield obj


def _extract_allowed_facts(
    facts: Mapping[str, Any],
) -> tuple[set[str], set[tuple[int, int]], set[str], set[float], set[str], set[str]]:
    """Extract allowed weekdays, (month, day) pairs, ISO dates, numbers, muscles, and exercises."""
    allowed_weekdays: set[str] = set()
    allowed_month_days: set[tuple[int, int]] = set()
    allowed_iso_dates: set[str] = set()
    allowed_numbers: set[float] = set()
    allowed_muscles: set[str] = set()
    allowed_exercises: set[str] = set()

    all_muscle_tokens = {
        mg.value: {mg.value, mg.value.replace("_", " ")} for mg in MuscleGroup
    }

    for val in _walk_values(facts):
        if isinstance(val, bool) or val is None:
            continue
        if isinstance(val, (int, float)):
            allowed_numbers.add(float(val))
            allowed_numbers.add(float(abs(val)))
            continue
        if isinstance(val, date) and not isinstance(val, datetime):
            iso = val.isoformat()
            allowed_iso_dates.add(iso)
            allowed_month_days.add((val.month, val.day))
            allowed_weekdays.add(_WEEKDAY_FULL[val.weekday()])
            allowed_numbers.add(float(val.day))
            allowed_numbers.add(float(val.year))
            continue
        if isinstance(val, str):
            low = val.lower()
            # ISO dates inside strings
            for m in _ISO_DATE_RE.finditer(low):
                iso = m.group(0)
                allowed_iso_dates.add(iso)
                try:
                    d = date.fromisoformat(iso)
                    allowed_month_days.add((d.month, d.day))
                    allowed_weekdays.add(_WEEKDAY_FULL[d.weekday()])
                    allowed_numbers.add(float(d.day))
                    allowed_numbers.add(float(d.year))
                except ValueError:
                    pass
            # Month-day patterns inside strings
            for m in _MONTH_DAY_RE.finditer(low):
                month_num = _MONTH_NAMES.get(m.group(1).lower())
                day_num = int(m.group(2))
                if month_num is not None:
                    allowed_month_days.add((month_num, day_num))
                    allowed_numbers.add(float(day_num))
            # Weekdays inside strings
            for m in _WEEKDAY_RE.finditer(low):
                tok = m.group(1).lower()
                allowed_weekdays.add(_WEEKDAY_ABBR_TO_FULL.get(tok, tok))
            # Numbers inside strings
            for m in _NUMBER_RE.finditer(low):
                try:
                    allowed_numbers.add(float(m.group(1)))
                except ValueError:
                    pass
            # Muscle groups inside strings
            for mg_val, forms in all_muscle_tokens.items():
                for form in forms:
                    if re.search(rf"\b{re.escape(form)}\b", low):
                        allowed_muscles.add(mg_val)
            # Exercise names inside strings
            for ex in _KNOWN_EXERCISES:
                if re.search(rf"\b{re.escape(ex)}\b", low):
                    allowed_exercises.add(ex)

    # Also explicitly allow any exercise_swapped old_value / new_value strings
    for ch in facts.get("changes", []) or []:
        if isinstance(ch, Mapping) and ch.get("type") == "exercise_swapped":
            for key in ("old_value", "new_value"):
                v = ch.get(key)
                if isinstance(v, str) and v.strip():
                    allowed_exercises.add(v.strip().lower())

    return (
        allowed_weekdays,
        allowed_month_days,
        allowed_iso_dates,
        allowed_numbers,
        allowed_muscles,
        allowed_exercises,
    )


def verify_explanation(
    explanation: Explanation,
    facts: Mapping[str, Any],
) -> list[str]:
    """Verify an Explanation against length limits, banned words, and supplied facts."""
    problems: list[str] = []

    summary = explanation.summary.strip()
    impact = explanation.impact.strip()
    why_items = [w.strip() for w in explanation.why]

    if not summary:
        problems.append("summary must not be empty")
    elif len(summary) > EXPLAIN_SUMMARY_MAX_CHARS:
        problems.append(
            f"summary exceeds {EXPLAIN_SUMMARY_MAX_CHARS} characters ({len(summary)})"
        )

    if not why_items:
        problems.append("why must contain at least 1 item")
    elif len(why_items) > EXPLAIN_WHY_MAX_ITEMS:
        problems.append(
            f"why has {len(why_items)} items; maximum is {EXPLAIN_WHY_MAX_ITEMS}"
        )

    for idx, item in enumerate(why_items, start=1):
        if not item:
            problems.append(f"why item {idx} must not be empty")
        elif len(item) > EXPLAIN_WHY_ITEM_MAX_CHARS:
            problems.append(
                f"why item {idx} exceeds {EXPLAIN_WHY_ITEM_MAX_CHARS} characters ({len(item)})"
            )

    if not impact:
        problems.append("impact must not be empty")
    elif len(impact) > EXPLAIN_IMPACT_MAX_CHARS:
        problems.append(
            f"impact exceeds {EXPLAIN_IMPACT_MAX_CHARS} characters ({len(impact)})"
        )

    combined_texts = [summary, *why_items, impact]
    full_text = "\n".join(combined_texts)
    full_lower = full_text.lower()

    # Banned medical words (whole-word, case-insensitive)
    for word in sorted(EXPLAIN_BANNED_WORDS):
        if re.search(rf"\b{re.escape(word)}\b", full_lower):
            problems.append(f"contains banned word '{word}'")

    (
        allowed_weekdays,
        allowed_month_days,
        allowed_iso_dates,
        allowed_numbers,
        allowed_muscles,
        allowed_exercises,
    ) = _extract_allowed_facts(facts)

    # Check weekdays
    seen_bad_weekdays: set[str] = set()
    for m in _WEEKDAY_RE.finditer(full_lower):
        raw = m.group(1).lower()
        canonical = _WEEKDAY_ABBR_TO_FULL.get(raw, raw)
        if canonical not in allowed_weekdays and canonical not in seen_bad_weekdays:
            seen_bad_weekdays.add(canonical)
            problems.append(f"mentions weekday '{m.group(1)}' not present in facts")

    # Check ISO dates
    seen_bad_iso: set[str] = set()
    for m in _ISO_DATE_RE.finditer(full_lower):
        iso = m.group(0)
        if iso not in allowed_iso_dates and iso not in seen_bad_iso:
            seen_bad_iso.add(iso)
            problems.append(f"mentions date '{iso}' not present in facts")

    # Check month-day dates
    seen_bad_md: set[str] = set()
    for m in _MONTH_DAY_RE.finditer(full_lower):
        month_num = _MONTH_NAMES.get(m.group(1).lower())
        day_num = int(m.group(2))
        if month_num is not None and (month_num, day_num) not in allowed_month_days:
            label = m.group(0)
            if label.lower() not in seen_bad_md:
                seen_bad_md.add(label.lower())
                problems.append(f"mentions date '{label}' not present in facts")

    # Check numbers (ignore numbers that are part of an already-checked ISO date)
    text_without_iso = _ISO_DATE_RE.sub(" ", full_lower)
    seen_bad_nums: set[str] = set()
    for m in _NUMBER_RE.finditer(text_without_iso):
        raw_num = m.group(1)
        try:
            num_val = float(raw_num)
        except ValueError:
            continue
        if num_val not in allowed_numbers and raw_num not in seen_bad_nums:
            seen_bad_nums.add(raw_num)
            problems.append(f"mentions number '{raw_num}' not present in facts")

    # Check muscle groups
    seen_bad_muscles: set[str] = set()
    for mg in MuscleGroup:
        forms = {mg.value, mg.value.replace("_", " ")}
        for form in forms:
            if re.search(rf"\b{re.escape(form)}\b", full_lower):
                if mg.value not in allowed_muscles and mg.value not in seen_bad_muscles:
                    seen_bad_muscles.add(mg.value)
                    problems.append(
                        f"mentions muscle group '{form}' not present in facts"
                    )
                break

    # Check known exercise names
    seen_bad_exercises: set[str] = set()
    for ex in _KNOWN_EXERCISES:
        if re.search(rf"\b{re.escape(ex)}\b", full_lower):
            is_allowed = any(
                ex == a or ex in a or a in ex for a in allowed_exercises
            )
            if not is_allowed and ex not in seen_bad_exercises:
                seen_bad_exercises.add(ex)
                problems.append(f"mentions exercise '{ex}' not present in facts")

    return problems


def build_template_fallback(
    *,
    trigger: str,
    diff: PlanDiff,
    constraint_ids: Sequence[str],
    readiness_score: int | None = None,
    weekly_stats: WeeklyStats | None = None,
) -> tuple[str, list[str], str]:
    """Deterministic fallback summary, why, and impact strictly derived from code facts."""
    trigger_summaries = {
        "workout_missed": "Updated your week after a missed workout.",
        "low_readiness": "Adjusted your upcoming training for lower readiness.",
        "schedule_changed": "Updated your plan to fit your schedule change.",
        "restriction_added": "Updated your plan to respect your new restriction.",
        "equipment_changed": "Updated your plan for your current equipment.",
        "move_requested": "Moved your workout as requested.",
        "weekly_review": "Drafted next week's plan based on this week's review.",
        "weekly_repeat": "Prepared next week's plan repeating this week's structure.",
    }
    summary = trigger_summaries.get(trigger, "Updated your training plan.")

    why: list[str] = []
    if trigger == "low_readiness" and readiness_score is not None:
        why.append(f"Your readiness score was {readiness_score}.")
    elif trigger == "weekly_review" and weekly_stats is not None:
        why.append(
            f"You completed {weekly_stats.completed} of {weekly_stats.planned} "
            f"planned sessions ({weekly_stats.adherence_pct}%)."
        )
    elif trigger == "workout_missed":
        why.append("A scheduled session was missed, so the remaining days were rebalanced.")
    elif trigger == "schedule_changed":
        why.append("Your available days or session length changed.")
    elif trigger == "restriction_added":
        why.append("An active restriction excluded certain exercises or muscle groups.")
    elif trigger == "equipment_changed":
        why.append("Your available equipment list was updated.")
    elif trigger == "move_requested":
        why.append("You requested moving a session to another day.")
    elif trigger == "weekly_repeat":
        why.append("You chose to repeat this week's structure for next week.")

    if not why:
        why.append("Your plan was adjusted to stay within your training rules.")

    if diff.total_volume_before > 0:
        pct = round(
            ((diff.total_volume_after - diff.total_volume_before) / diff.total_volume_before)
            * 100.0,
            1,
        )
        if pct > 0:
            impact = f"Total weekly volume increased by {pct}%."
        elif pct < 0:
            impact = f"Total weekly volume decreased by {abs(pct)}%."
        else:
            impact = "Total weekly volume stayed the same."
    else:
        impact = "Your schedule stays balanced with recovery rules preserved."

    return summary, why[:EXPLAIN_WHY_MAX_ITEMS], impact


async def generate_explanation(
    *,
    facts: Mapping[str, Any],
    changes_lines: Sequence[str],
    constraint_ids: Sequence[str],
    fallback_summary: str,
    fallback_why: Sequence[str],
    fallback_impact: str,
    client: AsyncGroq | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate a verified explanation via Groq with 1 retry and deterministic template fallback."""
    payload: dict[str, Any] = {"facts": dict(facts)}

    for attempt in range(2):
        try:
            explanation = await generate_structured_output(
                system_prompt=EXPLAINER_SYSTEM_PROMPT,
                user_payload=payload,
                output_model=Explanation,
                client=client,
                model=model,
                max_validation_retries=0,
            )
        except Exception as exc:
            log_event(
                logger,
                "agent_call",
                level=logging.WARNING,
                agent="explainer",
                attempt=attempt + 1,
                success=False,
                error_type=type(exc).__name__,
            )
            break

        problems = verify_explanation(explanation, facts)
        if not problems:
            return {
                "source": "llm",
                "summary": explanation.summary.strip(),
                "why": [w.strip() for w in explanation.why],
                "impact": explanation.impact.strip(),
                "changes": list(changes_lines),
                "constraints": list(constraint_ids),
            }

        if attempt == 0:
            payload = {
                "facts": dict(facts),
                "previous_attempt": explanation.model_dump(),
                "verification_errors": problems,
                "instruction": (
                    "Fix every verification error above. Use ONLY facts present in 'facts'."
                ),
            }

    return {
        "source": "template",
        "summary": fallback_summary,
        "why": list(fallback_why)[:EXPLAIN_WHY_MAX_ITEMS],
        "impact": fallback_impact,
        "changes": list(changes_lines),
        "constraints": list(constraint_ids),
    }
