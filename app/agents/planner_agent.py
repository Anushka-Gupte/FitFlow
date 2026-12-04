"""Workout plan proposal agent and deterministic validation retry loop."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date
from typing import Any

from groq import AsyncGroq

from app.agents.llm_client import generate_structured_output
from app.agents.schemas import (
    AdaptedSessionsOutput,
    AvailabilitySlot,
    EquipmentType,
    Intensity,
    MuscleGroup,
    ScheduleOverrideData,
    Session,
    Violation,
    WeeklyPlan,
)
from app.core.rules import MAX_PLANNER_RETRIES
from app.core.validator import validate_plan

PLANNER_SYSTEM_PROMPT = (
    "You are a structured workout planning assistant. Return your answer strictly as JSON.\n"
    "Follow every rule below:\n"
    "- Use ONLY the listed equipment (bodyweight is always allowed; gym also covers dumbbells "
    "and bands).\n"
    "- Place every non-rest session strictly inside one of the listed availability slots, "
    "and never on dates marked unavailable in overrides.\n"
    "- Do NOT exceed the slot length, any override max_duration_min, or the user's "
    "session_length_min.\n"
    "- Respect the exact number of training days (days_per_week), include at least 1 rest day "
    "per week, and never schedule more than 3 consecutive training days.\n"
    "- Do not schedule hard (moderate or high) sessions targeting the same muscle group "
    "fewer than 48 hours (2 calendar days) apart; full_body overlaps with every muscle group.\n"
    "- If recovery_constraints include an intensity_cap, do not exceed it on non-rest sessions.\n"
    "- Never use an exercise whose name contains any restricted term.\n"
    "- When previous_plan_sessions are provided for a new week: keep the previous week's split "
    "and exercises wherever they still satisfy every rule; add volume only within the stated "
    "max_volume_increase_pct cap; do not drop below the previous week's volume unless the cap "
    "is 0 and a constraint forces it.\n"
    "- If repeat_previous_week is true, keep the sessions identical to previous_plan_sessions "
    "(shifted to the new week's dates) wherever valid.\n"
    "- If violations from a previous attempt are provided, fix ONLY those violations and keep "
    "everything else the same."
)


class NoAvailabilitySlots(Exception):
    """Raised before calling the LLM when no structured availability slots exist."""


class PlanGenerationFailed(Exception):
    """Raised when the planner cannot produce a valid plan within MAX_PLANNER_RETRIES."""

    def __init__(self, violations: list[Violation]) -> None:
        self.violations = violations
        codes = ", ".join(v.code for v in violations)
        super().__init__(
            f"Plan generation failed after {MAX_PLANNER_RETRIES} attempts. "
            f"Last violations: {codes}"
        )


def rules_to_slots(rules: Sequence[Any]) -> list[AvailabilitySlot]:
    """Convert availability_rules ORM rows (or compatible objects) into AvailabilitySlot list."""
    slots = [
        AvailabilitySlot(
            weekday=rule.weekday,
            start_time=rule.start_time,
            end_time=rule.end_time,
        )
        for rule in rules
    ]
    slots.sort(key=lambda s: (s.weekday, s.start_time, s.end_time))
    return slots


def build_planner_payload(
    *,
    goal: str,
    level: str,
    age: int | None,
    limitations_text: str | None,
    days_per_week: int,
    session_length_min: int,
    equipment: Collection[EquipmentType],
    slots: Sequence[AvailabilitySlot],
    overrides: Sequence[ScheduleOverrideData],
    week_start_date: date,
    intensity_cap: Intensity | None = None,
    violations: Sequence[Violation] | None = None,
    previous_attempt: WeeklyPlan | None = None,
    max_volume_increase_pct: int | float | None = None,
    previous_week_sessions: Sequence[Session] | None = None,
    previous_plan_sessions: Sequence[Session] | None = None,
    restricted_exercise_terms: Collection[str] | None = None,
    avoid_by_date: Mapping[date, Collection[MuscleGroup]] | None = None,
    repeat_previous_week: bool = False,
) -> dict[str, Any]:
    """Build the sanitized planner LLM payload (no weight, height, chat_id, or busy_times_text)."""
    payload: dict[str, Any] = {
        "goal": goal,
        "level": level,
        "age": age,
        "limitations_text": limitations_text,
        "days_per_week": days_per_week,
        "session_length_min": session_length_min,
        "equipment": sorted(e.value for e in equipment),
        "slots": [s.model_dump(mode="json") for s in slots],
        "overrides": [ov.model_dump(mode="json") for ov in overrides],
        "week_start_date": week_start_date.isoformat(),
    }
    if intensity_cap is not None:
        payload["recovery_constraints"] = {"intensity_cap": intensity_cap.value}
    if max_volume_increase_pct is not None:
        payload["max_volume_increase_pct"] = max_volume_increase_pct
    if previous_week_sessions:
        payload["previous_week_boundary_sessions"] = [
            s.model_dump(mode="json") for s in previous_week_sessions
        ]
    if previous_plan_sessions:
        payload["previous_plan_sessions"] = [
            s.model_dump(mode="json") for s in previous_plan_sessions
        ]
    if restricted_exercise_terms:
        payload["restricted_exercise_terms"] = sorted(
            {t.lower() for t in restricted_exercise_terms}
        )
    if avoid_by_date:
        payload["avoid_by_date"] = {
            d.isoformat(): sorted(m.value for m in ms)
            for d, ms in sorted(avoid_by_date.items())
        }
    if repeat_previous_week:
        payload["repeat_previous_week"] = True
    if violations:
        payload["violations"] = [v.model_dump(mode="json") for v in violations]
    if previous_attempt is not None:
        payload["previous_attempt"] = previous_attempt.model_dump(mode="json")
    return payload


async def propose_weekly_plan(
    *,
    goal: str,
    level: str,
    age: int | None,
    limitations_text: str | None,
    days_per_week: int,
    session_length_min: int,
    equipment: Collection[EquipmentType],
    slots: Sequence[AvailabilitySlot],
    overrides: Sequence[ScheduleOverrideData] = (),
    week_start_date: date,
    intensity_cap: Intensity | None = None,
    violations: Sequence[Violation] | None = None,
    previous_attempt: WeeklyPlan | None = None,
    max_volume_increase_pct: int | float | None = None,
    previous_week_sessions: Sequence[Session] | None = None,
    previous_plan_sessions: Sequence[Session] | None = None,
    restricted_exercise_terms: Collection[str] | None = None,
    avoid_by_date: Mapping[date, Collection[MuscleGroup]] | None = None,
    repeat_previous_week: bool = False,
    client: AsyncGroq | None = None,
    model: str | None = None,
) -> WeeklyPlan:
    """Ask the LLM to propose a structured WeeklyPlan."""
    payload = build_planner_payload(
        goal=goal,
        level=level,
        age=age,
        limitations_text=limitations_text,
        days_per_week=days_per_week,
        session_length_min=session_length_min,
        equipment=equipment,
        slots=slots,
        overrides=overrides,
        week_start_date=week_start_date,
        intensity_cap=intensity_cap,
        violations=violations,
        previous_attempt=previous_attempt,
        max_volume_increase_pct=max_volume_increase_pct,
        previous_week_sessions=previous_week_sessions,
        previous_plan_sessions=previous_plan_sessions,
        restricted_exercise_terms=restricted_exercise_terms,
        avoid_by_date=avoid_by_date,
        repeat_previous_week=repeat_previous_week,
    )
    return await generate_structured_output(
        system_prompt=PLANNER_SYSTEM_PROMPT,
        user_payload=payload,
        output_model=WeeklyPlan,
        client=client,
        model=model,
    )


async def generate_validated_plan(
    *,
    goal: str,
    level: str,
    age: int | None,
    limitations_text: str | None,
    days_per_week: int,
    session_length_min: int,
    equipment: Collection[EquipmentType],
    slots: Sequence[AvailabilitySlot],
    overrides: Sequence[ScheduleOverrideData] = (),
    week_start_date: date,
    intensity_cap: Intensity | None = None,
    previous_plan: WeeklyPlan | None = None,
    max_volume_increase_pct: int | float | None = None,
    previous_week_sessions: Sequence[Session] | None = None,
    previous_plan_sessions: Sequence[Session] | None = None,
    restricted_exercise_terms: Collection[str] | None = None,
    avoid_by_date: Mapping[date, Collection[MuscleGroup]] | None = None,
    repeat_previous_week: bool = False,
    client: AsyncGroq | None = None,
    model: str | None = None,
) -> WeeklyPlan:
    """Run Planner -> Validator loop for up to MAX_PLANNER_RETRIES total attempts."""
    if not slots:
        raise NoAvailabilitySlots(
            "Cannot generate a weekly plan when availability slots are empty."
        )

    last_violations: list[Violation] = []
    last_plan: WeeklyPlan | None = None

    for _attempt in range(MAX_PLANNER_RETRIES):
        plan = await propose_weekly_plan(
            goal=goal,
            level=level,
            age=age,
            limitations_text=limitations_text,
            days_per_week=days_per_week,
            session_length_min=session_length_min,
            equipment=equipment,
            slots=slots,
            overrides=overrides,
            week_start_date=week_start_date,
            intensity_cap=intensity_cap,
            violations=last_violations or None,
            previous_attempt=last_plan,
            max_volume_increase_pct=max_volume_increase_pct,
            previous_week_sessions=previous_week_sessions,
            previous_plan_sessions=previous_plan_sessions,
            restricted_exercise_terms=restricted_exercise_terms,
            avoid_by_date=avoid_by_date,
            repeat_previous_week=repeat_previous_week,
            client=client,
            model=model,
        )
        violations = validate_plan(
            plan,
            week_start_date=week_start_date,
            days_per_week=days_per_week,
            session_length_min=session_length_min,
            slots=slots,
            overrides=overrides,
            equipment=equipment,
            intensity_cap=intensity_cap,
            previous_plan=previous_plan,
            max_volume_increase_pct=max_volume_increase_pct,
            previous_week_sessions=previous_week_sessions,
            restricted_exercise_terms=restricted_exercise_terms,
            avoid_by_date=avoid_by_date,
        )
        if not violations:
            return plan
        last_violations = violations
        last_plan = plan

    raise PlanGenerationFailed(last_violations)


ADAPT_PLAN_SYSTEM_PROMPT = (
    "You adapt an existing weekly workout plan with minimal edits. "
    "Return your answer strictly as JSON.\n"
    "Follow every rule below:\n"
    "- Keep every existing session on an allowed date EXACTLY as it is unless a constraint "
    "forces a change.\n"
    "- Change as few dates as possible.\n"
    "- Place each session in sessions_to_reschedule into a free slot on an allowed date.\n"
    "- Never exceed any per-date intensity cap or override max_duration_min.\n"
    "- Never include an avoided muscle group (or full_body) on its avoided dates.\n"
    "- Never use an exercise whose name contains any restricted term in "
    "restricted_exercise_terms.\n"
    "- Use ONLY the listed equipment (bodyweight is always allowed; gym covers dumbbells "
    "and bands).\n"
    "- Return ONLY the allowed dates (include a focus='rest' entry with empty muscle_groups "
    "and empty exercises for any allowed date you leave empty).\n"
    "- If violations from a previous attempt are provided, fix ONLY those violations and keep "
    "everything else the same."
)


def build_adapt_plan_payload(
    *,
    allowed_dates: Sequence[date],
    current_allowed_sessions: Sequence[Session],
    sessions_to_reschedule: Sequence[dict[str, Any]],
    remaining_slots: Sequence[AvailabilitySlot],
    date_intensity_caps: Mapping[date, Intensity],
    avoid_by_date: Mapping[date, Collection[MuscleGroup]],
    equipment: Collection[EquipmentType],
    days_per_week: int,
    session_length_min: int,
    overrides: Sequence[ScheduleOverrideData] = (),
    restricted_exercise_terms: Collection[str] = (),
    violations: Sequence[Violation] | None = None,
) -> dict[str, Any]:
    """Build the sanitized payload for adapting an existing plan."""
    payload: dict[str, Any] = {
        "allowed_dates": [d.isoformat() for d in allowed_dates],
        "current_sessions_on_allowed_dates": [
            s.model_dump(mode="json") for s in current_allowed_sessions
        ],
        "sessions_to_reschedule": list(sessions_to_reschedule),
        "remaining_free_slots": [s.model_dump(mode="json") for s in remaining_slots],
        "overrides": [ov.model_dump(mode="json") for ov in overrides],
        "date_intensity_caps": {
            d.isoformat(): cap.value for d, cap in sorted(date_intensity_caps.items())
        },
        "avoid_by_date": {
            d.isoformat(): sorted(m.value for m in muscles)
            for d, muscles in sorted(avoid_by_date.items())
        },
        "restricted_exercise_terms": sorted({t.lower() for t in restricted_exercise_terms}),
        "equipment": sorted(e.value for e in equipment),
        "days_per_week": days_per_week,
        "session_length_min": session_length_min,
    }
    if violations:
        payload["violations"] = [v.model_dump(mode="json") for v in violations]
    return payload


async def adapt_plan(
    *,
    allowed_dates: Sequence[date],
    current_allowed_sessions: Sequence[Session],
    sessions_to_reschedule: Sequence[dict[str, Any]],
    remaining_slots: Sequence[AvailabilitySlot],
    date_intensity_caps: Mapping[date, Intensity],
    avoid_by_date: Mapping[date, Collection[MuscleGroup]],
    equipment: Collection[EquipmentType],
    days_per_week: int,
    session_length_min: int,
    overrides: Sequence[ScheduleOverrideData] = (),
    restricted_exercise_terms: Collection[str] = (),
    violations: Sequence[Violation] | None = None,
    client: AsyncGroq | None = None,
    model: str | None = None,
) -> AdaptedSessionsOutput:
    """Ask the LLM to propose minimal session updates for the allowed dates only."""
    payload = build_adapt_plan_payload(
        allowed_dates=allowed_dates,
        current_allowed_sessions=current_allowed_sessions,
        sessions_to_reschedule=sessions_to_reschedule,
        remaining_slots=remaining_slots,
        date_intensity_caps=date_intensity_caps,
        avoid_by_date=avoid_by_date,
        equipment=equipment,
        days_per_week=days_per_week,
        session_length_min=session_length_min,
        overrides=overrides,
        restricted_exercise_terms=restricted_exercise_terms,
        violations=violations,
    )
    return await generate_structured_output(
        system_prompt=ADAPT_PLAN_SYSTEM_PROMPT,
        user_payload=payload,
        output_model=AdaptedSessionsOutput,
        client=client,
        model=model,
    )
