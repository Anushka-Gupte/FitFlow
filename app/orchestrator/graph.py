"""LangGraph state machine for adaptive workout plan rescheduling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from groq import AsyncGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Bot

from app.agents.explainer_agent import (
    build_explainer_facts,
    build_template_fallback,
    derive_constraint_ids,
    format_diff_lines,
    generate_explanation,
)
from app.agents.llm_client import LLMCallError, LLMOutputError
from app.agents.planner_agent import (
    NoAvailabilitySlots,
    PlanGenerationFailed,
    adapt_plan,
    generate_validated_plan,
    rules_to_slots,
)
from app.agents.recovery_agent import assess_recovery, build_recovery_windows
from app.agents.schemas import (
    AvailabilitySlot,
    EquipmentType,
    Focus,
    Intensity,
    MuscleGroup,
    PlanDiff,
    RecoveryAssessment,
    ScheduleOverrideData,
    Session,
    Violation,
    WeeklyPlan,
    WeeklyStats,
)
from app.bot import keyboards, messages
from app.core.diff import ChangeClassification, classify_diff, diff_plans
from app.core.rules import (
    MAX_PLANNER_RETRIES,
    MAX_WEEKLY_VOLUME_INCREASE_PCT,
    REVIEW_PROGRESS_MAX_AVG_RPE,
    REVIEW_PROGRESS_MIN_ADHERENCE_PCT,
)
from app.core.validator import compute_plan_volume, validate_plan
from app.db import repositories as repo
from app.db.models import (
    PlanStatus,
    RecoveryCheckin,
    UserDecision,
    WorkoutLog,
    WorkoutStatus,
)
from app.scheduler.jobs import rebuild_user_jobs, schedule_plan_nudge_job

_MAX_CHANGES_EVENTS = frozenset({"workout_missed", "low_readiness", "move_requested"})
_CONSTRAINT_CHANGE_EVENTS = frozenset(
    {"schedule_changed", "restriction_added", "equipment_changed"}
)


class AdaptationState(BaseModel):
    """Typed Pydantic state passed across LangGraph adaptation nodes."""

    event_id: int
    user_id: int
    chat_id: int = 0
    plan_version_id: int | None = None
    week_label: str | None = None
    event_type: str = ""
    event_date: date | None = None
    today_local: date | None = None

    active_plan_id: int | None = None
    active_plan: WeeklyPlan | None = None
    days_per_week: int = 3
    session_length_min: int = 45
    equipment: list[EquipmentType] = Field(default_factory=list)

    first_changeable_date: date | None = None
    frozen_dates: list[date] = Field(default_factory=list)
    dropped_dates: list[date] = Field(default_factory=list)
    allowed_dates: list[date] = Field(default_factory=list)
    sessions_to_reschedule: list[dict[str, Any]] = Field(default_factory=list)

    all_slots: list[AvailabilitySlot] = Field(default_factory=list)
    remaining_slots: list[AvailabilitySlot] = Field(default_factory=list)
    overrides: list[ScheduleOverrideData] = Field(default_factory=list)

    restricted_exercise_terms: list[str] = Field(default_factory=list)
    restriction_avoid_by_date: dict[date, list[MuscleGroup]] = Field(default_factory=dict)

    recovery_assessment: RecoveryAssessment | None = None
    date_intensity_caps: dict[date, Intensity] = Field(default_factory=dict)
    avoid_by_date: dict[date, list[MuscleGroup]] = Field(default_factory=dict)

    move_from_date: date | None = None
    move_to_date: date | None = None
    direct_move_succeeded: bool = False
    move_fallback_prefix: str | None = None
    requested_change_line: str | None = None

    attempt: int = 0
    last_violations: list[Violation] = Field(default_factory=list)
    all_loop_violation_codes: list[str] = Field(default_factory=list)
    candidate_plan: WeeklyPlan | None = None

    diff: PlanDiff | None = None
    classification: ChangeClassification | None = None
    explanation_json: dict[str, Any] | None = None
    explanation_chunks: list[str] = Field(default_factory=list)
    explanation_text: str | None = None

    early_exit_reason: str | None = None
    new_plan_version_id: int | None = None
    change_log_id: int | None = None


def compute_weekly_stats(
    *,
    plan: WeeklyPlan,
    workout_logs: Sequence[WorkoutLog],
    checkins: Sequence[RecoveryCheckin],
    previous_plan: WeeklyPlan | None = None,
) -> WeeklyStats:
    """Pure deterministic Monday-to-Saturday weekly review stats (Sunday excluded)."""
    week_start = plan.week_start_date
    sat_date = week_start + timedelta(days=5)

    mon_sat_sessions = [
        s for s in plan.sessions if week_start <= s.date <= sat_date
    ]
    planned = sum(1 for s in mon_sat_sessions if s.focus != Focus.REST)

    mon_sat_logs = [
        log for log in workout_logs if week_start <= log.session_date <= sat_date
    ]
    completed = sum(1 for log in mon_sat_logs if log.status == WorkoutStatus.DONE)
    partial = sum(1 for log in mon_sat_logs if log.status == WorkoutStatus.PARTIAL)
    skipped = sum(1 for log in mon_sat_logs if log.status == WorkoutStatus.SKIPPED)
    missed = sum(1 for log in mon_sat_logs if log.status == WorkoutStatus.MISSED)

    adherence_pct = round(100 * completed / planned) if planned > 0 else 0

    rpe_vals = [log.rpe for log in mon_sat_logs if log.rpe is not None]
    avg_rpe = round(sum(rpe_vals) / len(rpe_vals), 1) if rpe_vals else None

    mon_sat_checkins = [
        c for c in checkins if week_start <= c.checkin_date <= sat_date
    ]
    readiness_vals = [c.readiness_score for c in mon_sat_checkins]
    avg_readiness = (
        round(sum(readiness_vals) / len(readiness_vals), 1) if readiness_vals else None
    )

    mon_sat_plan = WeeklyPlan(week_start_date=week_start, sessions=mon_sat_sessions)
    planned_volume, _ = compute_plan_volume(mon_sat_plan)

    previous_volume: float | None = None
    volume_change_pct: float | None = None
    if previous_plan is not None:
        prev_start = previous_plan.week_start_date
        prev_sat = prev_start + timedelta(days=5)
        prev_mon_sat = WeeklyPlan(
            week_start_date=prev_start,
            sessions=[s for s in previous_plan.sessions if prev_start <= s.date <= prev_sat],
        )
        previous_volume, _ = compute_plan_volume(prev_mon_sat)
        if previous_volume > 0:
            volume_change_pct = round(
                ((planned_volume - previous_volume) / previous_volume) * 100.0, 1
            )

    can_progress = adherence_pct >= REVIEW_PROGRESS_MIN_ADHERENCE_PCT and (
        avg_rpe is None or avg_rpe <= REVIEW_PROGRESS_MAX_AVG_RPE
    )
    next_cap = MAX_WEEKLY_VOLUME_INCREASE_PCT if can_progress else 0

    return WeeklyStats(
        week_start_date=week_start,
        completed=completed,
        planned=planned,
        partial=partial,
        skipped=skipped,
        missed=missed,
        adherence_pct=adherence_pct,
        avg_rpe=avg_rpe,
        avg_readiness=avg_readiness,
        planned_volume=planned_volume,
        previous_volume=previous_volume,
        volume_change_pct=volume_change_pct,
        next_week_max_volume_increase_pct=next_cap,
    )


def _unplaced_labels(sessions_to_reschedule: list[dict[str, Any]]) -> list[str]:
    return [
        f"{item.get('focus', 'workout')} ({item.get('original_date', '')})"
        for item in sessions_to_reschedule
    ]


def _requested_change_summary(event_type: str, payload: dict[str, Any]) -> str | None:
    if event_type == "schedule_changed":
        return "updated your schedule availability or duration limits"
    if event_type == "restriction_added":
        return "added an exercise or muscle-group restriction"
    if event_type == "equipment_changed":
        return "updated your available equipment"
    if event_type == "move_requested":
        from_s = payload.get("from_date", "")
        to_s = payload.get("to_date", "")
        if from_s and to_s:
            return (
                f"move session from {messages.format_date_human(date.fromisoformat(from_s))} "
                f"to {messages.format_date_human(date.fromisoformat(to_s))}"
            )
        return "move a scheduled session"
    return None


def _try_direct_move(
    *,
    active_plan: WeeklyPlan,
    from_date: date,
    to_date: date,
    all_slots: list[AvailabilitySlot],
    overrides: list[ScheduleOverrideData],
    days_per_week: int,
    session_length_min: int,
    equipment: list[EquipmentType],
    date_intensity_caps: dict[date, Intensity],
    avoid_by_date: dict[date, list[MuscleGroup]],
    restricted_exercise_terms: list[str],
    first_changeable_date: date | None,
    dropped_dates: list[date],
) -> tuple[WeeklyPlan | None, list[Violation]]:
    """Attempt a deterministic direct move of one session from `from_date` to `to_date`."""
    source_session = next(
        (s for s in active_plan.sessions if s.date == from_date and s.focus != Focus.REST),
        None,
    )
    if source_session is None:
        return None, [
            Violation(
                code="NO_SLOT",
                message="Source session not found.",
                session_date=from_date,
            )
        ]

    active_ov = [ov for ov in overrides if ov.start_date <= to_date <= ov.end_date]
    if any(ov.unavailable for ov in active_ov):
        return None, [
            Violation(
                code="NO_SLOT",
                message="Target date is marked unavailable.",
                session_date=to_date,
            )
        ]

    ov_caps = [ov.max_duration_min for ov in active_ov if ov.max_duration_min is not None]
    max_allowed = min([session_length_min, *ov_caps]) if ov_caps else session_length_min

    day_slots = sorted(
        (s for s in all_slots if s.weekday == to_date.weekday()),
        key=lambda s: s.start_time,
    )
    chosen_slot: AvailabilitySlot | None = None
    for slot in day_slots:
        slot_len = (slot.end_time.hour * 60 + slot.end_time.minute) - (
            slot.start_time.hour * 60 + slot.start_time.minute
        )
        if source_session.duration_min <= min(slot_len, max_allowed):
            chosen_slot = slot
            break

    if chosen_slot is None:
        code = "SESSION_EXCEEDS_SLOT" if day_slots else "NO_SLOT"
        return None, [
            Violation(
                code=code,
                message="No fitting slot on target date.",
                session_date=to_date,
            )
        ]

    moved_session = source_session.model_copy(
        update={"date": to_date, "start_time": chosen_slot.start_time}
    )
    other_sessions = [
        s
        for s in active_plan.sessions
        if s.date != from_date and not (s.date == to_date and s.focus == Focus.REST)
    ]
    candidate = WeeklyPlan(
        week_start_date=active_plan.week_start_date,
        sessions=sorted([*other_sessions, moved_session], key=lambda s: (s.date, s.start_time)),
    )
    violations = validate_plan(
        candidate,
        week_start_date=active_plan.week_start_date,
        days_per_week=days_per_week,
        session_length_min=session_length_min,
        slots=all_slots,
        overrides=overrides,
        equipment=equipment,
        intensity_cap=Intensity.HIGH,
        previous_plan=active_plan,
        date_intensity_caps=date_intensity_caps,
        avoid_by_date=avoid_by_date,
        first_changeable_date=first_changeable_date,
        original_plan=active_plan,
        dropped_dates=dropped_dates,
        restricted_exercise_terms=restricted_exercise_terms,
        enforce_max_changes=True,
    )
    if violations:
        return None, violations
    return candidate, []


def build_adaptation_graph(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    bot: Bot,
    now_fn: Callable[[str], datetime],
    llm_client: AsyncGroq | None = None,
    llm_model: str | None = None,
    explainer_client: AsyncGroq | None = None,
    scheduler: AsyncIOScheduler | None = None,
    on_event_created: Callable[[int], object] | None = None,
):
    """Build and compile the Phase 5/6/7 LangGraph adaptation workflow."""
    resolved_explainer_client = explainer_client if explainer_client is not None else llm_client

    async def load_state(state: AdaptationState) -> dict[str, Any]:
        async with session_factory() as session:
            event = await repo.get_event_by_id(session, state.event_id)
            if event is None:
                return {"early_exit_reason": "no_active_plan"}

            user = await repo.get_user_by_id(session, event.user_id)
            if user is None:
                return {"early_exit_reason": "no_active_plan"}

            today_local = now_fn(user.timezone).date()
            payload = event.payload_json or {}
            raw_date = payload.get("session_date") or payload.get("date")
            event_date = date.fromisoformat(raw_date) if raw_date else today_local

            if state.plan_version_id is not None:
                active_plan_row = await repo.get_plan_version_by_id(
                    session, state.plan_version_id
                )
                if (
                    active_plan_row is None
                    or active_plan_row.user_id != user.id
                    or active_plan_row.status != PlanStatus.ACTIVE
                ):
                    active_plan_row = None
            else:
                active_plan_row = await repo.get_active_plan_for_date(
                    session, user.id, event_date
                )
                if active_plan_row is None:
                    active_plan_row = await repo.get_active_plan_version(session, user.id)

            if active_plan_row is None:
                return {"chat_id": user.telegram_chat_id, "early_exit_reason": "no_active_plan"}

            plan = WeeklyPlan.model_validate(active_plan_row.plan_json)

            week_start = plan.week_start_date
            week_end = week_start + timedelta(days=6)
            if event.type in ("workout_missed", "low_readiness"):
                if event_date < week_start or event_date > week_end:
                    return {
                        "chat_id": user.telegram_chat_id,
                        "event_type": event.type,
                        "event_date": event_date,
                        "today_local": today_local,
                        "early_exit_reason": "no_active_plan",
                    }
            elif today_local > week_end:
                return {
                    "chat_id": user.telegram_chat_id,
                    "event_type": event.type,
                    "event_date": event_date,
                    "today_local": today_local,
                    "early_exit_reason": "no_active_plan",
                }

            profile = await repo.get_profile_by_user_id(session, user.id)
            equipment_rows = await repo.list_user_equipment(session, user.id)
            workout_logs = await repo.list_workout_logs_for_plan(session, active_plan_row.id)
            active_restrictions = await repo.list_active_user_restrictions(
                session, user.id, max(today_local, week_start)
            )

        if event.type == "workout_missed":
            first_changeable = max(event_date + timedelta(days=1), today_local)
        else:
            first_changeable = max(today_local, week_start)

        logged_dates = {log.session_date for log in workout_logs}
        missed_or_skipped_dates = sorted(
            {
                log.session_date
                for log in workout_logs
                if log.status in (WorkoutStatus.MISSED, WorkoutStatus.SKIPPED)
            }
        )

        move_from_date: date | None = None
        move_to_date: date | None = None
        if event.type == "move_requested":
            if payload.get("from_date") and payload.get("to_date"):
                move_from_date = date.fromisoformat(payload["from_date"])
                move_to_date = date.fromisoformat(payload["to_date"])

        all_week_dates = [week_start + timedelta(days=i) for i in range(7)]
        frozen_dates = [
            d for d in all_week_dates if d < first_changeable or d in logged_dates
        ]
        frozen_set = set(frozen_dates)
        allowed_dates = [
            d for d in all_week_dates if d >= first_changeable and d not in frozen_set
        ]

        dropped_set = set(missed_or_skipped_dates)
        if move_from_date is not None:
            dropped_set.add(move_from_date)
        dropped_dates = sorted(dropped_set)

        sessions_to_reschedule = [
            {
                "original_date": s.date.isoformat(),
                "focus": s.focus.value,
                "muscle_groups": [m.value for m in s.muscle_groups],
                "duration_min": s.duration_min,
            }
            for s in plan.sessions
            if s.focus != Focus.REST and s.date in dropped_set
        ]

        restricted_terms: list[str] = []
        restriction_avoid: dict[date, set[MuscleGroup]] = {}
        for r in active_restrictions:
            if r.start_date > week_end:
                continue
            if r.kind == "exercise":
                for term in r.terms:
                    low = term.strip().lower()
                    if low and low not in restricted_terms:
                        restricted_terms.append(low)
            elif r.kind == "muscle_group":
                r_start = max(today_local, r.start_date, week_start)
                r_end = min(week_end, r.end_date) if r.end_date is not None else week_end
                curr = r_start
                while curr <= r_end:
                    bucket = restriction_avoid.setdefault(curr, set())
                    for m_str in r.terms:
                        try:
                            bucket.add(MuscleGroup(m_str))
                        except ValueError:
                            pass
                    curr += timedelta(days=1)

        if not allowed_dates:
            await bot.send_message(
                chat_id=user.telegram_chat_id,
                text=messages.format_adaptation_failed(_unplaced_labels(sessions_to_reschedule)),
            )
            return {
                "chat_id": user.telegram_chat_id,
                "event_type": event.type,
                "event_date": event_date,
                "today_local": today_local,
                "active_plan_id": active_plan_row.id,
                "active_plan": plan,
                "early_exit_reason": "no_allowed_dates",
            }

        return {
            "chat_id": user.telegram_chat_id,
            "event_type": event.type,
            "event_date": event_date,
            "today_local": today_local,
            "active_plan_id": active_plan_row.id,
            "active_plan": plan,
            "days_per_week": (profile.days_per_week if profile and profile.days_per_week else 3),
            "session_length_min": (
                profile.session_length_min if profile and profile.session_length_min else 45
            ),
            "equipment": [EquipmentType(row.item.value) for row in equipment_rows],
            "first_changeable_date": first_changeable,
            "frozen_dates": frozen_dates,
            "dropped_dates": dropped_dates,
            "allowed_dates": allowed_dates,
            "sessions_to_reschedule": sessions_to_reschedule,
            "restricted_exercise_terms": restricted_terms,
            "restriction_avoid_by_date": {
                d: sorted(ms, key=lambda m: m.value) for d, ms in restriction_avoid.items()
            },
            "move_from_date": move_from_date,
            "move_to_date": move_to_date,
            "requested_change_line": _requested_change_summary(event.type, payload),
        }

    async def context_node(state: AdaptationState) -> dict[str, Any]:
        assert state.active_plan is not None
        week_start = state.active_plan.week_start_date
        week_end = week_start + timedelta(days=6)
        async with session_factory() as session:
            rules = await repo.list_availability_rules(session, state.user_id)
            override_rows = await repo.list_schedule_overrides(
                session, state.user_id, start_date=week_start, end_date=week_end
            )

        all_slots = rules_to_slots(rules)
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

        unavailable_dates = {
            d
            for d in state.allowed_dates
            if any(ov.unavailable and ov.start_date <= d <= ov.end_date for ov in overrides)
        }
        available_weekdays = {
            d.weekday() for d in state.allowed_dates if d not in unavailable_dates
        }
        remaining_slots = [s for s in all_slots if s.weekday in available_weekdays]
        return {
            "all_slots": all_slots,
            "remaining_slots": remaining_slots,
            "overrides": overrides,
        }

    async def recovery_node(state: AdaptationState) -> dict[str, Any]:
        assert state.today_local is not None and state.active_plan is not None
        async with session_factory() as session:
            checkin = await repo.get_recovery_checkin_for_date(
                session, state.user_id, state.today_local
            )

        allowed_set = set(state.allowed_dates)
        filtered_caps: dict[date, Intensity] = {}
        merged_avoid: dict[date, set[MuscleGroup]] = {}
        assessment: RecoveryAssessment | None = None

        for d, muscles in state.restriction_avoid_by_date.items():
            if d in allowed_set:
                merged_avoid.setdefault(d, set()).update(muscles)

        if checkin is not None:
            assessment = assess_recovery(
                checkin_date=checkin.checkin_date,
                readiness_score=checkin.readiness_score,
                soreness_json=checkin.soreness_json,
            )
            raw_caps, raw_avoid = build_recovery_windows(assessment)
            for d, cap in raw_caps.items():
                if d in allowed_set:
                    filtered_caps[d] = cap
            for d, muscles in raw_avoid.items():
                if d in allowed_set:
                    merged_avoid.setdefault(d, set()).update(muscles)

        avoid_sorted = {
            d: sorted(ms, key=lambda m: m.value) for d, ms in merged_avoid.items()
        }
        updates: dict[str, Any] = {
            "recovery_assessment": assessment,
            "date_intensity_caps": filtered_caps,
            "avoid_by_date": avoid_sorted,
        }

        # Direct move attempt for move_requested (before any LLM call)
        if (
            state.event_type == "move_requested"
            and state.move_from_date is not None
            and state.move_to_date is not None
            and len(state.sessions_to_reschedule) == 1
        ):
            direct_plan, direct_violations = _try_direct_move(
                active_plan=state.active_plan,
                from_date=state.move_from_date,
                to_date=state.move_to_date,
                all_slots=state.all_slots,
                overrides=state.overrides,
                days_per_week=state.days_per_week,
                session_length_min=state.session_length_min,
                equipment=state.equipment,
                date_intensity_caps=filtered_caps,
                avoid_by_date=avoid_sorted,
                restricted_exercise_terms=state.restricted_exercise_terms,
                first_changeable_date=state.first_changeable_date,
                dropped_dates=state.dropped_dates,
            )
            if direct_plan is not None:
                updates["candidate_plan"] = direct_plan
                updates["direct_move_succeeded"] = True
                return updates
            plain_reasons = messages.describe_violations_plain(direct_violations)
            updates["move_fallback_prefix"] = (
                f"I could not move that session directly because {plain_reasons} — "
                "here is the closest option I can offer:"
            )
            updates["last_violations"] = direct_violations
            updates["all_loop_violation_codes"] = list(
                {*state.all_loop_violation_codes, *(v.code for v in direct_violations)}
            )
            return updates

        # Pre-validate active plan for schedule/restriction/equipment changes
        if state.event_type in _CONSTRAINT_CHANGE_EVENTS:
            dropped_set = set(state.dropped_dates)
            check_plan = WeeklyPlan(
                week_start_date=state.active_plan.week_start_date,
                sessions=[
                    s for s in state.active_plan.sessions if s.date not in dropped_set
                ],
            )
            initial_violations = validate_plan(
                check_plan,
                week_start_date=state.active_plan.week_start_date,
                days_per_week=state.days_per_week,
                session_length_min=state.session_length_min,
                slots=state.all_slots,
                overrides=state.overrides,
                equipment=state.equipment,
                intensity_cap=Intensity.HIGH,
                previous_plan=state.active_plan,
                date_intensity_caps=filtered_caps,
                avoid_by_date=avoid_sorted,
                first_changeable_date=state.first_changeable_date,
                original_plan=state.active_plan,
                dropped_dates=state.dropped_dates,
                restricted_exercise_terms=state.restricted_exercise_terms,
                enforce_max_changes=False,
            )
            if not initial_violations and not state.sessions_to_reschedule:
                await bot.send_message(
                    chat_id=state.chat_id,
                    text=messages.CHANGE_ALREADY_FITS_TEXT,
                )
                updates["early_exit_reason"] = "already_fits"
                return updates
            updates["last_violations"] = initial_violations
            updates["all_loop_violation_codes"] = list(
                {*state.all_loop_violation_codes, *(v.code for v in initial_violations)}
            )

        return updates

    async def planner_node(state: AdaptationState) -> dict[str, Any]:
        assert state.active_plan is not None
        next_attempt = state.attempt + 1
        allowed_set = set(state.allowed_dates)
        dropped_set = set(state.dropped_dates)
        current_allowed_sessions = [
            s
            for s in state.active_plan.sessions
            if s.date in allowed_set and s.date not in dropped_set
        ]

        output = await adapt_plan(
            allowed_dates=state.allowed_dates,
            current_allowed_sessions=current_allowed_sessions,
            sessions_to_reschedule=state.sessions_to_reschedule,
            remaining_slots=state.remaining_slots,
            date_intensity_caps=state.date_intensity_caps,
            avoid_by_date=state.avoid_by_date,
            equipment=state.equipment,
            days_per_week=state.days_per_week,
            session_length_min=state.session_length_min,
            overrides=state.overrides,
            restricted_exercise_terms=state.restricted_exercise_terms,
            violations=state.last_violations or None,
            client=llm_client,
            model=llm_model,
        )

        disallowed_dates = [s.date for s in output.sessions if s.date not in allowed_set]
        if disallowed_dates:
            violations = [
                Violation(
                    code="DATE_NOT_ALLOWED",
                    message=(
                        f"Planner returned session on non-allowed date {d.isoformat()}. "
                        "Only allowed dates may be returned."
                    ),
                    session_date=d,
                )
                for d in disallowed_dates
            ]
            return {
                "attempt": next_attempt,
                "candidate_plan": None,
                "last_violations": violations,
            }

        frozen_set = set(state.frozen_dates)
        frozen_kept: list[Session] = [
            s
            for s in state.active_plan.sessions
            if s.date in frozen_set and s.date not in dropped_set
        ]
        assembled_sessions = sorted(
            [*frozen_kept, *output.sessions],
            key=lambda s: (s.date, s.start_time),
        )
        candidate = WeeklyPlan(
            week_start_date=state.active_plan.week_start_date,
            sessions=assembled_sessions,
        )
        return {
            "attempt": next_attempt,
            "candidate_plan": candidate,
            "last_violations": [],
        }

    async def validator_node(state: AdaptationState) -> dict[str, Any]:
        assert state.active_plan is not None
        if state.candidate_plan is None:
            violations = list(state.last_violations)
        else:
            violations = validate_plan(
                state.candidate_plan,
                week_start_date=state.active_plan.week_start_date,
                days_per_week=state.days_per_week,
                session_length_min=state.session_length_min,
                slots=state.all_slots,
                overrides=state.overrides,
                equipment=state.equipment,
                intensity_cap=Intensity.HIGH,
                previous_plan=state.active_plan,
                date_intensity_caps=state.date_intensity_caps,
                avoid_by_date=state.avoid_by_date,
                first_changeable_date=state.first_changeable_date,
                original_plan=state.active_plan,
                dropped_dates=state.dropped_dates,
                restricted_exercise_terms=state.restricted_exercise_terms,
                enforce_max_changes=(state.event_type in _MAX_CHANGES_EVENTS),
            )

        accumulated_codes = list(
            {*state.all_loop_violation_codes, *(v.code for v in violations)}
        )
        if violations and state.attempt >= MAX_PLANNER_RETRIES:
            await bot.send_message(
                chat_id=state.chat_id,
                text=messages.format_adaptation_failed(
                    _unplaced_labels(state.sessions_to_reschedule)
                ),
            )
            return {
                "last_violations": violations,
                "all_loop_violation_codes": accumulated_codes,
                "early_exit_reason": "planner_failure",
            }
        return {
            "last_violations": violations,
            "all_loop_violation_codes": accumulated_codes,
        }

    async def diff_node(state: AdaptationState) -> dict[str, Any]:
        assert state.active_plan is not None and state.candidate_plan is not None
        plan_diff = diff_plans(state.active_plan, state.candidate_plan)
        return {"diff": plan_diff}

    async def classify_change_node(state: AdaptationState) -> dict[str, Any]:
        assert state.diff is not None
        classification = classify_diff(state.diff)
        if classification == "no_change":
            readiness_score = (
                state.recovery_assessment.readiness_score
                if state.recovery_assessment is not None
                else None
            )
            await bot.send_message(
                chat_id=state.chat_id,
                text=messages.format_adaptation_no_change(readiness_score),
            )
            return {
                "classification": classification,
                "early_exit_reason": "no_change",
            }
        return {"classification": classification}

    async def explain_node(state: AdaptationState) -> dict[str, Any]:
        assert (
            state.diff is not None
            and state.classification is not None
            and state.active_plan is not None
        )
        readiness_score = (
            state.recovery_assessment.readiness_score
            if state.recovery_assessment is not None
            else None
        )
        intensity_cap = (
            state.recovery_assessment.intensity_cap.value
            if state.recovery_assessment is not None
            else None
        )
        avoided_muscles = sorted(
            {m.value for ms in state.avoid_by_date.values() for m in ms}
        )
        constraint_ids = derive_constraint_ids(
            has_availability_slots=bool(state.all_slots),
            has_session_length=True,
            has_schedule_overrides=bool(state.overrides),
            has_readiness_cap=bool(state.date_intensity_caps),
            has_avoid_muscles=bool(avoided_muscles),
            has_restrictions=bool(
                state.restricted_exercise_terms or state.restriction_avoid_by_date
            ),
            has_equipment_limit=bool(state.equipment),
            has_volume_cap=False,
            violation_codes=state.all_loop_violation_codes,
        )
        changes_lines = format_diff_lines(state.diff, weekday_only=False)
        overrides_summary = [
            {
                "start_date": ov.start_date.isoformat(),
                "end_date": ov.end_date.isoformat(),
                "unavailable": ov.unavailable,
                "max_duration_min": ov.max_duration_min,
            }
            for ov in state.overrides
        ]
        facts = build_explainer_facts(
            trigger=state.event_type,
            week_start_date=state.active_plan.week_start_date,
            diff=state.diff,
            constraint_ids=constraint_ids,
            weekday_only=False,
            readiness_score=readiness_score,
            intensity_cap=intensity_cap,
            avoided_muscles=avoided_muscles,
            overrides_summary=overrides_summary,
            equipment_list=[eq.value for eq in state.equipment],
        )
        fb_summary, fb_why, fb_impact = build_template_fallback(
            trigger=state.event_type,
            diff=state.diff,
            constraint_ids=constraint_ids,
            readiness_score=readiness_score,
        )
        explanation_json = await generate_explanation(
            facts=facts,
            changes_lines=changes_lines,
            constraint_ids=constraint_ids,
            fallback_summary=fb_summary,
            fallback_why=fb_why,
            fallback_impact=fb_impact,
            client=resolved_explainer_client,
            model=llm_model,
        )
        footer = (
            None
            if state.classification == "auto_apply"
            else "Tap Accept to apply these changes, or Keep original."
        )
        chunks = messages.format_explanation_message(
            explanation_json,
            requested_change=state.requested_change_line,
            fallback_prefix=state.move_fallback_prefix,
            week_label=state.week_label,
            footer=footer,
        )
        return {
            "explanation_json": explanation_json,
            "explanation_chunks": chunks,
            "explanation_text": "\n\n".join(chunks),
        }

    async def apply_or_ask_node(state: AdaptationState) -> dict[str, Any]:
        assert (
            state.active_plan_id is not None
            and state.candidate_plan is not None
            and state.diff is not None
            and state.classification is not None
            and state.explanation_json is not None
            and state.explanation_chunks
        )

        async with session_factory() as session:
            await repo.reject_pending_adaptations(
                session,
                state.user_id,
                week_start_date=state.candidate_plan.week_start_date,
            )
            next_version_number = await repo.get_next_plan_version_number(
                session, state.user_id
            )

            if state.classification == "auto_apply":
                await repo.update_plan_version_status(
                    session, state.active_plan_id, PlanStatus.SUPERSEDED
                )
                new_plan_row = await repo.save_plan_version(
                    session,
                    user_id=state.user_id,
                    version_number=next_version_number,
                    week_start_date=state.candidate_plan.week_start_date,
                    status=PlanStatus.ACTIVE,
                    plan_json=state.candidate_plan.model_dump(mode="json"),
                    created_by_event=state.event_type,
                )
                change_log = await repo.create_change_log(
                    session,
                    user_id=state.user_id,
                    from_version_id=state.active_plan_id,
                    to_version_id=new_plan_row.id,
                    diff_json=state.diff.model_dump(mode="json"),
                    explanation_json=state.explanation_json,
                    user_decision=UserDecision.AUTO_APPLIED,
                )
                await session.commit()
                new_plan_id = new_plan_row.id
                change_log_id = change_log.id
            else:
                new_plan_row = await repo.save_plan_version(
                    session,
                    user_id=state.user_id,
                    version_number=next_version_number,
                    week_start_date=state.candidate_plan.week_start_date,
                    status=PlanStatus.PENDING_APPROVAL,
                    plan_json=state.candidate_plan.model_dump(mode="json"),
                    created_by_event=state.event_type,
                )
                change_log = await repo.create_change_log(
                    session,
                    user_id=state.user_id,
                    from_version_id=state.active_plan_id,
                    to_version_id=new_plan_row.id,
                    diff_json=state.diff.model_dump(mode="json"),
                    explanation_json=state.explanation_json,
                    user_decision=UserDecision.PENDING,
                )
                await session.commit()
                new_plan_id = new_plan_row.id
                change_log_id = change_log.id

        if state.classification == "auto_apply":
            if scheduler is not None:
                await rebuild_user_jobs(
                    scheduler,
                    state.user_id,
                    bot=bot,
                    session_factory=session_factory,
                    now_fn=now_fn,
                    on_event_created=on_event_created,
                )
            markup = keyboards.undo_change_keyboard(change_log_id)
        else:
            markup = keyboards.change_proposal_keyboard(change_log_id)

        last_idx = len(state.explanation_chunks) - 1
        for idx, chunk in enumerate(state.explanation_chunks):
            await bot.send_message(
                chat_id=state.chat_id,
                text=chunk,
                reply_markup=markup if idx == last_idx else None,
            )

        return {"new_plan_version_id": new_plan_id, "change_log_id": change_log_id}

    def route_after_load(state: AdaptationState) -> str:
        if state.early_exit_reason is not None:
            return END
        return "context"

    def route_after_recovery(state: AdaptationState) -> str:
        if state.early_exit_reason is not None:
            return END
        if state.direct_move_succeeded:
            return "diff"
        return "planner"

    def route_after_validator(state: AdaptationState) -> str:
        if state.early_exit_reason is not None:
            return END
        if state.last_violations:
            return "planner"
        return "diff"

    def route_after_classify(state: AdaptationState) -> str:
        if state.early_exit_reason is not None:
            return END
        return "explain"

    graph = StateGraph(AdaptationState)
    graph.add_node("load_state", load_state)
    graph.add_node("context", context_node)
    graph.add_node("recovery", recovery_node)
    graph.add_node("planner", planner_node)
    graph.add_node("validator", validator_node)
    graph.add_node("diff", diff_node)
    graph.add_node("classify_change", classify_change_node)
    graph.add_node("explain", explain_node)
    graph.add_node("apply_or_ask", apply_or_ask_node)

    graph.add_edge(START, "load_state")
    graph.add_conditional_edges(
        "load_state", route_after_load, {"context": "context", END: END}
    )
    graph.add_edge("context", "recovery")
    graph.add_conditional_edges(
        "recovery",
        route_after_recovery,
        {"planner": "planner", "diff": "diff", END: END},
    )
    graph.add_edge("planner", "validator")
    graph.add_conditional_edges(
        "validator",
        route_after_validator,
        {"planner": "planner", "diff": "diff", END: END},
    )
    graph.add_edge("diff", "classify_change")
    graph.add_conditional_edges(
        "classify_change", route_after_classify, {"explain": "explain", END: END}
    )
    graph.add_edge("explain", "apply_or_ask")
    graph.add_edge("apply_or_ask", END)

    return graph.compile()


class WeeklyReviewState(BaseModel):
    """Typed Pydantic state for the Phase 7 weekly review and next-week planning workflow."""

    user_id: int
    chat_id: int = 0
    source_plan_version_id: int | None = None
    repeat_previous_week: bool = False

    user_timezone: str = "UTC"
    reminder_time: Any = None
    current_plan: WeeklyPlan | None = None
    previous_plan: WeeklyPlan | None = None
    next_week_start: date | None = None

    goal: str = "general_fitness"
    fitness_level: str = "beginner"
    age: int | None = None
    limitations_text: str | None = None
    days_per_week: int = 3
    session_length_min: int = 45
    equipment: list[EquipmentType] = Field(default_factory=list)
    slots: list[AvailabilitySlot] = Field(default_factory=list)
    overrides: list[ScheduleOverrideData] = Field(default_factory=list)
    restricted_exercise_terms: list[str] = Field(default_factory=list)
    avoid_by_date: dict[date, list[MuscleGroup]] = Field(default_factory=dict)

    weekly_stats: WeeklyStats | None = None
    max_volume_increase_pct: int = MAX_WEEKLY_VOLUME_INCREASE_PCT

    next_plan: WeeklyPlan | None = None
    diff: PlanDiff | None = None
    explanation_json: dict[str, Any] | None = None
    explanation_chunks: list[str] = Field(default_factory=list)

    new_plan_version_id: int | None = None
    change_log_id: int | None = None
    early_exit_reason: str | None = None


def build_weekly_review_graph(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    bot: Bot,
    now_fn: Callable[[str], datetime],
    llm_client: AsyncGroq | None = None,
    llm_model: str | None = None,
    explainer_client: AsyncGroq | None = None,
    scheduler: AsyncIOScheduler | None = None,
    on_event_created: Callable[[int], object] | None = None,
):
    """Build and compile the Phase 7 LangGraph weekly review & next-week planner workflow."""
    resolved_explainer_client = explainer_client if explainer_client is not None else llm_client

    async def load_state(state: WeeklyReviewState) -> dict[str, Any]:
        async with session_factory() as session:
            user = await repo.get_user_by_id(session, state.user_id)
            if user is None:
                return {"early_exit_reason": "user_not_found"}

            source_row = (
                await repo.get_plan_version_by_id(session, state.source_plan_version_id)
                if state.source_plan_version_id is not None
                else await repo.get_active_plan_version(session, user.id)
            )
            if source_row is None or source_row.user_id != user.id:
                return {
                    "chat_id": user.telegram_chat_id,
                    "early_exit_reason": "no_source_plan",
                }

            current_plan = WeeklyPlan.model_validate(source_row.plan_json)
            next_week_start = current_plan.week_start_date + timedelta(days=7)
            next_week_end = next_week_start + timedelta(days=6)
            prev_week_start = current_plan.week_start_date - timedelta(days=7)

            prev_row = await repo.get_latest_plan_version_for_week(
                session, user.id, prev_week_start
            )
            previous_plan = (
                WeeklyPlan.model_validate(prev_row.plan_json)
                if prev_row is not None
                else None
            )

            profile = await repo.get_profile_by_user_id(session, user.id)
            equipment_rows = await repo.list_user_equipment(session, user.id)
            rules = await repo.list_availability_rules(session, user.id)
            override_rows = await repo.list_schedule_overrides(
                session, user.id, start_date=next_week_start, end_date=next_week_end
            )
            active_restrictions = await repo.list_active_user_restrictions(
                session, user.id, next_week_start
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
        avoid_map: dict[date, set[MuscleGroup]] = {}
        for r in active_restrictions:
            if r.start_date > next_week_end:
                continue
            if r.kind == "exercise":
                for term in r.terms:
                    low = term.strip().lower()
                    if low and low not in restricted_terms:
                        restricted_terms.append(low)
            elif r.kind == "muscle_group":
                r_start = max(next_week_start, r.start_date)
                r_end = min(next_week_end, r.end_date) if r.end_date is not None else next_week_end
                curr = r_start
                while curr <= r_end:
                    bucket = avoid_map.setdefault(curr, set())
                    for m_str in r.terms:
                        try:
                            bucket.add(MuscleGroup(m_str))
                        except ValueError:
                            pass
                    curr += timedelta(days=1)

        return {
            "chat_id": user.telegram_chat_id,
            "user_timezone": user.timezone,
            "reminder_time": profile.reminder_time if profile else None,
            "source_plan_version_id": source_row.id,
            "current_plan": current_plan,
            "previous_plan": previous_plan,
            "next_week_start": next_week_start,
            "goal": profile.goal.value if profile and profile.goal else "general_fitness",
            "fitness_level": profile.level.value if profile and profile.level else "beginner",
            "age": profile.age if profile else None,
            "limitations_text": profile.limitations_text if profile else None,
            "days_per_week": (profile.days_per_week if profile and profile.days_per_week else 3),
            "session_length_min": (
                profile.session_length_min if profile and profile.session_length_min else 45
            ),
            "equipment": [EquipmentType(row.item.value) for row in equipment_rows],
            "slots": slots,
            "overrides": overrides,
            "restricted_exercise_terms": restricted_terms,
            "avoid_by_date": {
                d: sorted(ms, key=lambda m: m.value) for d, ms in avoid_map.items()
            },
        }

    async def stats_node(state: WeeklyReviewState) -> dict[str, Any]:
        assert state.current_plan is not None and state.source_plan_version_id is not None
        week_start = state.current_plan.week_start_date
        sat_date = week_start + timedelta(days=5)
        async with session_factory() as session:
            logs = await repo.list_workout_logs_for_user_in_range(
                session, state.user_id, week_start, sat_date
            )
            checkins = await repo.list_recovery_checkins_in_range(
                session, state.user_id, week_start, sat_date
            )

        stats = compute_weekly_stats(
            plan=state.current_plan,
            workout_logs=logs,
            checkins=checkins,
            previous_plan=state.previous_plan,
        )
        cap = 0 if state.repeat_previous_week else stats.next_week_max_volume_increase_pct
        return {
            "weekly_stats": stats,
            "max_volume_increase_pct": cap,
        }

    async def planner_validator_node(state: WeeklyReviewState) -> dict[str, Any]:
        assert state.current_plan is not None and state.next_week_start is not None
        try:
            next_plan = await generate_validated_plan(
                week_start_date=state.next_week_start,
                days_per_week=state.days_per_week,
                session_length_min=state.session_length_min,
                goal=state.goal,
                level=state.fitness_level,
                age=state.age,
                limitations_text=state.limitations_text,
                slots=state.slots,
                overrides=state.overrides,
                equipment=state.equipment,
                previous_plan=state.current_plan,
                max_volume_increase_pct=state.max_volume_increase_pct,
                previous_week_sessions=state.current_plan.sessions,
                previous_plan_sessions=state.current_plan.sessions,
                restricted_exercise_terms=state.restricted_exercise_terms,
                avoid_by_date=state.avoid_by_date,
                repeat_previous_week=state.repeat_previous_week,
                client=llm_client,
                model=llm_model,
            )
            return {"next_plan": next_plan}
        except (PlanGenerationFailed, NoAvailabilitySlots, LLMOutputError, LLMCallError):
            await bot.send_message(
                chat_id=state.chat_id,
                text=messages.WEEKLY_REVIEW_FAILED_TEXT,
                reply_markup=keyboards.weekly_retry_keyboard(state.next_week_start),
            )
            return {"early_exit_reason": "generation_failed"}

    async def diff_node(state: WeeklyReviewState) -> dict[str, Any]:
        assert state.current_plan is not None and state.next_plan is not None
        shifted_sessions = [
            s.model_copy(update={"date": s.date - timedelta(days=7)})
            for s in state.next_plan.sessions
        ]
        shifted_next = WeeklyPlan(
            week_start_date=state.current_plan.week_start_date,
            sessions=shifted_sessions,
        )
        plan_diff = diff_plans(state.current_plan, shifted_next)
        return {"diff": plan_diff}

    async def explain_node(state: WeeklyReviewState) -> dict[str, Any]:
        assert (
            state.diff is not None
            and state.next_week_start is not None
            and state.weekly_stats is not None
        )
        trigger = "weekly_repeat" if state.repeat_previous_week else "weekly_review"
        avoided_muscles = sorted(
            {m.value for ms in state.avoid_by_date.values() for m in ms}
        )
        constraint_ids = derive_constraint_ids(
            has_availability_slots=bool(state.slots),
            has_session_length=True,
            has_schedule_overrides=bool(state.overrides),
            has_readiness_cap=False,
            has_avoid_muscles=bool(avoided_muscles),
            has_restrictions=bool(
                state.restricted_exercise_terms or state.avoid_by_date
            ),
            has_equipment_limit=bool(state.equipment),
            has_volume_cap=True,
        )
        changes_lines = format_diff_lines(state.diff, weekday_only=True)
        facts = build_explainer_facts(
            trigger=trigger,
            week_start_date=state.next_week_start,
            diff=state.diff,
            constraint_ids=constraint_ids,
            weekday_only=True,
            avoided_muscles=avoided_muscles,
            overrides_summary=[
                {
                    "start_date": ov.start_date.isoformat(),
                    "end_date": ov.end_date.isoformat(),
                    "unavailable": ov.unavailable,
                    "max_duration_min": ov.max_duration_min,
                }
                for ov in state.overrides
            ],
            equipment_list=[eq.value for eq in state.equipment],
            max_volume_increase_pct=state.max_volume_increase_pct,
            weekly_stats=state.weekly_stats,
        )
        fb_summary, fb_why, fb_impact = build_template_fallback(
            trigger=trigger,
            diff=state.diff,
            constraint_ids=constraint_ids,
            weekly_stats=state.weekly_stats,
        )
        explanation_json = await generate_explanation(
            facts=facts,
            changes_lines=changes_lines,
            constraint_ids=constraint_ids,
            fallback_summary=fb_summary,
            fallback_why=fb_why,
            fallback_impact=fb_impact,
            client=resolved_explainer_client,
            model=llm_model,
        )
        chunks = messages.format_explanation_message(explanation_json)
        return {
            "explanation_json": explanation_json,
            "explanation_chunks": chunks,
        }

    async def save_and_send_node(state: WeeklyReviewState) -> dict[str, Any]:
        assert (
            state.next_plan is not None
            and state.next_week_start is not None
            and state.source_plan_version_id is not None
            and state.diff is not None
            and state.explanation_json is not None
            and state.weekly_stats is not None
        )
        async with session_factory() as session:
            await repo.reject_pending_adaptations(
                session, state.user_id, week_start_date=state.next_week_start
            )
            next_version_number = await repo.get_next_plan_version_number(
                session, state.user_id
            )
            new_plan_row = await repo.save_plan_version(
                session,
                user_id=state.user_id,
                version_number=next_version_number,
                week_start_date=state.next_week_start,
                status=PlanStatus.PENDING_APPROVAL,
                plan_json=state.next_plan.model_dump(mode="json"),
                created_by_event="weekly_review",
            )
            change_log = await repo.create_change_log(
                session,
                user_id=state.user_id,
                from_version_id=state.source_plan_version_id,
                to_version_id=new_plan_row.id,
                diff_json=state.diff.model_dump(mode="json"),
                explanation_json=state.explanation_json,
                user_decision=UserDecision.PENDING,
            )
            await session.commit()
            new_plan_id = new_plan_row.id
            change_log_id = change_log.id

        if scheduler is not None and state.reminder_time is not None:
            schedule_plan_nudge_job(
                scheduler,
                user_id=state.user_id,
                next_week_start=state.next_week_start,
                reminder_time=state.reminder_time,
                timezone_name=state.user_timezone,
                bot=bot,
                session_factory=session_factory,
                now_fn=now_fn,
            )

        if not state.repeat_previous_week:
            await bot.send_message(
                chat_id=state.chat_id,
                text=messages.format_weekly_stats(state.weekly_stats),
            )

        plan_summary = messages.format_plan_summary(
            state.next_plan, PlanStatus.PENDING_APPROVAL, next_week_label=True
        )
        await bot.send_message(chat_id=state.chat_id, text=plan_summary)

        markup = keyboards.weekly_review_keyboard(
            new_plan_id, allow_repeat=not state.repeat_previous_week
        )
        chunks = state.explanation_chunks or [
            messages.format_explanation_message(state.explanation_json)[0]
        ]
        last_idx = len(chunks) - 1
        for idx, chunk in enumerate(chunks):
            await bot.send_message(
                chat_id=state.chat_id,
                text=chunk,
                reply_markup=markup if idx == last_idx else None,
            )

        return {"new_plan_version_id": new_plan_id, "change_log_id": change_log_id}

    def route_after_load(state: WeeklyReviewState) -> str:
        return END if state.early_exit_reason is not None else "stats"

    def route_after_planner(state: WeeklyReviewState) -> str:
        return END if state.early_exit_reason is not None else "diff"

    graph = StateGraph(WeeklyReviewState)
    graph.add_node("load_state", load_state)
    graph.add_node("stats", stats_node)
    graph.add_node("planner_validator_loop", planner_validator_node)
    graph.add_node("diff", diff_node)
    graph.add_node("explain", explain_node)
    graph.add_node("save_and_send", save_and_send_node)

    graph.add_edge(START, "load_state")
    graph.add_conditional_edges(
        "load_state", route_after_load, {"stats": "stats", END: END}
    )
    graph.add_edge("stats", "planner_validator_loop")
    graph.add_conditional_edges(
        "planner_validator_loop", route_after_planner, {"diff": "diff", END: END}
    )
    graph.add_edge("diff", "explain")
    graph.add_edge("explain", "save_and_send")
    graph.add_edge("save_and_send", END)

    return graph.compile()
