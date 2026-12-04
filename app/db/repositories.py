"""Async database repository layer. All SQL reads and writes live here."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time, timedelta
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AvailabilityRule,
    AvailabilitySource,
    ChangeLog,
    Equipment,
    EquipmentItem,
    Event,
    ExerciseLog,
    FitnessLevel,
    Goal,
    Mood,
    PlanStatus,
    PlanVersion,
    ProcessedUpdate,
    Profile,
    RecoveryCheckin,
    ScheduleOverride,
    User,
    UserDecision,
    UserRestriction,
    WorkoutLog,
    WorkoutStatus,
)

_UNSET: Any = object()


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


async def create_user(
    session: AsyncSession,
    *,
    telegram_chat_id: int,
    timezone: str,
    onboarding_step: str | None = None,
    onboarding_complete: bool = False,
) -> User:
    user = User(
        telegram_chat_id=telegram_chat_id,
        timezone=timezone,
        onboarding_step=onboarding_step,
        onboarding_complete=onboarding_complete,
    )
    session.add(user)
    await session.flush()
    await session.refresh(user)
    return user


async def get_user_by_id(session: AsyncSession, user_id: int) -> User | None:
    return await session.get(User, user_id)


async def get_user_by_telegram_chat_id(
    session: AsyncSession, telegram_chat_id: int
) -> User | None:
    stmt = select(User).where(User.telegram_chat_id == telegram_chat_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def update_user_onboarding(
    session: AsyncSession,
    user_id: int,
    *,
    onboarding_step: str | None = _UNSET,
    onboarding_complete: bool | None = None,
) -> User:
    user = await session.get(User, user_id)
    if user is None:
        raise ValueError(f"User {user_id} not found")
    if onboarding_step is not _UNSET:
        user.onboarding_step = onboarding_step
    if onboarding_complete is not None:
        user.onboarding_complete = onboarding_complete
    await session.flush()
    await session.refresh(user)
    return user


async def list_onboarded_users(session: AsyncSession) -> list[User]:
    stmt = select(User).where(User.onboarding_complete.is_(True)).order_by(User.id)
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def update_user_flow_state(
    session: AsyncSession,
    user_id: int,
    flow_state: dict[str, Any] | None,
) -> User:
    user = await session.get(User, user_id)
    if user is None:
        raise ValueError(f"User {user_id} not found")
    user.flow_state = flow_state
    await session.flush()
    await session.refresh(user)
    return user


async def set_user_safety_pause(
    session: AsyncSession,
    user_id: int,
    *,
    paused: bool,
    paused_at: datetime | None = None,
) -> User:
    user = await session.get(User, user_id)
    if user is None:
        raise ValueError(f"User {user_id} not found")
    user.safety_paused = paused
    if paused:
        user.safety_paused_at = paused_at
    await session.flush()
    await session.refresh(user)
    return user


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


async def save_profile(
    session: AsyncSession,
    user_id: int,
    *,
    goal: Goal | None = _UNSET,
    level: FitnessLevel | None = _UNSET,
    age: int | None = _UNSET,
    weight_kg: float | None = _UNSET,
    height_cm: float | None = _UNSET,
    limitations_text: str | None = _UNSET,
    reminder_time: time | None = _UNSET,
    days_per_week: int | None = _UNSET,
    session_length_min: int | None = _UNSET,
    busy_times_text: str | None = _UNSET,
    medical_clearance: bool | None = _UNSET,
) -> Profile:
    profile = await session.get(Profile, user_id)
    if profile is None:
        profile = Profile(user_id=user_id)
        session.add(profile)

    if goal is not _UNSET:
        profile.goal = goal
    if level is not _UNSET:
        profile.level = level
    if age is not _UNSET:
        profile.age = age
    if weight_kg is not _UNSET:
        profile.weight_kg = weight_kg
    if height_cm is not _UNSET:
        profile.height_cm = height_cm
    if limitations_text is not _UNSET:
        profile.limitations_text = limitations_text
    if reminder_time is not _UNSET:
        profile.reminder_time = reminder_time
    if days_per_week is not _UNSET:
        profile.days_per_week = days_per_week
    if session_length_min is not _UNSET:
        profile.session_length_min = session_length_min
    if busy_times_text is not _UNSET:
        profile.busy_times_text = busy_times_text
    if medical_clearance is not _UNSET:
        profile.medical_clearance = medical_clearance

    await session.flush()
    await session.refresh(profile)
    return profile


async def get_profile_by_user_id(session: AsyncSession, user_id: int) -> Profile | None:
    return await session.get(Profile, user_id)


# ---------------------------------------------------------------------------
# Equipment
# ---------------------------------------------------------------------------


async def replace_user_equipment(
    session: AsyncSession, user_id: int, items: Sequence[EquipmentItem]
) -> list[Equipment]:
    await session.execute(delete(Equipment).where(Equipment.user_id == user_id))
    unique_items = list(dict.fromkeys(items))
    rows = [Equipment(user_id=user_id, item=item) for item in unique_items]
    session.add_all(rows)
    await session.flush()
    return rows


async def list_user_equipment(session: AsyncSession, user_id: int) -> list[Equipment]:
    stmt = select(Equipment).where(Equipment.user_id == user_id).order_by(Equipment.item)
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def toggle_user_equipment(
    session: AsyncSession, user_id: int, item: EquipmentItem
) -> tuple[bool, list[EquipmentItem]]:
    """Toggle a single equipment item for a user and return (is_now_selected, selected_items)."""
    existing = await session.get(Equipment, (user_id, item))
    if existing is not None:
        await session.delete(existing)
        selected = False
    else:
        session.add(Equipment(user_id=user_id, item=item))
        selected = True
    await session.flush()
    rows = await list_user_equipment(session, user_id)
    return selected, [row.item for row in rows]


async def reset_user_onboarding_data(session: AsyncSession, user_id: int) -> None:
    """Delete a user's profile, equipment, and availability rules rows."""
    await session.execute(delete(AvailabilityRule).where(AvailabilityRule.user_id == user_id))
    await session.execute(delete(Equipment).where(Equipment.user_id == user_id))
    await session.execute(delete(Profile).where(Profile.user_id == user_id))
    await session.flush()


# ---------------------------------------------------------------------------
# Availability rules
# ---------------------------------------------------------------------------


async def add_availability_rule(
    session: AsyncSession,
    *,
    user_id: int,
    weekday: int,
    start_time: time,
    end_time: time,
    source: AvailabilitySource,
) -> AvailabilityRule:
    rule = AvailabilityRule(
        user_id=user_id,
        weekday=weekday,
        start_time=start_time,
        end_time=end_time,
        source=source,
    )
    session.add(rule)
    await session.flush()
    await session.refresh(rule)
    return rule


async def replace_availability_rules(
    session: AsyncSession,
    user_id: int,
    rules: Sequence[dict[str, Any]],
) -> list[AvailabilityRule]:
    await session.execute(delete(AvailabilityRule).where(AvailabilityRule.user_id == user_id))
    rows = [
        AvailabilityRule(
            user_id=user_id,
            weekday=rule["weekday"],
            start_time=rule["start_time"],
            end_time=rule["end_time"],
            source=rule["source"],
        )
        for rule in rules
    ]
    session.add_all(rows)
    await session.flush()
    for row in rows:
        await session.refresh(row)
    return rows


async def list_availability_rules(
    session: AsyncSession, user_id: int
) -> list[AvailabilityRule]:
    stmt = (
        select(AvailabilityRule)
        .where(AvailabilityRule.user_id == user_id)
        .order_by(AvailabilityRule.weekday, AvailabilityRule.start_time)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def delete_availability_rules_by_source(
    session: AsyncSession, user_id: int, source: AvailabilitySource
) -> None:
    await session.execute(
        delete(AvailabilityRule).where(
            AvailabilityRule.user_id == user_id,
            AvailabilityRule.source == source,
        )
    )
    await session.flush()


# ---------------------------------------------------------------------------
# Schedule overrides
# ---------------------------------------------------------------------------


async def create_schedule_override(
    session: AsyncSession,
    *,
    user_id: int,
    start_date: date,
    end_date: date,
    max_duration_min: int | None = None,
    unavailable: bool = False,
    note: str | None = None,
) -> ScheduleOverride:
    override = ScheduleOverride(
        user_id=user_id,
        start_date=start_date,
        end_date=end_date,
        max_duration_min=max_duration_min,
        unavailable=unavailable,
        note=note,
    )
    session.add(override)
    await session.flush()
    await session.refresh(override)
    return override


async def list_schedule_overrides(
    session: AsyncSession,
    user_id: int,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[ScheduleOverride]:
    stmt = select(ScheduleOverride).where(ScheduleOverride.user_id == user_id)
    if start_date is not None:
        stmt = stmt.where(ScheduleOverride.end_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(ScheduleOverride.start_date <= end_date)
    stmt = stmt.order_by(ScheduleOverride.start_date, ScheduleOverride.id)
    result = await session.execute(stmt)
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Plan versions
# ---------------------------------------------------------------------------


async def save_plan_version(
    session: AsyncSession,
    *,
    user_id: int,
    version_number: int,
    week_start_date: date,
    status: PlanStatus,
    plan_json: dict[str, Any],
    created_by_event: str | None = None,
) -> PlanVersion:
    plan = PlanVersion(
        user_id=user_id,
        version_number=version_number,
        week_start_date=week_start_date,
        status=status,
        plan_json=plan_json,
        created_by_event=created_by_event,
    )
    session.add(plan)
    await session.flush()
    await session.refresh(plan)
    return plan


async def get_plan_version_by_id(
    session: AsyncSession, plan_version_id: int
) -> PlanVersion | None:
    return await session.get(PlanVersion, plan_version_id)


async def get_active_plan_version(
    session: AsyncSession, user_id: int
) -> PlanVersion | None:
    stmt = (
        select(PlanVersion)
        .where(PlanVersion.user_id == user_id, PlanVersion.status == PlanStatus.ACTIVE)
        .order_by(PlanVersion.week_start_date.desc(), PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_active_plan_for_date(
    session: AsyncSession, user_id: int, target_date: date
) -> PlanVersion | None:
    """Return the active plan version whose 7-day week contains target_date."""
    min_start = target_date - timedelta(days=6)
    stmt = (
        select(PlanVersion)
        .where(
            PlanVersion.user_id == user_id,
            PlanVersion.status == PlanStatus.ACTIVE,
            PlanVersion.week_start_date <= target_date,
            PlanVersion.week_start_date >= min_start,
        )
        .order_by(PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_active_plans(session: AsyncSession, user_id: int) -> list[PlanVersion]:
    """Return all active plan versions for a user, ordered oldest week first."""
    stmt = (
        select(PlanVersion)
        .where(PlanVersion.user_id == user_id, PlanVersion.status == PlanStatus.ACTIVE)
        .order_by(PlanVersion.week_start_date.asc(), PlanVersion.version_number.desc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def list_active_plans_not_ended(
    session: AsyncSession, user_id: int, today: date
) -> list[PlanVersion]:
    """Return active plan versions whose week has not ended (week_start + 6 >= today)."""
    min_week_start = today - timedelta(days=6)
    stmt = (
        select(PlanVersion)
        .where(
            PlanVersion.user_id == user_id,
            PlanVersion.status == PlanStatus.ACTIVE,
            PlanVersion.week_start_date >= min_week_start,
        )
        .order_by(PlanVersion.week_start_date.asc(), PlanVersion.version_number.desc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_latest_plan_version_for_week(
    session: AsyncSession, user_id: int, week_start_date: date
) -> PlanVersion | None:
    stmt = (
        select(PlanVersion)
        .where(
            PlanVersion.user_id == user_id,
            PlanVersion.week_start_date == week_start_date,
        )
        .order_by(PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_pending_plan_version_for_week(
    session: AsyncSession, user_id: int, week_start_date: date
) -> PlanVersion | None:
    stmt = (
        select(PlanVersion)
        .where(
            PlanVersion.user_id == user_id,
            PlanVersion.week_start_date == week_start_date,
            PlanVersion.status == PlanStatus.PENDING_APPROVAL,
        )
        .order_by(PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_pending_plan_version(
    session: AsyncSession, user_id: int
) -> PlanVersion | None:
    stmt = (
        select(PlanVersion)
        .where(
            PlanVersion.user_id == user_id,
            PlanVersion.status == PlanStatus.PENDING_APPROVAL,
        )
        .order_by(PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_latest_plan_version(
    session: AsyncSession, user_id: int
) -> PlanVersion | None:
    stmt = (
        select(PlanVersion)
        .where(PlanVersion.user_id == user_id)
        .order_by(PlanVersion.version_number.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_plan_versions(session: AsyncSession, user_id: int) -> list[PlanVersion]:
    stmt = (
        select(PlanVersion)
        .where(PlanVersion.user_id == user_id)
        .order_by(PlanVersion.version_number.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_next_plan_version_number(session: AsyncSession, user_id: int) -> int:
    stmt = select(func.coalesce(func.max(PlanVersion.version_number), 0) + 1).where(
        PlanVersion.user_id == user_id
    )
    result = await session.execute(stmt)
    return int(result.scalar_one())


async def reject_pending_adaptations(
    session: AsyncSession, user_id: int, week_start_date: date | None = None
) -> None:
    """Reject pending plan_versions (scoped to week_start_date if given) and their change_logs."""
    plan_conds = [
        PlanVersion.user_id == user_id,
        PlanVersion.status == PlanStatus.PENDING_APPROVAL,
    ]
    if week_start_date is not None:
        plan_conds.append(PlanVersion.week_start_date == week_start_date)

    pending_ids_result = await session.execute(
        select(PlanVersion.id).where(*plan_conds)
    )
    pending_ids = list(pending_ids_result.scalars().all())
    if pending_ids:
        await session.execute(
            update(PlanVersion)
            .where(PlanVersion.id.in_(pending_ids))
            .values(status=PlanStatus.REJECTED)
        )
        await session.execute(
            update(ChangeLog)
            .where(
                ChangeLog.user_id == user_id,
                ChangeLog.user_decision == UserDecision.PENDING,
                ChangeLog.to_version_id.in_(pending_ids),
            )
            .values(user_decision=UserDecision.REJECTED)
        )
    elif week_start_date is None:
        await session.execute(
            update(ChangeLog)
            .where(
                ChangeLog.user_id == user_id,
                ChangeLog.user_decision == UserDecision.PENDING,
            )
            .values(user_decision=UserDecision.REJECTED)
        )
    await session.flush()


async def get_change_log_by_id(
    session: AsyncSession, change_log_id: int
) -> ChangeLog | None:
    return await session.get(ChangeLog, change_log_id)


async def get_change_log_for_to_version(
    session: AsyncSession, to_version_id: int
) -> ChangeLog | None:
    stmt = (
        select(ChangeLog)
        .where(ChangeLog.to_version_id == to_version_id)
        .order_by(ChangeLog.id.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_recent_change_logs(
    session: AsyncSession, user_id: int, limit: int = 5
) -> list[ChangeLog]:
    stmt = (
        select(ChangeLog)
        .where(ChangeLog.user_id == user_id)
        .order_by(ChangeLog.created_at.desc(), ChangeLog.id.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def list_active_plans_with_users(
    session: AsyncSession,
) -> list[tuple[User, Profile | None, PlanVersion]]:
    stmt = (
        select(User, Profile, PlanVersion)
        .join(PlanVersion, PlanVersion.user_id == User.id)
        .outerjoin(Profile, Profile.user_id == User.id)
        .where(PlanVersion.status == PlanStatus.ACTIVE)
        .order_by(
            User.id.asc(),
            PlanVersion.week_start_date.asc(),
            PlanVersion.version_number.desc(),
        )
    )
    result = await session.execute(stmt)
    return [(user, profile, plan_row) for user, profile, plan_row in result.all()]


async def update_plan_version_status(
    session: AsyncSession, plan_version_id: int, status: PlanStatus
) -> PlanVersion:
    plan = await session.get(PlanVersion, plan_version_id)
    if plan is None:
        raise ValueError(f"PlanVersion {plan_version_id} not found")
    plan.status = status
    await session.flush()
    await session.refresh(plan)
    return plan


async def supersede_plan_version(
    session: AsyncSession,
    old_version_id: int,
    new_version_id: int | None = None,
) -> tuple[PlanVersion, PlanVersion | None]:
    old_plan = await session.get(PlanVersion, old_version_id)
    if old_plan is None:
        raise ValueError(f"PlanVersion {old_version_id} not found")
    old_plan.status = PlanStatus.SUPERSEDED

    new_plan: PlanVersion | None = None
    if new_version_id is not None:
        new_plan = await session.get(PlanVersion, new_version_id)
        if new_plan is None:
            raise ValueError(f"PlanVersion {new_version_id} not found")
        if new_plan.user_id != old_plan.user_id:
            raise ValueError("Cannot supersede a plan version with a different user's plan")
        new_plan.status = PlanStatus.ACTIVE

    await session.flush()
    await session.refresh(old_plan)
    if new_plan is not None:
        await session.refresh(new_plan)
    return old_plan, new_plan


# ---------------------------------------------------------------------------
# Change logs
# ---------------------------------------------------------------------------


async def create_change_log(
    session: AsyncSession,
    *,
    user_id: int,
    from_version_id: int | None,
    to_version_id: int,
    diff_json: dict[str, Any],
    explanation_json: dict[str, Any],
    user_decision: UserDecision,
) -> ChangeLog:
    change_log = ChangeLog(
        user_id=user_id,
        from_version_id=from_version_id,
        to_version_id=to_version_id,
        diff_json=diff_json,
        explanation_json=explanation_json,
        user_decision=user_decision,
    )
    session.add(change_log)
    await session.flush()
    await session.refresh(change_log)
    return change_log


async def update_change_log_decision(
    session: AsyncSession, change_log_id: int, user_decision: UserDecision
) -> ChangeLog:
    change_log = await session.get(ChangeLog, change_log_id)
    if change_log is None:
        raise ValueError(f"ChangeLog {change_log_id} not found")
    change_log.user_decision = user_decision
    await session.flush()
    await session.refresh(change_log)
    return change_log


async def get_pending_change_log(
    session: AsyncSession, user_id: int
) -> ChangeLog | None:
    stmt = (
        select(ChangeLog)
        .where(
            ChangeLog.user_id == user_id,
            ChangeLog.user_decision == UserDecision.PENDING,
        )
        .order_by(ChangeLog.created_at.desc(), ChangeLog.id.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# Workout logs & exercise logs
# ---------------------------------------------------------------------------


async def save_workout_log(
    session: AsyncSession,
    *,
    user_id: int,
    plan_version_id: int,
    session_date: date,
    status: WorkoutStatus,
    rpe: int | None = None,
    notes: str | None = None,
    exercises: Sequence[dict[str, Any]] | None = None,
) -> WorkoutLog:
    workout_log = WorkoutLog(
        user_id=user_id,
        plan_version_id=plan_version_id,
        session_date=session_date,
        status=status,
        rpe=rpe,
        notes=notes,
    )
    session.add(workout_log)
    await session.flush()

    if exercises:
        exercise_rows = [
            ExerciseLog(
                workout_log_id=workout_log.id,
                exercise_name=item["exercise_name"],
                sets=item["sets"],
                reps=item["reps"],
                weight_kg=item.get("weight_kg"),
            )
            for item in exercises
        ]
        session.add_all(exercise_rows)
        await session.flush()

    await session.refresh(workout_log)
    return workout_log


async def list_workout_logs(
    session: AsyncSession,
    user_id: int,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[WorkoutLog]:
    stmt = select(WorkoutLog).where(WorkoutLog.user_id == user_id)
    if start_date is not None:
        stmt = stmt.where(WorkoutLog.session_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(WorkoutLog.session_date <= end_date)
    stmt = stmt.order_by(WorkoutLog.session_date.asc(), WorkoutLog.id.asc())
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def list_exercise_logs_for_workout(
    session: AsyncSession, workout_log_id: int
) -> list[ExerciseLog]:
    stmt = (
        select(ExerciseLog)
        .where(ExerciseLog.workout_log_id == workout_log_id)
        .order_by(ExerciseLog.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_workout_log_for_session(
    session: AsyncSession, plan_version_id: int, session_date: date
) -> WorkoutLog | None:
    stmt = select(WorkoutLog).where(
        WorkoutLog.plan_version_id == plan_version_id,
        WorkoutLog.session_date == session_date,
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_workout_logs_for_plan(
    session: AsyncSession, plan_version_id: int
) -> list[WorkoutLog]:
    stmt = (
        select(WorkoutLog)
        .where(WorkoutLog.plan_version_id == plan_version_id)
        .order_by(WorkoutLog.session_date.asc(), WorkoutLog.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def insert_workout_log_if_absent(
    session: AsyncSession,
    *,
    user_id: int,
    plan_version_id: int,
    session_date: date,
    status: WorkoutStatus,
    rpe: int | None = None,
    notes: str | None = None,
) -> WorkoutLog | None:
    """Insert a workout_logs row if none exists for (plan_version_id, session_date)."""
    stmt = (
        pg_insert(WorkoutLog)
        .values(
            user_id=user_id,
            plan_version_id=plan_version_id,
            session_date=session_date,
            status=status,
            rpe=rpe,
            notes=notes,
        )
        .on_conflict_do_nothing(index_elements=["plan_version_id", "session_date"])
        .returning(WorkoutLog.id)
    )
    result = await session.execute(stmt)
    inserted_id = result.scalar_one_or_none()
    if inserted_id is None:
        return None
    await session.flush()
    return await session.get(WorkoutLog, inserted_id)


async def update_workout_log_rpe(
    session: AsyncSession, workout_log_id: int, rpe: int
) -> WorkoutLog:
    log = await session.get(WorkoutLog, workout_log_id)
    if log is None:
        raise ValueError(f"WorkoutLog {workout_log_id} not found")
    log.rpe = rpe
    await session.flush()
    await session.refresh(log)
    return log


async def add_exercise_log(
    session: AsyncSession,
    workout_log_id: int,
    *,
    exercise_name: str,
    sets: int,
    reps: int,
    weight_kg: float | None = None,
) -> ExerciseLog:
    row = ExerciseLog(
        workout_log_id=workout_log_id,
        exercise_name=exercise_name,
        sets=sets,
        reps=reps,
        weight_kg=weight_kg,
    )
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return row


async def count_missed_workouts_in_window(
    session: AsyncSession,
    user_id: int,
    checkin_date: date,
    lookback_days: int = 7,
) -> int:
    """Count missed/skipped workout_logs in the lookback_days strictly before checkin_date."""
    window_start = checkin_date - timedelta(days=lookback_days)
    stmt = select(func.count(WorkoutLog.id)).where(
        WorkoutLog.user_id == user_id,
        WorkoutLog.status.in_((WorkoutStatus.MISSED, WorkoutStatus.SKIPPED)),
        WorkoutLog.session_date >= window_start,
        WorkoutLog.session_date < checkin_date,
    )
    result = await session.execute(stmt)
    return int(result.scalar_one())


# ---------------------------------------------------------------------------
# Recovery check-ins
# ---------------------------------------------------------------------------


async def save_recovery_checkin(
    session: AsyncSession,
    *,
    user_id: int,
    checkin_date: date,
    mood: Mood,
    readiness_score: int,
    sleep_hours: float | None = None,
    soreness_json: dict[str, int] | None = None,
) -> RecoveryCheckin:
    checkin = RecoveryCheckin(
        user_id=user_id,
        checkin_date=checkin_date,
        mood=mood,
        sleep_hours=sleep_hours,
        soreness_json={} if soreness_json is None else soreness_json,
        readiness_score=readiness_score,
    )
    session.add(checkin)
    await session.flush()
    await session.refresh(checkin)
    return checkin


async def list_recovery_checkins(
    session: AsyncSession,
    user_id: int,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[RecoveryCheckin]:
    stmt = select(RecoveryCheckin).where(RecoveryCheckin.user_id == user_id)
    if start_date is not None:
        stmt = stmt.where(RecoveryCheckin.checkin_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(RecoveryCheckin.checkin_date <= end_date)
    stmt = stmt.order_by(RecoveryCheckin.checkin_date.asc(), RecoveryCheckin.id.asc())
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_latest_recovery_checkin(
    session: AsyncSession, user_id: int
) -> RecoveryCheckin | None:
    stmt = (
        select(RecoveryCheckin)
        .where(RecoveryCheckin.user_id == user_id)
        .order_by(RecoveryCheckin.checkin_date.desc(), RecoveryCheckin.id.desc())
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_recovery_checkin_for_date(
    session: AsyncSession, user_id: int, checkin_date: date
) -> RecoveryCheckin | None:
    stmt = (
        select(RecoveryCheckin)
        .where(
            RecoveryCheckin.user_id == user_id,
            RecoveryCheckin.checkin_date == checkin_date,
        )
        .limit(1)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_recovery_checkins_in_range(
    session: AsyncSession, user_id: int, start_date: date, end_date: date
) -> list[RecoveryCheckin]:
    stmt = (
        select(RecoveryCheckin)
        .where(
            RecoveryCheckin.user_id == user_id,
            RecoveryCheckin.checkin_date >= start_date,
            RecoveryCheckin.checkin_date <= end_date,
        )
        .order_by(RecoveryCheckin.checkin_date.asc(), RecoveryCheckin.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


async def create_event(
    session: AsyncSession,
    *,
    user_id: int,
    event_type: str,
    payload_json: dict[str, Any],
    processed: bool = False,
) -> Event:
    event = Event(
        user_id=user_id,
        type=event_type,
        payload_json=payload_json,
        processed=processed,
    )
    session.add(event)
    await session.flush()
    await session.refresh(event)
    return event


async def mark_event_processed(session: AsyncSession, event_id: int) -> Event:
    event = await session.get(Event, event_id)
    if event is None:
        raise ValueError(f"Event {event_id} not found")
    event.processed = True
    await session.flush()
    await session.refresh(event)
    return event


async def list_unprocessed_events(
    session: AsyncSession, user_id: int | None = None
) -> list[Event]:
    stmt = select(Event).where(Event.processed.is_(False))
    if user_id is not None:
        stmt = stmt.where(Event.user_id == user_id)
    stmt = stmt.order_by(Event.created_at.asc(), Event.id.asc())
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def get_event_by_id(session: AsyncSession, event_id: int) -> Event | None:
    return await session.get(Event, event_id)


async def claim_event(session: AsyncSession, event_id: int) -> Event | None:
    """Atomically claim an unprocessed event. Returns the Event only if claimed."""
    stmt = (
        update(Event)
        .where(Event.id == event_id, Event.processed.is_(False))
        .values(processed=True)
        .returning(Event.id)
    )
    result = await session.execute(stmt)
    claimed_id = result.scalar_one_or_none()
    if claimed_id is None:
        return None
    await session.flush()
    return await session.get(Event, claimed_id)


async def record_event_error(
    session: AsyncSession, event_id: int, error_message: str
) -> None:
    """Store an error key in events.payload_json while leaving processed=True."""
    event = await session.get(Event, event_id)
    if event is None:
        return
    updated_payload = dict(event.payload_json or {})
    updated_payload["error"] = error_message
    event.payload_json = updated_payload
    event.processed = True
    await session.flush()


async def mark_event_skipped(
    session: AsyncSession, event_id: int, reason: str
) -> None:
    """Mark an event processed with skipped=<reason> in payload_json."""
    event = await session.get(Event, event_id)
    if event is None:
        return
    updated_payload = dict(event.payload_json or {})
    updated_payload["skipped"] = reason
    event.payload_json = updated_payload
    event.processed = True
    await session.flush()


async def has_event_for_plan_version(
    session: AsyncSession, user_id: int, event_type: str, plan_version_id: int
) -> bool:
    """Return True if an event of event_type already exists for plan_version_id."""
    stmt = select(Event.payload_json).where(
        Event.user_id == user_id,
        Event.type == event_type,
    )
    result = await session.execute(stmt)
    for payload in result.scalars().all():
        if isinstance(payload, dict) and payload.get("plan_version_id") == plan_version_id:
            return True
    return False


async def list_workout_logs_for_user_in_range(
    session: AsyncSession, user_id: int, start_date: date, end_date: date
) -> list[WorkoutLog]:
    stmt = (
        select(WorkoutLog)
        .where(
            WorkoutLog.user_id == user_id,
            WorkoutLog.session_date >= start_date,
            WorkoutLog.session_date <= end_date,
        )
        .order_by(WorkoutLog.session_date.asc(), WorkoutLog.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# User restrictions
# ---------------------------------------------------------------------------


async def create_user_restriction(
    session: AsyncSession,
    *,
    user_id: int,
    kind: str,
    terms: Sequence[str],
    start_date: date,
    end_date: date | None = None,
    note: str | None = None,
) -> UserRestriction:
    row = UserRestriction(
        user_id=user_id,
        kind=kind,
        terms=list(terms),
        start_date=start_date,
        end_date=end_date,
        note=note,
    )
    session.add(row)
    await session.flush()
    await session.refresh(row)
    return row


async def list_active_user_restrictions(
    session: AsyncSession, user_id: int, today: date
) -> list[UserRestriction]:
    stmt = (
        select(UserRestriction)
        .where(
            UserRestriction.user_id == user_id,
            UserRestriction.cancelled_at.is_(None),
            or_(UserRestriction.end_date.is_(None), UserRestriction.end_date >= today),
        )
        .order_by(UserRestriction.created_at.asc(), UserRestriction.id.asc())
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def cancel_user_restriction(
    session: AsyncSession,
    user_id: int,
    restriction_id: int,
    cancelled_at: datetime,
) -> UserRestriction | None:
    row = await session.get(UserRestriction, restriction_id)
    if row is None or row.user_id != user_id or row.cancelled_at is not None:
        return None
    row.cancelled_at = cancelled_at
    await session.flush()
    await session.refresh(row)
    return row


# ---------------------------------------------------------------------------
# Processed Telegram updates (idempotency)
# ---------------------------------------------------------------------------


async def record_processed_update(
    session: AsyncSession,
    update_id: int,
    *,
    received_at: datetime | None = None,
) -> bool:
    """Insert update_id with ON CONFLICT DO NOTHING. Returns True if newly inserted."""
    values: dict[str, Any] = {"update_id": update_id}
    if received_at is not None:
        values["received_at"] = received_at
    stmt = (
        pg_insert(ProcessedUpdate)
        .values(**values)
        .on_conflict_do_nothing(index_elements=["update_id"])
        .returning(ProcessedUpdate.update_id)
    )
    result = await session.execute(stmt)
    return result.scalar_one_or_none() is not None


async def prune_processed_updates(
    session: AsyncSession,
    older_than: datetime,
) -> int:
    """Delete processed_updates rows older than older_than and return count deleted."""
    stmt = (
        delete(ProcessedUpdate)
        .where(ProcessedUpdate.received_at < older_than)
        .returning(ProcessedUpdate.update_id)
    )
    result = await session.execute(stmt)
    return len(result.scalars().all())
