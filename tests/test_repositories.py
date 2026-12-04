"""Integration tests for Alembic migrations and async repositories against TEST_DATABASE_URL."""

from __future__ import annotations

from datetime import date, time

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.pool import NullPool

from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    EquipmentItem,
    FitnessLevel,
    Goal,
    Mood,
    PlanStatus,
    UserDecision,
    WorkoutStatus,
)
from app.db.session import create_db_engine

EXPECTED_TABLES = {
    "users",
    "profiles",
    "equipment",
    "availability_rules",
    "schedule_overrides",
    "plan_versions",
    "change_logs",
    "workout_logs",
    "exercise_logs",
    "recovery_checkins",
    "events",
}


def test_alembic_upgrade_head_creates_all_tables(migrated_test_db: str) -> None:
    engine = create_db_engine(migrated_test_db, poolclass=NullPool)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert EXPECTED_TABLES.issubset(tables)
        assert "alembic_version" in tables
    finally:
        engine.dispose()


async def test_create_and_fetch_user(db_session: AsyncSession) -> None:
    user = await repo.create_user(
        db_session,
        telegram_chat_id=987654321012,
        timezone="Asia/Kolkata",
        onboarding_step="goal",
    )
    await db_session.commit()

    assert user.id is not None
    assert user.onboarding_complete is False
    assert user.created_at is not None
    assert user.created_at.tzinfo is not None

    fetched = await repo.get_user_by_telegram_chat_id(db_session, 987654321012)
    assert fetched is not None
    assert fetched.id == user.id
    assert fetched.timezone == "Asia/Kolkata"

    updated = await repo.update_user_onboarding(
        db_session,
        user.id,
        onboarding_step=None,
        onboarding_complete=True,
    )
    await db_session.commit()
    assert updated.onboarding_complete is True
    assert updated.onboarding_step is None


async def test_save_profile_step_by_step(db_session: AsyncSession) -> None:
    user = await repo.create_user(
        db_session,
        telegram_chat_id=10001,
        timezone="UTC",
        onboarding_step="goal",
    )

    step1 = await repo.save_profile(db_session, user.id, goal=Goal.STRENGTH)
    await db_session.commit()
    assert step1.goal == Goal.STRENGTH
    assert step1.level is None
    assert step1.reminder_time is None

    step2 = await repo.save_profile(
        db_session,
        user.id,
        level=FitnessLevel.INTERMEDIATE,
        age=28,
        weight_kg=74.5,
        height_cm=178.0,
        limitations_text="Mild right shoulder impingement",
        reminder_time=time(7, 30),
    )
    await db_session.commit()

    fetched = await repo.get_profile_by_user_id(db_session, user.id)
    assert fetched is not None
    assert fetched.goal == Goal.STRENGTH
    assert fetched.level == FitnessLevel.INTERMEDIATE
    assert fetched.age == 28
    assert fetched.weight_kg == 74.5
    assert fetched.height_cm == 178.0
    assert fetched.limitations_text == "Mild right shoulder impingement"
    assert fetched.reminder_time == time(7, 30)
    assert step2.user_id == user.id


async def test_equipment_and_availability_rules(db_session: AsyncSession) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=10002, timezone="UTC")
    user_id = user.id

    await repo.replace_user_equipment(
        db_session,
        user_id,
        [EquipmentItem.DUMBBELLS, EquipmentItem.BODYWEIGHT, EquipmentItem.DUMBBELLS],
    )
    equipment = await repo.list_user_equipment(db_session, user_id)
    assert {e.item for e in equipment} == {EquipmentItem.DUMBBELLS, EquipmentItem.BODYWEIGHT}

    rule = await repo.add_availability_rule(
        db_session,
        user_id=user_id,
        weekday=0,
        start_time=time(7, 0),
        end_time=time(8, 0),
        source=AvailabilitySource.ONBOARDING,
    )
    await db_session.commit()
    assert rule.id is not None

    with pytest.raises(IntegrityError):
        await repo.add_availability_rule(
            db_session,
            user_id=user_id,
            weekday=7,
            start_time=time(7, 0),
            end_time=time(8, 0),
            source=AvailabilitySource.ONBOARDING,
        )
    await db_session.rollback()

    with pytest.raises(IntegrityError):
        await repo.add_availability_rule(
            db_session,
            user_id=user_id,
            weekday=1,
            start_time=time(9, 0),
            end_time=time(8, 0),
            source=AvailabilitySource.USER_CHANGE,
        )
    await db_session.rollback()


async def test_save_and_supersede_plan_version(db_session: AsyncSession) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=10003, timezone="UTC")

    v1 = await repo.save_plan_version(
        db_session,
        user_id=user.id,
        version_number=1,
        week_start_date=date(2026, 12, 7),
        status=PlanStatus.ACTIVE,
        plan_json={"sessions": [{"day": "monday", "intensity": "moderate"}]},
        created_by_event="onboarding_completed",
    )
    v2 = await repo.save_plan_version(
        db_session,
        user_id=user.id,
        version_number=2,
        week_start_date=date(2026, 12, 7),
        status=PlanStatus.PENDING_APPROVAL,
        plan_json={"sessions": [{"day": "tuesday", "intensity": "light"}]},
        created_by_event="missed_workout",
    )
    await db_session.commit()

    old_plan, new_plan = await repo.supersede_plan_version(db_session, v1.id, v2.id)
    await db_session.commit()

    assert old_plan.status == PlanStatus.SUPERSEDED
    assert new_plan is not None
    assert new_plan.status == PlanStatus.ACTIVE

    active = await repo.get_active_plan_version(db_session, user.id)
    assert active is not None
    assert active.id == v2.id

    change = await repo.create_change_log(
        db_session,
        user_id=user.id,
        from_version_id=v1.id,
        to_version_id=v2.id,
        diff_json={"changes": [{"type": "session_moved"}]},
        explanation_json={"summary": "Moved Monday session to Tuesday"},
        user_decision=UserDecision.ACCEPTED,
    )
    await db_session.commit()
    assert change.from_version_id == v1.id
    assert change.to_version_id == v2.id


async def test_save_workout_log_with_exercises(db_session: AsyncSession) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=10004, timezone="UTC")
    plan = await repo.save_plan_version(
        db_session,
        user_id=user.id,
        version_number=1,
        week_start_date=date(2026, 12, 7),
        status=PlanStatus.ACTIVE,
        plan_json={"sessions": []},
    )

    log = await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 7),
        status=WorkoutStatus.DONE,
        rpe=8,
        notes="Felt strong on squats",
        exercises=[
            {"exercise_name": "Goblet Squat", "sets": 3, "reps": 10, "weight_kg": 20.0},
            {"exercise_name": "Push-Up", "sets": 3, "reps": 12},
        ],
    )
    await db_session.commit()

    logs = await repo.list_workout_logs(db_session, user.id)
    assert len(logs) == 1
    assert logs[0].id == log.id
    assert logs[0].rpe == 8

    exercises = await repo.list_exercise_logs_for_workout(db_session, log.id)
    assert len(exercises) == 2
    assert exercises[0].exercise_name == "Goblet Squat"
    assert exercises[0].weight_kg == 20.0
    assert exercises[1].weight_kg is None


async def test_save_recovery_checkin_and_event(db_session: AsyncSession) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=10005, timezone="UTC")

    checkin_default = await repo.save_recovery_checkin(
        db_session,
        user_id=user.id,
        checkin_date=date(2026, 12, 7),
        mood=Mood.GREAT,
        readiness_score=85,
        sleep_hours=7.5,
    )
    checkin_sore = await repo.save_recovery_checkin(
        db_session,
        user_id=user.id,
        checkin_date=date(2026, 12, 8),
        mood=Mood.TIRED_SORE,
        readiness_score=45,
        sleep_hours=5.5,
        soreness_json={"hamstrings": 4, "lower_back": 3},
    )
    await db_session.commit()

    assert checkin_default.soreness_json == {}
    assert checkin_sore.soreness_json == {"hamstrings": 4, "lower_back": 3}

    latest = await repo.get_latest_recovery_checkin(db_session, user.id)
    assert latest is not None
    assert latest.id == checkin_sore.id

    override = await repo.create_schedule_override(
        db_session,
        user_id=user.id,
        start_date=date(2026, 12, 10),
        end_date=date(2026, 12, 12),
        unavailable=True,
        note="Work travel",
    )
    event = await repo.create_event(
        db_session,
        user_id=user.id,
        event_type="schedule_override",
        payload_json={"override_id": override.id},
    )
    await db_session.commit()

    unprocessed = await repo.list_unprocessed_events(db_session, user.id)
    assert len(unprocessed) == 1
    assert unprocessed[0].id == event.id

    await repo.mark_event_processed(db_session, event.id)
    await db_session.commit()
    assert await repo.list_unprocessed_events(db_session, user.id) == []
