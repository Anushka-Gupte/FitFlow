"""Unit and DB-window tests for deterministic readiness score computation."""

from __future__ import annotations

from datetime import date, time

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import (
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.core.readiness import clamp_score, compute_readiness
from app.db import repositories as repo
from app.db.models import PlanStatus, WorkoutStatus


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(-5, 0), (0, 0), (50, 50), (100, 100), (105, 100)],
)
def test_clamp_score_boundaries(raw: int, expected: int) -> None:
    assert clamp_score(raw) == expected


@pytest.mark.parametrize(
    ("mood", "expected_penalty"),
    [("great", 0), ("okay", 5), ("tired_sore", 15)],
)
def test_mood_penalties(mood: str, expected_penalty: int) -> None:
    score, breakdown = compute_readiness(mood=mood)
    assert breakdown["mood"] == expected_penalty
    assert score == 100 - expected_penalty


@pytest.mark.parametrize(
    ("soreness", "expected_penalty"),
    [
        (None, 0),
        ({}, 0),
        ({"quads": 1}, 0),
        ({"quads": 2}, 10),
        ({"quads": 3, "hamstrings": 2}, 20),
        ({"chest": 4}, 30),
        ({"back": 5, "core": 1}, 40),
    ],
)
def test_soreness_penalties(soreness: dict[str, int] | None, expected_penalty: int) -> None:
    score, breakdown = compute_readiness(mood="great", soreness_json=soreness)
    assert breakdown["soreness"] == expected_penalty
    assert score == 100 - expected_penalty


@pytest.mark.parametrize(
    ("sleep_hours", "expected_penalty"),
    [
        (None, 0),
        (4.5, 20),
        (4.99, 20),
        (5.0, 15),
        (5.5, 15),
        (6.0, 5),
        (6.5, 5),
        (7.0, 0),
        (8.5, 0),
    ],
)
def test_sleep_penalties(sleep_hours: float | None, expected_penalty: int) -> None:
    score, breakdown = compute_readiness(mood="great", sleep_hours=sleep_hours)
    assert breakdown["sleep"] == expected_penalty
    assert score == 100 - expected_penalty


@pytest.mark.parametrize(
    ("missed_count", "expected_penalty"),
    [(0, 0), (1, 5), (2, 10), (3, 15), (4, 15), (10, 15)],
)
def test_missed_penalties_and_cap(missed_count: int, expected_penalty: int) -> None:
    score, breakdown = compute_readiness(mood="great", missed_count=missed_count)
    assert breakdown["missed"] == expected_penalty
    assert score == 100 - expected_penalty


def test_combined_penalties_and_validation_errors() -> None:
    # 100 - 40 (soreness 5) - 15 (tired_sore) - 20 (sleep 4.5) - 15 (missed cap) = 10
    score, breakdown = compute_readiness(
        mood="tired_sore",
        soreness_json={"quads": 5},
        sleep_hours=4.5,
        missed_count=5,
    )
    assert breakdown == {"soreness": 40, "mood": 15, "sleep": 20, "missed": 15}
    assert score == 10

    with pytest.raises(ValueError):
        compute_readiness(mood="exhausted")
    with pytest.raises(ValueError):
        compute_readiness(mood="great", soreness_json={"quads": 0})
    with pytest.raises(ValueError):
        compute_readiness(mood="great", soreness_json={"quads": 6})
    with pytest.raises(ValueError):
        compute_readiness(mood="great", sleep_hours=-1.0)
    with pytest.raises(ValueError):
        compute_readiness(mood="great", sleep_hours=25.0)
    with pytest.raises(ValueError):
        compute_readiness(mood="great", missed_count=-1)


async def test_missed_lookback_window_edges_and_skipped_counted(
    db_session: AsyncSession,
) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=70001, timezone="UTC")
    plan = await repo.save_plan_version(
        db_session,
        user_id=user.id,
        version_number=1,
        week_start_date=date(2026, 12, 7),
        status=PlanStatus.ACTIVE,
        plan_json=WeeklyPlan(
            week_start_date=date(2026, 12, 7),
            sessions=[
                Session(
                    date=date(2026, 12, 7),
                    start_time=time(7, 0),
                    duration_min=45,
                    focus=Focus.UPPER,
                    intensity=Intensity.MODERATE,
                    muscle_groups=[MuscleGroup.CHEST],
                    exercises=[
                        ExerciseEntry(
                            name="Push-Up",
                            muscle_group=MuscleGroup.CHEST,
                            equipment_required=EquipmentType.BODYWEIGHT,
                            sets=3,
                            reps=10,
                            rest_sec=60,
                        )
                    ],
                )
            ],
        ).model_dump(mode="json"),
    )

    checkin_date = date(2026, 12, 15)
    # Outside window (8 days before: Dec 7) -> NOT counted
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 7),
        status=WorkoutStatus.MISSED,
    )
    # Exact left edge (7 days before: Dec 8) -> COUNTED
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 8),
        status=WorkoutStatus.MISSED,
    )
    # Inside window (Dec 10, skipped) -> COUNTED
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 10),
        status=WorkoutStatus.SKIPPED,
    )
    # Inside window (Dec 12, done) -> NOT counted
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 12),
        status=WorkoutStatus.DONE,
    )
    # Check-in date itself (Dec 15, missed) -> NOT counted (strictly before checkin_date)
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=date(2026, 12, 15),
        status=WorkoutStatus.MISSED,
    )
    await db_session.commit()

    count = await repo.count_missed_workouts_in_window(db_session, user.id, checkin_date)
    assert count == 2
