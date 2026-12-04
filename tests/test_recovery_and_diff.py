"""Unit tests for Phase 5 recovery assessment, plan diff, classification, and validator checks."""

from __future__ import annotations

from datetime import date, time

import pytest

from app.agents.recovery_agent import (
    assess_recovery,
    build_recovery_windows,
    readiness_to_intensity_cap,
)
from app.agents.schemas import (
    AvailabilitySlot,
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.core.diff import classify_diff, diff_plans
from app.core.validator import validate_plan

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
WEDNESDAY = date(2026, 12, 9)
THURSDAY = date(2026, 12, 10)
FRIDAY = date(2026, 12, 11)
SATURDAY = date(2026, 12, 12)


def _ex(
    name: str = "Push-Up",
    muscle: MuscleGroup = MuscleGroup.CHEST,
    sets: int = 3,
    reps: int = 10,
    rest_sec: int = 60,
) -> ExerciseEntry:
    return ExerciseEntry(
        name=name,
        muscle_group=muscle,
        equipment_required=EquipmentType.BODYWEIGHT,
        sets=sets,
        reps=reps,
        rest_sec=rest_sec,
    )


def _sess(
    d: date,
    *,
    focus: Focus = Focus.UPPER,
    intensity: Intensity = Intensity.MODERATE,
    duration_min: int = 45,
    muscles: list[MuscleGroup] | None = None,
    exercises: list[ExerciseEntry] | None = None,
) -> Session:
    return Session(
        date=d,
        start_time=time(7, 0),
        duration_min=duration_min,
        focus=focus,
        intensity=intensity,
        muscle_groups=muscles if muscles is not None else [MuscleGroup.CHEST],
        exercises=exercises if exercises is not None else [_ex()],
    )


# ---------------------------------------------------------------------------
# 1. Recovery assessment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("readiness", "expected_cap"),
    [
        (100, Intensity.HIGH),
        (60, Intensity.HIGH),
        (59, Intensity.MODERATE),
        (40, Intensity.MODERATE),
        (39, Intensity.MOBILITY),
        (0, Intensity.MOBILITY),
    ],
)
def test_readiness_to_intensity_cap_boundaries(readiness: int, expected_cap: Intensity) -> None:
    assert readiness_to_intensity_cap(readiness) == expected_cap


def test_assess_recovery_avoid_threshold_and_two_day_window() -> None:
    assessment_low = assess_recovery(
        checkin_date=MONDAY,
        readiness_score=55,
        soreness_json={"quads": 2, "hamstrings": 1},
    )
    assert assessment_low.intensity_cap == Intensity.MODERATE
    assert assessment_low.muscle_groups_to_avoid == []

    assessment_high = assess_recovery(
        checkin_date=MONDAY,
        readiness_score=55,
        soreness_json={"quads": 3, "hamstrings": 2, "glutes": 4},
    )
    assert assessment_high.muscle_groups_to_avoid == [MuscleGroup.GLUTES, MuscleGroup.QUADS]

    caps, avoid_by_date = build_recovery_windows(assessment_high)
    assert caps == {MONDAY: Intensity.MODERATE}
    assert set(avoid_by_date.keys()) == {MONDAY, TUESDAY}
    assert avoid_by_date[MONDAY] == {MuscleGroup.QUADS, MuscleGroup.GLUTES}
    assert avoid_by_date[TUESDAY] == {MuscleGroup.QUADS, MuscleGroup.GLUTES}


# ---------------------------------------------------------------------------
# 2. Diff & Classification
# ---------------------------------------------------------------------------


def test_diff_empty_and_volume() -> None:
    plan = WeeklyPlan(week_start_date=MONDAY, sessions=[_sess(MONDAY)])
    diff = diff_plans(plan, plan)
    assert diff.changes == []
    assert diff.total_volume_before == 30.0
    assert diff.total_volume_after == 30.0
    assert classify_diff(diff) == "no_change"


def test_diff_session_moved_added_removed() -> None:
    old = WeeklyPlan(week_start_date=MONDAY, sessions=[_sess(MONDAY), _sess(WEDNESDAY)])
    moved = WeeklyPlan(week_start_date=MONDAY, sessions=[_sess(THURSDAY), _sess(WEDNESDAY)])
    d_move = diff_plans(old, moved)
    assert [c.type for c in d_move.changes] == ["session_moved"]
    assert d_move.changes[0].from_date == MONDAY
    assert d_move.changes[0].to_date == THURSDAY
    assert classify_diff(d_move) == "needs_confirmation"

    added = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(MONDAY),
            _sess(WEDNESDAY),
            _sess(FRIDAY, focus=Focus.LEGS, muscles=[MuscleGroup.QUADS]),
        ],
    )
    assert [c.type for c in diff_plans(old, added).changes] == ["session_added"]

    removed = WeeklyPlan(week_start_date=MONDAY, sessions=[_sess(MONDAY)])
    assert [c.type for c in diff_plans(old, removed).changes] == ["session_removed"]


def test_diff_intensity_swap_duration_workload_and_classification() -> None:
    old = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_sess(MONDAY, intensity=Intensity.HIGH, duration_min=45)],
    )

    # Intensity reduction -> auto_apply
    reduced = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_sess(MONDAY, intensity=Intensity.MODERATE, duration_min=45)],
    )
    d_red = diff_plans(old, reduced)
    assert [c.type for c in d_red.changes] == ["intensity_changed"]
    assert classify_diff(d_red) == "auto_apply"

    # Intensity increase -> needs_confirmation
    d_inc = diff_plans(reduced, old)
    assert [c.type for c in d_inc.changes] == ["intensity_changed"]
    assert classify_diff(d_inc) == "needs_confirmation"

    # Exercise swapped (same muscle group) -> auto_apply
    swapped = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(
                MONDAY,
                intensity=Intensity.HIGH,
                exercises=[_ex(name="Incline Push-Up", muscle=MuscleGroup.CHEST)],
            )
        ],
    )
    d_swap = diff_plans(old, swapped)
    assert [c.type for c in d_swap.changes] == ["exercise_swapped"]
    assert classify_diff(d_swap) == "auto_apply"

    # Duration changed -> needs_confirmation
    shorter = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_sess(MONDAY, intensity=Intensity.HIGH, duration_min=30)],
    )
    d_dur = diff_plans(old, shorter)
    assert [c.type for c in d_dur.changes] == ["duration_changed"]
    assert classify_diff(d_dur) == "needs_confirmation"

    # Workload changed -> needs_confirmation
    more_reps = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(MONDAY, intensity=Intensity.HIGH, exercises=[_ex(sets=4, reps=12)])
        ],
    )
    d_work = diff_plans(old, more_reps)
    assert [c.type for c in d_work.changes] == ["workload_changed"]
    assert d_work.total_volume_before == 30.0
    assert d_work.total_volume_after == 48.0
    assert classify_diff(d_work) == "needs_confirmation"


# ---------------------------------------------------------------------------
# 3. Validator Phase 5 additions
# ---------------------------------------------------------------------------


def test_validator_avoided_muscle_including_full_body_and_date_caps() -> None:
    slots = [
        AvailabilitySlot(weekday=d, start_time=time(7, 0), end_time=time(8, 0))
        for d in range(7)
    ]
    plan_fb = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(
                MONDAY,
                focus=Focus.FULL_BODY,
                intensity=Intensity.HIGH,
                muscles=[MuscleGroup.FULL_BODY],
                exercises=[_ex(name="Burpee", muscle=MuscleGroup.FULL_BODY)],
            )
        ],
    )
    violations = validate_plan(
        plan_fb,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
        date_intensity_caps={MONDAY: Intensity.MODERATE},
        avoid_by_date={MONDAY: {MuscleGroup.QUADS}},
    )
    codes = {v.code for v in violations}
    assert "INTENSITY_ABOVE_CAP" in codes
    assert "AVOIDED_MUSCLE_TRAINED" in codes


def test_validator_too_many_changes_and_frozen_date_exemption() -> None:
    slots = [
        AvailabilitySlot(weekday=d, start_time=time(7, 0), end_time=time(8, 0))
        for d in range(1, 7)  # Monday has NO slot (frozen date before Tuesday!)
    ]
    orig = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(MONDAY, intensity=Intensity.LIGHT),
            _sess(TUESDAY, intensity=Intensity.LIGHT),
            _sess(WEDNESDAY, intensity=Intensity.LIGHT),
            _sess(FRIDAY, intensity=Intensity.LIGHT),
            _sess(SATURDAY, intensity=Intensity.LIGHT),
        ],
    )
    # 4 dates changed on/after Tuesday -> TOO_MANY_CHANGES; Monday has no slot but is frozen!
    changed_four = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _sess(MONDAY, intensity=Intensity.LIGHT),
            _sess(TUESDAY, intensity=Intensity.MODERATE),
            _sess(WEDNESDAY, intensity=Intensity.MODERATE),
            _sess(FRIDAY, intensity=Intensity.MODERATE),
            _sess(SATURDAY, intensity=Intensity.MODERATE),
        ],
    )
    violations = validate_plan(
        changed_four,
        week_start_date=MONDAY,
        days_per_week=5,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
        first_changeable_date=TUESDAY,
        original_plan=orig,
    )
    codes = {v.code for v in violations}
    assert "TOO_MANY_CHANGES" in codes
    assert "NO_SLOT" not in codes
