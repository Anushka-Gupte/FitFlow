"""Unit tests for Plan schemas and deterministic validator checks."""

from __future__ import annotations

from datetime import date, time

import pytest
from pydantic import ValidationError

from app.agents.schemas import (
    AvailabilitySlot,
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    ScheduleOverrideData,
    Session,
    WeeklyPlan,
)
from app.core.validator import compute_plan_volume, validate_plan

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
WEDNESDAY = date(2026, 12, 9)
THURSDAY = date(2026, 12, 10)
FRIDAY = date(2026, 12, 11)
SATURDAY = date(2026, 12, 12)
SUNDAY = date(2026, 12, 13)


def _ex(
    name: str = "Push-Up",
    muscle: MuscleGroup = MuscleGroup.CHEST,
    equipment: EquipmentType = EquipmentType.BODYWEIGHT,
    sets: int = 3,
    reps: int | None = 10,
    duration_sec: int | None = None,
    rest_sec: int = 60,
) -> ExerciseEntry:
    return ExerciseEntry(
        name=name,
        muscle_group=muscle,
        equipment_required=equipment,
        sets=sets,
        reps=reps,
        duration_sec=duration_sec,
        rest_sec=rest_sec,
    )


def _session(
    session_date: date,
    *,
    start_time: time = time(7, 0),
    duration_min: int = 45,
    focus: Focus = Focus.UPPER,
    intensity: Intensity = Intensity.MODERATE,
    muscle_groups: list[MuscleGroup] | None = None,
    exercises: list[ExerciseEntry] | None = None,
) -> Session:
    if focus == Focus.REST:
        return Session(
            date=session_date,
            start_time=start_time,
            duration_min=duration_min,
            focus=Focus.REST,
            intensity=Intensity.MOBILITY,
            muscle_groups=[],
            exercises=[],
        )
    return Session(
        date=session_date,
        start_time=start_time,
        duration_min=duration_min,
        focus=focus,
        intensity=intensity,
        muscle_groups=muscle_groups if muscle_groups is not None else [MuscleGroup.CHEST],
        exercises=exercises if exercises is not None else [_ex()],
    )


def _default_slots() -> list[AvailabilitySlot]:
    return [
        AvailabilitySlot(weekday=d, start_time=time(7, 0), end_time=time(8, 0))
        for d in range(7)
    ]


# ---------------------------------------------------------------------------
# Schema checks
# ---------------------------------------------------------------------------


def test_schema_exercise_requires_exactly_one_of_reps_or_duration() -> None:
    with pytest.raises(ValidationError):
        ExerciseEntry(
            name="Plank",
            muscle_group=MuscleGroup.CORE,
            equipment_required=EquipmentType.BODYWEIGHT,
            sets=3,
            reps=None,
            duration_sec=None,
            rest_sec=30,
        )
    with pytest.raises(ValidationError):
        ExerciseEntry(
            name="Plank",
            muscle_group=MuscleGroup.CORE,
            equipment_required=EquipmentType.BODYWEIGHT,
            sets=3,
            reps=10,
            duration_sec=60,
            rest_sec=30,
        )


def test_schema_rest_session_must_be_empty() -> None:
    with pytest.raises(ValidationError):
        Session(
            date=MONDAY,
            start_time=time(7, 0),
            duration_min=30,
            focus=Focus.REST,
            intensity=Intensity.MOBILITY,
            muscle_groups=[MuscleGroup.CORE],
            exercises=[],
        )


def test_schema_week_start_date_must_be_monday() -> None:
    with pytest.raises(ValidationError):
        WeeklyPlan(week_start_date=TUESDAY, sessions=[])


# ---------------------------------------------------------------------------
# Validator checks (passing and failing examples for every check)
# ---------------------------------------------------------------------------


def test_date_outside_week() -> None:
    valid_plan = WeeklyPlan(week_start_date=MONDAY, sessions=[_session(MONDAY)])
    assert (
        validate_plan(
            valid_plan,
            week_start_date=MONDAY,
            days_per_week=1,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.BODYWEIGHT],
        )
        == []
    )

    outside_plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_session(MONDAY), _session(date(2026, 12, 14))],
    )
    violations = validate_plan(
        outside_plan,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "DATE_OUTSIDE_WEEK" for v in violations)


def test_same_muscle_too_soon_calendar_day_rule_and_full_body_overlap() -> None:
    slots = [
        AvailabilitySlot(weekday=0, start_time=time(17, 0), end_time=time(19, 30)),
        AvailabilitySlot(weekday=1, start_time=time(17, 0), end_time=time(19, 30)),
        AvailabilitySlot(weekday=2, start_time=time(16, 30), end_time=time(19, 0)),
    ]

    # Mon 18:00 -> Wed 17:00 is 47 clock hours, but 2 calendar days (48h) -> MUST PASS.
    passing_plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(MONDAY, start_time=time(18, 0), intensity=Intensity.HIGH),
            _session(WEDNESDAY, start_time=time(17, 0), intensity=Intensity.MODERATE),
        ],
    )
    assert (
        validate_plan(
            passing_plan,
            week_start_date=MONDAY,
            days_per_week=2,
            session_length_min=45,
            slots=slots,
            equipment=[EquipmentType.BODYWEIGHT],
        )
        == []
    )

    # Mon -> Tue same muscle (chest) -> FAILS.
    failing_same = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(MONDAY, start_time=time(18, 0), intensity=Intensity.HIGH),
            _session(TUESDAY, start_time=time(18, 0), intensity=Intensity.MODERATE),
        ],
    )
    v_same = validate_plan(
        failing_same,
        week_start_date=MONDAY,
        days_per_week=2,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "SAME_MUSCLE_TOO_SOON" for v in v_same)

    # Mon full_body -> Tue quads -> FAILS because full_body overlaps every muscle group.
    failing_full_body = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(
                MONDAY,
                start_time=time(18, 0),
                focus=Focus.FULL_BODY,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.FULL_BODY],
                exercises=[_ex(name="Burpee", muscle=MuscleGroup.FULL_BODY)],
            ),
            _session(
                TUESDAY,
                start_time=time(18, 0),
                focus=Focus.LEGS,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[_ex(name="Air Squat", muscle=MuscleGroup.QUADS)],
            ),
        ],
    )
    v_fb = validate_plan(
        failing_full_body,
        week_start_date=MONDAY,
        days_per_week=2,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "SAME_MUSCLE_TOO_SOON" for v in v_fb)


def test_too_few_rest_days() -> None:
    # 7 non-rest days -> 0 rest days -> FAILS.
    all_seven = [
        _session(
            date(2026, 12, 7 + i),
            intensity=Intensity.LIGHT,
            muscle_groups=[MuscleGroup.CORE],
            exercises=[_ex(muscle=MuscleGroup.CORE)],
        )
        for i in range(7)
    ]
    v_fail = validate_plan(
        WeeklyPlan(week_start_date=MONDAY, sessions=all_seven),
        week_start_date=MONDAY,
        days_per_week=7,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "TOO_FEW_REST_DAYS" for v in v_fail)

    # 3 non-rest days -> 4 rest days -> PASSES.
    three_days = [
        _session(MONDAY, intensity=Intensity.LIGHT),
        _session(WEDNESDAY, intensity=Intensity.LIGHT),
        _session(FRIDAY, intensity=Intensity.LIGHT),
    ]
    v_pass = validate_plan(
        WeeklyPlan(week_start_date=MONDAY, sessions=three_days),
        week_start_date=MONDAY,
        days_per_week=3,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert not any(v.code == "TOO_FEW_REST_DAYS" for v in v_pass)


def test_too_many_consecutive_days() -> None:
    # 3 consecutive days -> PASSES.
    three_in_a_row = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(MONDAY, intensity=Intensity.LIGHT),
            _session(TUESDAY, intensity=Intensity.LIGHT),
            _session(WEDNESDAY, intensity=Intensity.LIGHT),
        ],
    )
    assert (
        validate_plan(
            three_in_a_row,
            week_start_date=MONDAY,
            days_per_week=3,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.BODYWEIGHT],
        )
        == []
    )

    # 4 consecutive days -> FAILS.
    four_in_a_row = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(MONDAY, intensity=Intensity.LIGHT),
            _session(TUESDAY, intensity=Intensity.LIGHT),
            _session(WEDNESDAY, intensity=Intensity.LIGHT),
            _session(THURSDAY, intensity=Intensity.LIGHT),
        ],
    )
    violations = validate_plan(
        four_in_a_row,
        week_start_date=MONDAY,
        days_per_week=4,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "TOO_MANY_CONSECUTIVE_DAYS" for v in violations)


def test_session_exceeds_slot_override_user_length_and_midnight() -> None:
    # Adjacent slots must NOT be merged.
    adjacent_slots = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(7, 30)),
        AvailabilitySlot(weekday=0, start_time=time(7, 30), end_time=time(8, 0)),
    ]
    v_slot = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(7, 0), duration_min=45)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=60,
        slots=adjacent_slots,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "SESSION_EXCEEDS_SLOT" and "remaining slot" in v.message for v in v_slot)

    # Exceeds override max_duration_min.
    v_override = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(7, 0), duration_min=40)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=60,
        slots=_default_slots(),
        overrides=[
            ScheduleOverrideData(start_date=MONDAY, end_date=MONDAY, max_duration_min=30)
        ],
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "SESSION_EXCEEDS_SLOT" and "override" in v.message for v in v_override)

    # Exceeds user session_length_min.
    v_user_len = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(7, 0), duration_min=45)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=30,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(
        v.code == "SESSION_EXCEEDS_SLOT" and "session_length_min" in v.message for v in v_user_len
    )

    # Runs past midnight.
    late_slot = [AvailabilitySlot(weekday=0, start_time=time(23, 30), end_time=time(23, 59))]
    v_midnight = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(23, 30), duration_min=45)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=60,
        slots=late_slot,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "SESSION_EXCEEDS_SLOT" and "midnight" in v.message for v in v_midnight)


def test_no_slot_outside_boundary_and_unavailable_override() -> None:
    slots = [AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0))]

    # Starting exactly at slot.end_time -> NO_SLOT.
    v_end = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(8, 0), duration_min=30)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "NO_SLOT" for v in v_end)

    # Date marked unavailable by override -> NO_SLOT.
    v_unavail = validate_plan(
        WeeklyPlan(
            week_start_date=MONDAY,
            sessions=[_session(MONDAY, start_time=time(7, 0), duration_min=30)],
        ),
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=slots,
        overrides=[ScheduleOverrideData(start_date=MONDAY, end_date=MONDAY, unavailable=True)],
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "NO_SLOT" for v in v_unavail)


def test_equipment_mismatch_and_gym_covers_dumbbells_and_bands() -> None:
    plan_with_db_and_bands = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(
                MONDAY,
                exercises=[
                    _ex(name="DB Row", equipment=EquipmentType.DUMBBELLS),
                    _ex(name="Band Pull-Apart", equipment=EquipmentType.BANDS),
                    _ex(name="Push-Up", equipment=EquipmentType.BODYWEIGHT),
                ],
            )
        ],
    )

    # Gym covers dumbbells, bands, and bodyweight -> PASSES.
    assert (
        validate_plan(
            plan_with_db_and_bands,
            week_start_date=MONDAY,
            days_per_week=1,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.GYM],
        )
        == []
    )

    # Dumbbells alone does NOT cover bands -> FAILS.
    violations = validate_plan(
        plan_with_db_and_bands,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.DUMBBELLS],
    )
    assert any(v.code == "EQUIPMENT_MISMATCH" for v in violations)


def test_volume_jump_and_per_muscle_volume_computation() -> None:
    # Previous week: 3*10 = 30 reps + 2*50/10 = 10 timed -> total 40.0
    prev_plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(
                MONDAY,
                exercises=[
                    _ex(name="Push-Up", muscle=MuscleGroup.CHEST, sets=3, reps=10),
                    _ex(
                        name="Plank",
                        muscle=MuscleGroup.CORE,
                        sets=2,
                        reps=None,
                        duration_sec=50,
                    ),
                ],
            )
        ],
    )
    prev_total, prev_by_muscle = compute_plan_volume(prev_plan)
    assert prev_total == 40.0
    assert prev_by_muscle == {MuscleGroup.CHEST: 30.0, MuscleGroup.CORE: 10.0}

    # +10% exact (44.0) -> PASSES.
    ok_plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_session(MONDAY, exercises=[_ex(sets=4, reps=11)])],
    )
    assert (
        validate_plan(
            ok_plan,
            week_start_date=MONDAY,
            days_per_week=1,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.BODYWEIGHT],
            previous_plan=prev_plan,
        )
        == []
    )

    # +12.5% (45.0) -> FAILS.
    jump_plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_session(MONDAY, exercises=[_ex(sets=3, reps=15)])],
    )
    violations = validate_plan(
        jump_plan,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
        previous_plan=prev_plan,
    )
    assert any(v.code == "VOLUME_JUMP" for v in violations)


def test_days_mismatch() -> None:
    plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[_session(MONDAY), _session(WEDNESDAY)],
    )
    assert (
        validate_plan(
            plan,
            week_start_date=MONDAY,
            days_per_week=2,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.BODYWEIGHT],
        )
        == []
    )
    violations = validate_plan(
        plan,
        week_start_date=MONDAY,
        days_per_week=3,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "DAYS_MISMATCH" for v in violations)


def test_intensity_above_cap() -> None:
    plan = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _session(MONDAY, intensity=Intensity.MODERATE),
            _session(TUESDAY, focus=Focus.REST),
        ],
    )
    # Default cap (high) -> PASSES.
    assert (
        validate_plan(
            plan,
            week_start_date=MONDAY,
            days_per_week=1,
            session_length_min=45,
            slots=_default_slots(),
            equipment=[EquipmentType.BODYWEIGHT],
            intensity_cap=None,
        )
        == []
    )
    # Cap = light -> FAILS on moderate session.
    violations = validate_plan(
        plan,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=_default_slots(),
        equipment=[EquipmentType.BODYWEIGHT],
        intensity_cap=Intensity.LIGHT,
    )
    assert any(v.code == "INTENSITY_ABOVE_CAP" for v in violations)
