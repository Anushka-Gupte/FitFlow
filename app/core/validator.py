"""Deterministic workout plan validator (pure functions, no database imports)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date, time, timedelta
from typing import Final

from app.agents.schemas import (
    AvailabilitySlot,
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    ScheduleOverrideData,
    Session,
    Violation,
    WeeklyPlan,
)
from app.core.rules import (
    MAX_CHANGED_DATES,
    MAX_TRAINING_DAYS_IN_A_ROW,
    MAX_WEEKLY_VOLUME_INCREASE_PCT,
    MIN_REST_DAYS_PER_WEEK,
    MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD,
    SESSION_MAY_EXCEED_SLOT,
)

HARD_INTENSITIES: Final[frozenset[Intensity]] = frozenset(
    {Intensity.MODERATE, Intensity.HIGH}
)

INTENSITY_ORDER: Final[dict[Intensity, int]] = {
    Intensity.MOBILITY: 0,
    Intensity.LIGHT: 1,
    Intensity.MODERATE: 2,
    Intensity.HIGH: 3,
}


def compute_exercise_volume(exercise: ExerciseEntry) -> float:
    """Compute volume for a single exercise per Section E."""
    if exercise.reps is not None:
        return float(exercise.sets * exercise.reps)
    assert exercise.duration_sec is not None
    return float(exercise.sets * exercise.duration_sec) / 10.0


def compute_plan_volume(plan: WeeklyPlan) -> tuple[float, dict[MuscleGroup, float]]:
    """Return (total_volume, per_muscle_group_volume) for a weekly plan."""
    total = 0.0
    per_group: dict[MuscleGroup, float] = {}
    for session in plan.sessions:
        for exercise in session.exercises:
            vol = compute_exercise_volume(exercise)
            total += vol
            per_group[exercise.muscle_group] = per_group.get(exercise.muscle_group, 0.0) + vol
    return total, per_group


def _time_to_minutes(t: time) -> int:
    return t.hour * 60 + t.minute


def _session_muscle_groups(session: Session) -> set[MuscleGroup]:
    return set(session.muscle_groups) | {ex.muscle_group for ex in session.exercises}


def _overlapping_muscles(
    muscles_a: set[MuscleGroup], muscles_b: set[MuscleGroup]
) -> set[MuscleGroup]:
    if not muscles_a or not muscles_b:
        return set()
    if MuscleGroup.FULL_BODY in muscles_a or MuscleGroup.FULL_BODY in muscles_b:
        return {MuscleGroup.FULL_BODY}
    return muscles_a & muscles_b


def _allowed_equipment_set(user_equipment: Collection[EquipmentType]) -> set[EquipmentType]:
    allowed: set[EquipmentType] = {EquipmentType.BODYWEIGHT}
    for item in user_equipment:
        allowed.add(item)
        if item == EquipmentType.GYM:
            allowed.add(EquipmentType.DUMBBELLS)
            allowed.add(EquipmentType.BANDS)
    return allowed


def _check_dates_within_week(plan: WeeklyPlan, week_start_date: date) -> list[Violation]:
    week_end_date = week_start_date + timedelta(days=6)
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.date < week_start_date or session.date > week_end_date:
            violations.append(
                Violation(
                    code="DATE_OUTSIDE_WEEK",
                    message=(
                        f"Session date {session.date.isoformat()} is outside the week "
                        f"{week_start_date.isoformat()} to {week_end_date.isoformat()}."
                    ),
                    session_date=session.date,
                )
            )
    return violations


def _check_two_sessions_same_day(plan: WeeklyPlan) -> list[Violation]:
    counts: dict[date, int] = {}
    for session in plan.sessions:
        counts[session.date] = counts.get(session.date, 0) + 1
    violations: list[Violation] = []
    for session_date, count in sorted(counts.items()):
        if count > 1:
            violations.append(
                Violation(
                    code="TWO_SESSIONS_SAME_DAY",
                    message=(
                        f"Found {count} sessions on {session_date.isoformat()}; "
                        "at most one session per date is allowed."
                    ),
                    session_date=session_date,
                )
            )
    return violations


def _check_same_muscle_too_soon(
    plan: WeeklyPlan,
    *,
    previous_week_sessions: Sequence[Session] | None = None,
) -> list[Violation]:
    current_hard = [
        s
        for s in plan.sessions
        if s.focus != Focus.REST and s.intensity in HARD_INTENSITIES
    ]
    prev_hard = [
        s
        for s in (previous_week_sessions or ())
        if s.focus != Focus.REST and s.intensity in HARD_INTENSITIES
    ]
    hard_sessions = sorted(
        [*prev_hard, *current_hard],
        key=lambda s: (s.date, s.start_time),
    )
    prev_dates = {s.date for s in prev_hard}
    violations: list[Violation] = []
    for idx, earlier in enumerate(hard_sessions):
        earlier_muscles = _session_muscle_groups(earlier)
        for later in hard_sessions[idx + 1 :]:
            # Skip pairs where both sessions are from the previous week
            if earlier.date in prev_dates and later.date in prev_dates:
                continue
            hours_apart = (later.date - earlier.date).days * 24
            if hours_apart >= MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD:
                break
            later_muscles = _session_muscle_groups(later)
            overlap = _overlapping_muscles(earlier_muscles, later_muscles)
            if overlap:
                names = ", ".join(sorted(m.value for m in overlap))
                violations.append(
                    Violation(
                        code="SAME_MUSCLE_TOO_SOON",
                        message=(
                            f"Hard sessions on {earlier.date.isoformat()} and "
                            f"{later.date.isoformat()} share muscle group(s) ({names}) "
                            f"with {hours_apart}h (< {MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD}h) "
                            "between calendar days."
                        ),
                        session_date=later.date,
                    )
                )
    return violations


def _check_rest_days_consecutive_and_count(
    plan: WeeklyPlan,
    *,
    week_start_date: date,
    days_per_week: int,
    previous_week_sessions: Sequence[Session] | None = None,
) -> list[Violation]:
    week_end_date = week_start_date + timedelta(days=6)
    training_dates = sorted(
        {
            s.date
            for s in plan.sessions
            if s.focus != Focus.REST and week_start_date <= s.date <= week_end_date
        }
    )
    violations: list[Violation] = []

    if len(training_dates) != days_per_week:
        violations.append(
            Violation(
                code="DAYS_MISMATCH",
                message=(
                    f"Plan has {len(training_dates)} training day(s), "
                    f"expected {days_per_week}."
                ),
                session_date=None,
            )
        )

    rest_days = 7 - len(training_dates)
    if rest_days < MIN_REST_DAYS_PER_WEEK:
        violations.append(
            Violation(
                code="TOO_FEW_REST_DAYS",
                message=(
                    f"Plan has {rest_days} rest day(s); at least "
                    f"{MIN_REST_DAYS_PER_WEEK} rest day(s) per week required."
                ),
                session_date=None,
            )
        )

    boundary_dates: list[date] = []
    if previous_week_sessions:
        prev_training = {
            s.date
            for s in previous_week_sessions
            if s.focus != Focus.REST and s.date < week_start_date
        }
        curr_check = week_start_date - timedelta(days=1)
        while curr_check in prev_training:
            boundary_dates.append(curr_check)
            curr_check -= timedelta(days=1)
        boundary_dates.reverse()

    combined_dates = [*boundary_dates, *training_dates]
    if combined_dates:
        run_len = 1
        for prev_d, curr_d in zip(combined_dates, combined_dates[1:], strict=False):
            if (curr_d - prev_d).days == 1:
                run_len += 1
                if curr_d >= week_start_date and run_len > MAX_TRAINING_DAYS_IN_A_ROW:
                    violations.append(
                        Violation(
                            code="TOO_MANY_CONSECUTIVE_DAYS",
                            message=(
                                f"{run_len} consecutive training days ending "
                                f"{curr_d.isoformat()} exceeds maximum of "
                                f"{MAX_TRAINING_DAYS_IN_A_ROW}."
                            ),
                            session_date=curr_d,
                        )
                    )
            else:
                run_len = 1

    return violations


def _check_slots_and_durations(
    plan: WeeklyPlan,
    *,
    session_length_min: int,
    slots: Sequence[AvailabilitySlot],
    overrides: Sequence[ScheduleOverrideData],
    first_changeable_date: date | None = None,
) -> list[Violation]:
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.focus == Focus.REST:
            continue
        if first_changeable_date is not None and session.date < first_changeable_date:
            continue

        active_overrides = [
            ov for ov in overrides if ov.start_date <= session.date <= ov.end_date
        ]
        if any(ov.unavailable for ov in active_overrides):
            violations.append(
                Violation(
                    code="NO_SLOT",
                    message=(
                        f"Session on {session.date.isoformat()} falls on a date marked "
                        "unavailable by a schedule override."
                    ),
                    session_date=session.date,
                )
            )
            continue

        weekday = session.date.weekday()
        matching_slots = [
            slot
            for slot in slots
            if slot.weekday == weekday and slot.start_time <= session.start_time < slot.end_time
        ]
        if not matching_slots:
            violations.append(
                Violation(
                    code="NO_SLOT",
                    message=(
                        f"Session on {session.date.isoformat()} at "
                        f"{session.start_time.strftime('%H:%M')} does not start inside "
                        "any availability slot."
                    ),
                    session_date=session.date,
                )
            )
            continue

        start_min = _time_to_minutes(session.start_time)
        if start_min + session.duration_min > 24 * 60:
            violations.append(
                Violation(
                    code="SESSION_EXCEEDS_SLOT",
                    message=(
                        f"Session on {session.date.isoformat()} ({session.duration_min} min) "
                        "runs past midnight."
                    ),
                    session_date=session.date,
                )
            )
            continue

        override_caps = [
            ov.max_duration_min for ov in active_overrides if ov.max_duration_min is not None
        ]
        override_limit = min(override_caps) if override_caps else None

        best_slot: AvailabilitySlot | None = None
        best_remaining = -1
        fits_any_slot = False
        for slot in matching_slots:
            remaining = _time_to_minutes(slot.end_time) - start_min
            limits = [remaining, session_length_min]
            if override_limit is not None:
                limits.append(override_limit)
            allowed = min(limits)
            if SESSION_MAY_EXCEED_SLOT or session.duration_min <= allowed:
                fits_any_slot = True
                break
            if remaining > best_remaining:
                best_remaining = remaining
                best_slot = slot

        if not fits_any_slot and best_slot is not None:
            hit_limits: list[str] = []
            if session.duration_min > best_remaining:
                hit_limits.append(f"remaining slot time ({best_remaining} min)")
            if override_limit is not None and session.duration_min > override_limit:
                hit_limits.append(f"override max_duration_min ({override_limit} min)")
            if session.duration_min > session_length_min:
                hit_limits.append(f"user session_length_min ({session_length_min} min)")
            violations.append(
                Violation(
                    code="SESSION_EXCEEDS_SLOT",
                    message=(
                        f"Session on {session.date.isoformat()} ({session.duration_min} min) "
                        f"exceeds allowed duration: {', '.join(hit_limits)}."
                    ),
                    session_date=session.date,
                )
            )

    return violations


def _check_equipment(
    plan: WeeklyPlan,
    *,
    equipment: Collection[EquipmentType],
    first_changeable_date: date | None = None,
) -> list[Violation]:
    allowed = _allowed_equipment_set(equipment)
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.focus == Focus.REST:
            continue
        if first_changeable_date is not None and session.date < first_changeable_date:
            continue
        for exercise in session.exercises:
            if exercise.equipment_required not in allowed:
                violations.append(
                    Violation(
                        code="EQUIPMENT_MISMATCH",
                        message=(
                            f"Exercise '{exercise.name}' on {session.date.isoformat()} "
                            f"requires '{exercise.equipment_required.value}', which the "
                            "user does not have."
                        ),
                        session_date=session.date,
                    )
                )
    return violations


def _check_volume_jump(
    plan: WeeklyPlan,
    *,
    previous_plan: WeeklyPlan | None,
    max_volume_increase_pct: int | float | None = None,
) -> list[Violation]:
    if previous_plan is None:
        return []
    prev_total, _ = compute_plan_volume(previous_plan)
    if prev_total <= 0:
        return []
    cap_pct = (
        MAX_WEEKLY_VOLUME_INCREASE_PCT
        if max_volume_increase_pct is None
        else max_volume_increase_pct
    )
    new_total, _ = compute_plan_volume(plan)
    max_allowed = prev_total * (1.0 + cap_pct / 100.0)
    if new_total > max_allowed + 1e-9:
        pct = ((new_total - prev_total) / prev_total) * 100.0
        return [
            Violation(
                code="VOLUME_JUMP",
                message=(
                    f"Weekly volume increased by {pct:.1f}% ({prev_total:.1f} -> "
                    f"{new_total:.1f}), exceeding the {cap_pct}% limit."
                ),
                session_date=None,
            )
        ]
    return []


def _check_intensity_cap(
    plan: WeeklyPlan,
    *,
    intensity_cap: Intensity | None,
    date_intensity_caps: Mapping[date, Intensity] | None = None,
) -> list[Violation]:
    default_cap = intensity_cap if intensity_cap is not None else Intensity.HIGH
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.focus == Focus.REST:
            continue
        effective_cap = (
            date_intensity_caps.get(session.date, default_cap)
            if date_intensity_caps is not None
            else default_cap
        )
        if INTENSITY_ORDER[session.intensity] > INTENSITY_ORDER[effective_cap]:
            violations.append(
                Violation(
                    code="INTENSITY_ABOVE_CAP",
                    message=(
                        f"Session on {session.date.isoformat()} has intensity "
                        f"'{session.intensity.value}', above cap '{effective_cap.value}'."
                    ),
                    session_date=session.date,
                )
            )
    return violations


def _check_avoided_muscles(
    plan: WeeklyPlan,
    *,
    avoid_by_date: Mapping[date, Collection[MuscleGroup]] | None,
) -> list[Violation]:
    if not avoid_by_date:
        return []
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.focus == Focus.REST:
            continue
        avoid_set = avoid_by_date.get(session.date)
        if not avoid_set:
            continue
        overlap = _overlapping_muscles(_session_muscle_groups(session), set(avoid_set))
        if overlap:
            names = ", ".join(sorted(m.value for m in overlap))
            violations.append(
                Violation(
                    code="AVOIDED_MUSCLE_TRAINED",
                    message=(
                        f"Session on {session.date.isoformat()} trains avoided "
                        f"muscle group(s): {names}."
                    ),
                    session_date=session.date,
                )
            )
    return violations


def _check_restricted_exercises(
    plan: WeeklyPlan,
    *,
    restricted_exercise_terms: Collection[str] | None,
    first_changeable_date: date | None = None,
) -> list[Violation]:
    if not restricted_exercise_terms:
        return []
    lowered_terms = [t.strip().lower() for t in restricted_exercise_terms if t.strip()]
    if not lowered_terms:
        return []
    violations: list[Violation] = []
    for session in plan.sessions:
        if session.focus == Focus.REST:
            continue
        if first_changeable_date is not None and session.date < first_changeable_date:
            continue
        for exercise in session.exercises:
            ex_lower = exercise.name.lower()
            matched = [term for term in lowered_terms if term in ex_lower]
            if matched:
                violations.append(
                    Violation(
                        code="RESTRICTED_EXERCISE",
                        message=(
                            f"Exercise '{exercise.name}' on {session.date.isoformat()} "
                            f"matches restricted term(s): {', '.join(matched)}."
                        ),
                        session_date=session.date,
                    )
                )
    return violations


def _check_too_many_changes(
    plan: WeeklyPlan,
    *,
    original_plan: WeeklyPlan | None,
    first_changeable_date: date | None,
    dropped_dates: Collection[date] | None = None,
) -> list[Violation]:
    if original_plan is None:
        return []
    dropped = set(dropped_dates or ())
    orig_by_date = {
        s.date: s.model_dump(mode="json")
        for s in original_plan.sessions
        if s.focus != Focus.REST
    }
    new_by_date = {
        s.date: s.model_dump(mode="json")
        for s in plan.sessions
        if s.focus != Focus.REST
    }
    all_dates = set(orig_by_date) | set(new_by_date)
    changed_dates: list[date] = []
    for d in sorted(all_dates):
        if first_changeable_date is not None and d < first_changeable_date:
            continue
        if d in dropped and d not in new_by_date:
            continue
        if orig_by_date.get(d) != new_by_date.get(d):
            changed_dates.append(d)

    if len(changed_dates) > MAX_CHANGED_DATES:
        return [
            Violation(
                code="TOO_MANY_CHANGES",
                message=(
                    f"Plan changed {len(changed_dates)} dates on or after "
                    f"{first_changeable_date or plan.week_start_date}, "
                    f"exceeding maximum of {MAX_CHANGED_DATES}."
                ),
                session_date=None,
            )
        ]
    return []


def validate_plan(
    plan: WeeklyPlan,
    *,
    week_start_date: date,
    days_per_week: int,
    session_length_min: int,
    slots: Sequence[AvailabilitySlot],
    overrides: Sequence[ScheduleOverrideData] = (),
    equipment: Collection[EquipmentType],
    intensity_cap: Intensity | None = None,
    previous_plan: WeeklyPlan | None = None,
    date_intensity_caps: Mapping[date, Intensity] | None = None,
    avoid_by_date: Mapping[date, Collection[MuscleGroup]] | None = None,
    first_changeable_date: date | None = None,
    original_plan: WeeklyPlan | None = None,
    dropped_dates: Collection[date] | None = None,
    restricted_exercise_terms: Collection[str] | None = None,
    enforce_max_changes: bool = True,
    max_volume_increase_pct: int | float | None = None,
    previous_week_sessions: Sequence[Session] | None = None,
) -> list[Violation]:
    """Validate a WeeklyPlan deterministically and return all rule violations."""
    if week_start_date.weekday() != 0:
        raise ValueError("week_start_date must be a Monday (weekday 0)")

    violations: list[Violation] = []
    violations.extend(_check_dates_within_week(plan, week_start_date))
    violations.extend(_check_two_sessions_same_day(plan))
    violations.extend(
        _check_same_muscle_too_soon(
            plan, previous_week_sessions=previous_week_sessions
        )
    )
    violations.extend(
        _check_rest_days_consecutive_and_count(
            plan,
            week_start_date=week_start_date,
            days_per_week=days_per_week,
            previous_week_sessions=previous_week_sessions,
        )
    )
    violations.extend(
        _check_slots_and_durations(
            plan,
            session_length_min=session_length_min,
            slots=slots,
            overrides=overrides,
            first_changeable_date=first_changeable_date,
        )
    )
    violations.extend(
        _check_equipment(
            plan,
            equipment=equipment,
            first_changeable_date=first_changeable_date,
        )
    )
    violations.extend(
        _check_volume_jump(
            plan,
            previous_plan=previous_plan,
            max_volume_increase_pct=max_volume_increase_pct,
        )
    )
    violations.extend(
        _check_intensity_cap(
            plan,
            intensity_cap=intensity_cap,
            date_intensity_caps=date_intensity_caps,
        )
    )
    violations.extend(_check_avoided_muscles(plan, avoid_by_date=avoid_by_date))
    violations.extend(
        _check_restricted_exercises(
            plan,
            restricted_exercise_terms=restricted_exercise_terms,
            first_changeable_date=first_changeable_date,
        )
    )
    if enforce_max_changes:
        violations.extend(
            _check_too_many_changes(
                plan,
                original_plan=original_plan,
                first_changeable_date=first_changeable_date,
                dropped_dates=dropped_dates,
            )
        )
    return violations
