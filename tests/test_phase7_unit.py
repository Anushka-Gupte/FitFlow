"""Phase 7 pure unit tests: Explainer verification, fallback, weekly stats, and validator."""

from __future__ import annotations

from datetime import date, time
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.explainer_agent import (
    build_explainer_facts,
    build_template_fallback,
    derive_constraint_ids,
    format_diff_lines,
    generate_explanation,
    verify_explanation,
)
from app.agents.schemas import (
    AvailabilitySlot,
    EquipmentType,
    ExerciseEntry,
    Explanation,
    Focus,
    Intensity,
    MuscleGroup,
    PlanChange,
    PlanDiff,
    Session,
    WeeklyPlan,
)
from app.bot import messages
from app.core.validator import validate_plan
from app.db.models import WorkoutStatus
from app.orchestrator.graph import compute_weekly_stats


class FakeGroqSequence:
    """Fake AsyncGroq returning a sequence of JSON strings or raising exceptions."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs["messages"])
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=nxt))]
        )


def _sample_facts() -> dict[str, Any]:
    diff = PlanDiff(
        changes=[
            PlanChange(
                type="intensity_changed",
                date=date(2026, 5, 19),
                old_value="high",
                new_value="moderate",
                details="Changed intensity on 2026-05-19 from high to moderate",
            )
        ],
        total_volume_before=100.0,
        total_volume_after=90.0,
        changed_dates=[date(2026, 5, 19)],
    )
    cids = derive_constraint_ids(
        has_readiness_cap=True,
        has_avoid_muscles=True,
        violation_codes=["INTENSITY_ABOVE_CAP"],
    )
    return build_explainer_facts(
        trigger="low_readiness",
        week_start_date=date(2026, 5, 18),
        diff=diff,
        constraint_ids=cids,
        readiness_score=55,
        intensity_cap="moderate",
        avoided_muscles=["quads"],
    )


def _make_session(
    d: date,
    *,
    focus: Focus = Focus.UPPER,
    intensity: Intensity = Intensity.MODERATE,
    muscles: list[MuscleGroup] | None = None,
    sets: int = 3,
    reps: int = 10,
    ex_name: str = "Push-ups",
) -> Session:
    return Session(
        date=d,
        start_time=time(8, 0),
        duration_min=45,
        focus=focus,
        intensity=intensity,
        muscle_groups=muscles if muscles is not None else [MuscleGroup.CHEST],
        exercises=[
            ExerciseEntry(
                name=ex_name,
                muscle_group=(muscles[0] if muscles else MuscleGroup.CHEST),
                equipment_required=EquipmentType.BODYWEIGHT,
                sets=sets,
                reps=reps,
                rest_sec=60,
            )
        ],
    )


# ---------------------------------------------------------------------------
# 1. verify_explanation
# ---------------------------------------------------------------------------


def test_verify_explanation_valid_passes() -> None:
    facts = _sample_facts()
    expl = Explanation(
        summary="Lowered Tuesday intensity to moderate for recovery.",
        why=[
            "Your readiness score was 55.",
            "Avoided stressing quads while recovering.",
        ],
        impact="Weekly volume shifted from 100 to 90.",
    )
    assert verify_explanation(expl, facts) == []


def test_verify_explanation_rejects_length_and_count_limits() -> None:
    facts = _sample_facts()
    expl = Explanation(
        summary="x" * 201,
        why=["a", "b", "c", "d"],
        impact="y" * 201,
    )
    problems = verify_explanation(expl, facts)
    assert any("summary exceeds" in p for p in problems)
    assert any("maximum is 3" in p for p in problems)
    assert any("impact exceeds" in p for p in problems)

    expl_empty_why = Explanation(
        summary="Adjusted Tuesday.",
        why=[],
        impact="Volume adjusted.",
    )
    assert any("at least 1 item" in p for p in verify_explanation(expl_empty_why, facts))

    expl_long_why = Explanation(
        summary="Adjusted Tuesday.",
        why=["z" * 161],
        impact="Volume adjusted.",
    )
    assert any("why item 1 exceeds" in p for p in verify_explanation(expl_long_why, facts))


def test_verify_explanation_rejects_banned_medical_words() -> None:
    facts = _sample_facts()
    expl = Explanation(
        summary="This adjustment helps treat your soreness.",
        why=["It will help your recovery and diagnosis."],
        impact="Safe plan.",
    )
    problems = verify_explanation(expl, facts)
    assert any("treat" in p for p in problems)
    assert any("diagnosis" in p for p in problems)


def test_verify_explanation_rejects_ungrounded_facts() -> None:
    facts = _sample_facts()
    expl = Explanation(
        summary="Moved Friday session on 2026-05-22 (Jun 3).",
        why=[
            "Your readiness was 42 so we protected hamstrings.",
            "Removed deadlifts from the plan.",
        ],
        impact="Kept volume balanced.",
    )
    problems = verify_explanation(expl, facts)
    assert any("friday" in p.lower() for p in problems)
    assert any("2026-05-22" in p for p in problems)
    assert any("jun 3" in p.lower() for p in problems)
    assert any("42" in p for p in problems)
    assert any("hamstrings" in p.lower() for p in problems)
    assert any("deadlifts" in p.lower() for p in problems)


# ---------------------------------------------------------------------------
# 2. generate_explanation retry & template fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_explanation_retries_once_then_succeeds() -> None:
    facts = _sample_facts()
    bad_json = Explanation(
        summary="Lowered Friday intensity to moderate.",  # Friday not in facts
        why=["Readiness was 55."],
        impact="Volume 100 to 90.",
    ).model_dump_json()
    good_json = Explanation(
        summary="Lowered Tuesday intensity to moderate.",
        why=["Readiness was 55."],
        impact="Volume 100 to 90.",
    ).model_dump_json()

    fake = FakeGroqSequence([bad_json, good_json])
    result = await generate_explanation(
        facts=facts,
        changes_lines=["Changed Tue May 19 intensity from high to moderate."],
        constraint_ids=["muscle_recovery_48h", "readiness_cap"],
        fallback_summary="Fallback summary.",
        fallback_why=["Fallback why."],
        fallback_impact="Fallback impact.",
        client=fake,  # type: ignore[arg-type]
        model="fake-model",
    )
    assert result["source"] == "llm"
    assert result["summary"] == "Lowered Tuesday intensity to moderate."
    assert result["changes"] == ["Changed Tue May 19 intensity from high to moderate."]
    assert result["constraints"] == ["muscle_recovery_48h", "readiness_cap"]
    assert len(fake.calls) == 2
    assert "verification_errors" in fake.calls[1][-1]["content"]


@pytest.mark.asyncio
async def test_generate_explanation_falls_back_after_two_failures() -> None:
    facts = _sample_facts()
    bad_json = Explanation(
        summary="We diagnose your knee issue on Friday.",
        why=["Score was 12."],
        impact="No change.",
    ).model_dump_json()

    fake = FakeGroqSequence([bad_json, bad_json])
    result = await generate_explanation(
        facts=facts,
        changes_lines=["Changed Tue May 19 intensity from high to moderate."],
        constraint_ids=["muscle_recovery_48h"],
        fallback_summary="Fallback summary.",
        fallback_why=["Fallback why."],
        fallback_impact="Fallback impact.",
        client=fake,  # type: ignore[arg-type]
        model="fake-model",
    )
    assert result["source"] == "template"
    assert result["summary"] == "Fallback summary."
    assert result["why"] == ["Fallback why."]
    assert result["impact"] == "Fallback impact."
    assert result["changes"] == ["Changed Tue May 19 intensity from high to moderate."]
    assert len(fake.calls) == 2


@pytest.mark.asyncio
async def test_generate_explanation_falls_back_on_llm_call_error() -> None:
    facts = _sample_facts()
    fake = FakeGroqSequence([TimeoutError("boom")])
    result = await generate_explanation(
        facts=facts,
        changes_lines=["Adjusted session."],
        constraint_ids=["muscle_recovery_48h"],
        fallback_summary="Template summary.",
        fallback_why=["Template why."],
        fallback_impact="Template impact.",
        client=fake,  # type: ignore[arg-type]
        model="fake-model",
    )
    assert result["source"] == "template"
    assert result["summary"] == "Template summary."


# ---------------------------------------------------------------------------
# 3. Constraint derivation & message formatting / 4000-char split
# ---------------------------------------------------------------------------


def test_derive_constraint_ids_always_includes_core_and_maps_violations() -> None:
    cids = derive_constraint_ids(
        has_availability_slots=False,
        has_session_length=False,
        has_schedule_overrides=True,
        has_restrictions=True,
        violation_codes=["VOLUME_JUMP", "TOO_MANY_CHANGES", "SAME_MUSCLE_TOO_SOON"],
    )
    assert cids[:2] == ["muscle_recovery_48h", "days_per_week"]
    assert "schedule_override" in cids
    assert "restriction" in cids
    assert "volume_cap" in cids
    assert "minimal_changes" in cids
    assert len(cids) == len(set(cids))


def test_format_explanation_message_layout_and_split() -> None:
    expl_json = {
        "source": "llm",
        "summary": "Adjusted Tuesday for lower readiness.",
        "changes": [f"Change item {i}: " + ("a" * 80) for i in range(60)],
        "why": ["Readiness was 55."],
        "constraints": ["muscle_recovery_48h", "readiness_cap"],
        "impact": "Weekly volume dropped slightly.",
    }
    chunks = messages.format_explanation_message(
        expl_json,
        requested_change="shorten Tuesday workout",
        week_label="Week of 2026-05-18",
    )
    assert len(chunks) >= 2
    assert all(len(c) <= 4000 for c in chunks)
    joined = "\n".join(chunks)
    assert "Week of 2026-05-18" in joined
    assert "Requested change: shorten Tuesday workout" in joined
    assert "What changed:" in joined
    assert "Why:" in joined
    assert "Constraints applied:" in joined
    assert "Impact: Weekly volume dropped slightly." in joined


def test_format_diff_lines_weekday_only_omits_dates() -> None:
    diff = PlanDiff(
        changes=[
            PlanChange(
                type="intensity_changed",
                date=date(2026, 5, 19),
                old_value="moderate",
                new_value="high",
            )
        ],
        total_volume_before=100.0,
        total_volume_after=105.0,
        changed_dates=[date(2026, 5, 19)],
    )
    lines = format_diff_lines(diff, weekday_only=True)
    assert lines == ["Changed Tuesday intensity from moderate to high."]
    assert "2026" not in lines[0]
    assert "19" not in lines[0]


# ---------------------------------------------------------------------------
# 4. compute_weekly_stats & volume cap boundaries
# ---------------------------------------------------------------------------


def test_compute_weekly_stats_hand_computed_and_excludes_sunday() -> None:
    week_start = date(2026, 5, 18)  # Monday
    prev_start = date(2026, 5, 11)
    plan = WeeklyPlan(
        week_start_date=week_start,
        sessions=[
            _make_session(date(2026, 5, 18), sets=3, reps=10),  # Mon (vol 30)
            _make_session(date(2026, 5, 20), sets=3, reps=10),  # Wed (vol 30)
            _make_session(date(2026, 5, 22), sets=4, reps=10),  # Fri (vol 40)
            _make_session(date(2026, 5, 24), sets=5, reps=10),  # Sun (EXCLUDED!)
        ],
    )
    prev_plan = WeeklyPlan(
        week_start_date=prev_start,
        sessions=[
            _make_session(date(2026, 5, 11), sets=5, reps=10),  # 50
            _make_session(date(2026, 5, 13), sets=5, reps=10),  # 50 -> total 100
        ],
    )
    logs = [
        SimpleNamespace(session_date=date(2026, 5, 18), status=WorkoutStatus.DONE, rpe=7),
        SimpleNamespace(session_date=date(2026, 5, 20), status=WorkoutStatus.DONE, rpe=8),
        SimpleNamespace(session_date=date(2026, 5, 22), status=WorkoutStatus.MISSED, rpe=None),
        # Sunday log must be ignored:
        SimpleNamespace(session_date=date(2026, 5, 24), status=WorkoutStatus.DONE, rpe=10),
    ]
    checkins = [
        SimpleNamespace(checkin_date=date(2026, 5, 18), readiness_score=80),
        SimpleNamespace(checkin_date=date(2026, 5, 20), readiness_score=70),
        # Sunday checkin must be ignored:
        SimpleNamespace(checkin_date=date(2026, 5, 24), readiness_score=20),
    ]

    stats = compute_weekly_stats(
        plan=plan,
        workout_logs=logs,  # type: ignore[arg-type]
        checkins=checkins,  # type: ignore[arg-type]
        previous_plan=prev_plan,
    )
    assert stats.planned == 3
    assert stats.completed == 2
    assert stats.missed == 1
    assert stats.adherence_pct == 67
    assert stats.avg_rpe == 7.5
    assert stats.avg_readiness == 75.0
    assert stats.planned_volume == 100.0
    assert stats.previous_volume == 100.0
    assert stats.volume_change_pct == 0.0
    assert stats.next_week_max_volume_increase_pct == 0  # adherence 67 < 80


def test_compute_weekly_stats_zero_planned_and_cap_boundaries() -> None:
    week_start = date(2026, 5, 18)
    empty_plan = WeeklyPlan(week_start_date=week_start, sessions=[])
    zero_stats = compute_weekly_stats(plan=empty_plan, workout_logs=[], checkins=[])
    assert zero_stats.planned == 0
    assert zero_stats.adherence_pct == 0
    assert zero_stats.next_week_max_volume_increase_pct == 0

    # 5 Mon-Sat sessions -> 4/5 = 80%, 3/5 = 60%; 4/5 with RPE 8.0 vs 8.1 vs None
    five_plan = WeeklyPlan(
        week_start_date=week_start,
        sessions=[
            _make_session(date(2026, 5, 18 + i)) for i in range(5)
        ],
    )
    # 80% & RPE 8.0 -> cap 10
    logs_80_80 = [
        SimpleNamespace(session_date=date(2026, 5, 18 + i), status=WorkoutStatus.DONE, rpe=8)
        for i in range(4)
    ]
    assert (
        compute_weekly_stats(plan=five_plan, workout_logs=logs_80_80, checkins=[])  # type: ignore[arg-type]
        .next_week_max_volume_increase_pct
        == 10
    )

    # 80% & RPE None -> cap 10
    logs_80_none = [
        SimpleNamespace(
            session_date=date(2026, 5, 18 + i), status=WorkoutStatus.DONE, rpe=None
        )
        for i in range(4)
    ]
    assert (
        compute_weekly_stats(plan=five_plan, workout_logs=logs_80_none, checkins=[])  # type: ignore[arg-type]
        .next_week_max_volume_increase_pct
        == 10
    )

    # 100% & RPE 8.2 (> 8.0) -> cap 0
    logs_high_rpe = [
        SimpleNamespace(session_date=date(2026, 5, 18), status=WorkoutStatus.DONE, rpe=9),
        SimpleNamespace(session_date=date(2026, 5, 19), status=WorkoutStatus.DONE, rpe=8),
        SimpleNamespace(session_date=date(2026, 5, 20), status=WorkoutStatus.DONE, rpe=8),
        SimpleNamespace(session_date=date(2026, 5, 21), status=WorkoutStatus.DONE, rpe=8),
        SimpleNamespace(session_date=date(2026, 5, 22), status=WorkoutStatus.DONE, rpe=8),
    ]
    stats_high_rpe = compute_weekly_stats(
        plan=five_plan, workout_logs=logs_high_rpe, checkins=[]  # type: ignore[arg-type]
    )
    assert stats_high_rpe.avg_rpe == 8.2
    assert stats_high_rpe.next_week_max_volume_increase_pct == 0


# ---------------------------------------------------------------------------
# 5. Validator cross-week boundary & custom max_volume_increase_pct
# ---------------------------------------------------------------------------


def test_validator_custom_volume_cap_and_cross_week_boundaries() -> None:
    slots = [
        AvailabilitySlot(weekday=d, start_time=time(7, 0), end_time=time(10, 0))
        for d in range(7)
    ]
    prev_week = WeeklyPlan(
        week_start_date=date(2026, 5, 11),
        sessions=[
            _make_session(date(2026, 5, 15), muscles=[MuscleGroup.BACK], sets=3, reps=10),  # Fri
            _make_session(date(2026, 5, 16), muscles=[MuscleGroup.QUADS], sets=3, reps=10),  # Sat
            _make_session(date(2026, 5, 17), muscles=[MuscleGroup.CHEST], sets=3, reps=10),  # Sun
        ],
    )
    # New week Monday has chest (same muscle as prev Sun -> SAME_MUSCLE_TOO_SOON)
    # AND makes Fri-Sat-Sun-Mon = 4 consecutive days (TOO_MANY_CONSECUTIVE_DAYS)
    # AND increases volume by 5% (fails when max_volume_increase_pct=0, passes when 10)
    next_week = WeeklyPlan(
        week_start_date=date(2026, 5, 18),
        sessions=[
            _make_session(date(2026, 5, 18), muscles=[MuscleGroup.CHEST], sets=3, reps=11),  # Mon
            _make_session(date(2026, 5, 20), muscles=[MuscleGroup.BACK], sets=3, reps=10),  # Wed
            _make_session(date(2026, 5, 22), muscles=[MuscleGroup.QUADS], sets=3, reps=10),  # Fri
        ],
    )
    violations_cap_0 = validate_plan(
        next_week,
        week_start_date=date(2026, 5, 18),
        days_per_week=3,
        session_length_min=45,
        slots=slots,
        overrides=[],
        equipment=[EquipmentType.BODYWEIGHT],
        intensity_cap=Intensity.HIGH,
        previous_plan=prev_week,
        max_volume_increase_pct=0,
        previous_week_sessions=prev_week.sessions,
    )
    codes = {v.code for v in violations_cap_0}
    assert "SAME_MUSCLE_TOO_SOON" in codes
    assert "TOO_MANY_CONSECUTIVE_DAYS" in codes
    assert "VOLUME_JUMP" in codes

    # With cap=10, VOLUME_JUMP should disappear while cross-week checks remain
    violations_cap_10 = validate_plan(
        next_week,
        week_start_date=date(2026, 5, 18),
        days_per_week=3,
        session_length_min=45,
        slots=slots,
        overrides=[],
        equipment=[EquipmentType.BODYWEIGHT],
        intensity_cap=Intensity.HIGH,
        previous_plan=prev_week,
        max_volume_increase_pct=10,
        previous_week_sessions=prev_week.sessions,
    )
    codes_10 = {v.code for v in violations_cap_10}
    assert "VOLUME_JUMP" not in codes_10
    assert "SAME_MUSCLE_TOO_SOON" in codes_10
    assert "TOO_MANY_CONSECUTIVE_DAYS" in codes_10


def test_build_template_fallback_covers_triggers() -> None:
    diff = PlanDiff(
        changes=[],
        total_volume_before=100.0,
        total_volume_after=105.0,
        changed_dates=[],
    )
    summary, why, impact = build_template_fallback(
        trigger="weekly_review",
        diff=diff,
        constraint_ids=["volume_cap"],
    )
    assert "next week" in summary.lower()
    assert len(why) >= 1
    assert "5.0%" in impact
