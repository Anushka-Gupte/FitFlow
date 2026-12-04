"""Unit tests for planner_agent retry loop, payload hygiene, and rules_to_slots."""

from __future__ import annotations

import json
from datetime import date, time
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.planner_agent import (
    NoAvailabilitySlots,
    PlanGenerationFailed,
    build_planner_payload,
    generate_validated_plan,
    rules_to_slots,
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
from app.core.rules import MAX_PLANNER_RETRIES

MONDAY = date(2026, 12, 7)
WEDNESDAY = date(2026, 12, 9)


class _FakeCompletions:
    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        content = self._payloads.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeGroqClient:
    def __init__(self, payloads: list[str]) -> None:
        self.completions = _FakeCompletions(payloads)
        self.chat = SimpleNamespace(completions=self.completions)


def _valid_two_day_plan() -> WeeklyPlan:
    return WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            Session(
                date=MONDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[
                    ExerciseEntry(
                        name="DB Bench Press",
                        muscle_group=MuscleGroup.CHEST,
                        equipment_required=EquipmentType.DUMBBELLS,
                        sets=3,
                        reps=10,
                        rest_sec=60,
                    )
                ],
            ),
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.LOWER,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[
                    ExerciseEntry(
                        name="Goblet Squat",
                        muscle_group=MuscleGroup.QUADS,
                        equipment_required=EquipmentType.DUMBBELLS,
                        sets=3,
                        reps=10,
                        rest_sec=60,
                    )
                ],
            ),
        ],
    )


def _invalid_equipment_plan() -> WeeklyPlan:
    plan = _valid_two_day_plan()
    plan.sessions[0].exercises[0] = ExerciseEntry(
        name="Barbell Bench Press",
        muscle_group=MuscleGroup.CHEST,
        equipment_required=EquipmentType.GYM,
        sets=3,
        reps=8,
        rest_sec=90,
    )
    return plan


def test_rules_to_slots_converts_and_sorts() -> None:
    fake_rules = [
        SimpleNamespace(weekday=2, start_time=time(18, 0), end_time=time(19, 0)),
        SimpleNamespace(weekday=0, start_time=time(7, 0), end_time=time(8, 0)),
    ]
    slots = rules_to_slots(fake_rules)
    assert slots == [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0)),
        AvailabilitySlot(weekday=2, start_time=time(18, 0), end_time=time(19, 0)),
    ]


def test_planner_payload_excludes_disallowed_fields() -> None:
    payload = build_planner_payload(
        goal="strength",
        level="intermediate",
        age=29,
        limitations_text="None",
        days_per_week=2,
        session_length_min=45,
        equipment=[EquipmentType.DUMBBELLS],
        slots=[AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0))],
        overrides=[],
        week_start_date=MONDAY,
    )
    assert "weight" not in payload
    assert "weight_kg" not in payload
    assert "height" not in payload
    assert "height_cm" not in payload
    assert "chat_id" not in payload
    assert "telegram_chat_id" not in payload
    assert "busy_times_text" not in payload


async def test_no_availability_slots_raises_with_zero_groq_calls() -> None:
    fake_client = _FakeGroqClient([])

    with pytest.raises(NoAvailabilitySlots):
        await generate_validated_plan(
            goal="strength",
            level="beginner",
            age=25,
            limitations_text="None",
            days_per_week=2,
            session_length_min=45,
            equipment=[EquipmentType.DUMBBELLS],
            slots=[],
            week_start_date=MONDAY,
            client=fake_client,  # type: ignore[arg-type]
            model="test-model",
        )

    assert len(fake_client.completions.calls) == 0


async def test_planner_loop_retries_with_violations_and_succeeds() -> None:
    invalid_json = _invalid_equipment_plan().model_dump_json()
    valid_json = _valid_two_day_plan().model_dump_json()
    fake_client = _FakeGroqClient([invalid_json, valid_json])
    slots = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0)),
        AvailabilitySlot(weekday=2, start_time=time(7, 0), end_time=time(8, 0)),
    ]

    result = await generate_validated_plan(
        goal="strength",
        level="intermediate",
        age=29,
        limitations_text="None",
        days_per_week=2,
        session_length_min=45,
        equipment=[EquipmentType.DUMBBELLS],
        slots=slots,
        week_start_date=MONDAY,
        client=fake_client,  # type: ignore[arg-type]
        model="test-model",
    )

    assert result == _valid_two_day_plan()
    assert len(fake_client.completions.calls) == 2
    second_payload = json.loads(fake_client.completions.calls[1]["messages"][1]["content"])
    assert any(v["code"] == "EQUIPMENT_MISMATCH" for v in second_payload["violations"])


async def test_planner_loop_raises_plan_generation_failed_after_3_attempts() -> None:
    invalid_json = _invalid_equipment_plan().model_dump_json()
    fake_client = _FakeGroqClient([invalid_json, invalid_json, invalid_json])
    slots = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0)),
        AvailabilitySlot(weekday=2, start_time=time(7, 0), end_time=time(8, 0)),
    ]

    with pytest.raises(PlanGenerationFailed) as exc_info:
        await generate_validated_plan(
            goal="strength",
            level="intermediate",
            age=29,
            limitations_text="None",
            days_per_week=2,
            session_length_min=45,
            equipment=[EquipmentType.DUMBBELLS],
            slots=slots,
            week_start_date=MONDAY,
            client=fake_client,  # type: ignore[arg-type]
            model="test-model",
        )

    assert len(fake_client.completions.calls) == MAX_PLANNER_RETRIES == 3
    assert any(v.code == "EQUIPMENT_MISMATCH" for v in exc_info.value.violations)
