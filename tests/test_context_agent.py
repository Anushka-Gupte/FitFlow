"""Unit tests for Context Agent availability parsing and feasibility checks."""

from __future__ import annotations

from datetime import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.agents.context_agent import (
    check_availability_feasibility,
    parse_availability,
)
from app.agents.llm_client import LLMCallError, LLMOutputError
from app.agents.schemas import AvailabilityParse, AvailabilitySlot, AvailabilityWindow


class _FakeCompletions:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))]
        )


class _FakeGroqClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


async def test_parse_availability_sorts_and_merges_overlapping_and_touching() -> None:
    raw = AvailabilityParse(
        windows=[
            AvailabilityWindow(weekday=2, start="18:00", end="19:00"),
            AvailabilityWindow(weekday=0, start="08:00", end="09:00"),
            AvailabilityWindow(weekday=0, start="07:00", end="08:00"),  # touching
            AvailabilityWindow(weekday=0, start="08:30", end="09:30"),  # overlapping
            AvailabilityWindow(weekday=0, start="18:00", end="19:00"),
        ],
        needs_clarification=False,
    ).model_dump_json()
    fake = _FakeGroqClient([raw])

    parsed = await parse_availability(
        "Free Mon mornings and evenings, Wed evening",
        client=fake,  # type: ignore[arg-type]
        model="test-model",
    )

    assert parsed.needs_clarification is False
    assert parsed.windows == [
        AvailabilityWindow(weekday=0, start="07:00", end="09:30"),
        AvailabilityWindow(weekday=0, start="18:00", end="19:00"),
        AvailabilityWindow(weekday=2, start="18:00", end="19:00"),
    ]


@pytest.mark.parametrize(
    "bad_window",
    [
        AvailabilityWindow(weekday=0, start="25:00", end="26:00"),
        AvailabilityWindow(weekday=0, start="19:00", end="18:00"),
        AvailabilityWindow(weekday=0, start="18:00", end="18:00"),
        AvailabilityWindow(weekday=7, start="07:00", end="08:00"),
        AvailabilityWindow(weekday=-1, start="07:00", end="08:00"),
    ],
)
async def test_parse_availability_rejects_invalid_windows(
    bad_window: AvailabilityWindow,
) -> None:
    raw = AvailabilityParse(
        windows=[bad_window],
        needs_clarification=False,
    ).model_dump_json()
    fake = _FakeGroqClient([raw])

    with pytest.raises(LLMOutputError):
        await parse_availability(
            "bad schedule",
            client=fake,  # type: ignore[arg-type]
            model="test-model",
        )


async def test_parse_availability_returns_clarification() -> None:
    raw = AvailabilityParse(
        windows=[],
        needs_clarification=True,
        clarification_question="Which days and times are you free?",
    ).model_dump_json()
    fake = _FakeGroqClient([raw])

    parsed = await parse_availability(
        "I'm really busy",
        client=fake,  # type: ignore[arg-type]
        model="test-model",
    )
    assert parsed.needs_clarification is True
    assert parsed.clarification_question == "Which days and times are you free?"
    assert parsed.windows == []


async def test_parse_availability_propagates_llm_call_error() -> None:
    fake = _FakeGroqClient([TimeoutError("timeout")])
    with pytest.raises(LLMCallError):
        await parse_availability(
            "Free Mon 7-8",
            client=fake,  # type: ignore[arg-type]
            model="test-model",
        )


def test_availability_feasibility_exact_boundaries() -> None:
    # Exact pass: 3 distinct weekdays each with exactly 45 min
    exact_pass = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(7, 45)),
        AvailabilitySlot(weekday=2, start_time=time(7, 0), end_time=time(7, 45)),
        AvailabilitySlot(weekday=4, start_time=time(7, 0), end_time=time(7, 45)),
    ]
    assert (
        check_availability_feasibility(exact_pass, days_per_week=3, session_length_min=45)
        is None
    )

    # Exact fail: 2 weekdays with 45 min + 1 weekday with 44 min
    short_one_min = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(7, 45)),
        AvailabilitySlot(weekday=2, start_time=time(7, 0), end_time=time(7, 45)),
        AvailabilitySlot(weekday=4, start_time=time(7, 0), end_time=time(7, 44)),
    ]
    err = check_availability_feasibility(short_one_min, days_per_week=3, session_length_min=45)
    assert err is not None
    assert "3" in err and "2" in err and "45" in err

    # Multiple windows on same weekday count as 1 distinct weekday
    same_day_only = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(8, 0)),
        AvailabilitySlot(weekday=0, start_time=time(18, 0), end_time=time(19, 0)),
        AvailabilitySlot(weekday=0, start_time=time(20, 0), end_time=time(21, 0)),
    ]
    assert (
        check_availability_feasibility(same_day_only, days_per_week=2, session_length_min=45)
        is not None
    )
