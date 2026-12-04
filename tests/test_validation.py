"""Unit tests for onboarding input parsers (age, weight, height, reminder time)."""

from datetime import time

import pytest

from app.bot.onboarding import (
    parse_age,
    parse_height_cm,
    parse_reminder_time,
    parse_weight_kg,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("14", 14),
        ("28", 28),
        ("80", 80),
        (" 42 ", 42),
    ],
)
def test_parse_age_valid(raw: str, expected: int) -> None:
    assert parse_age(raw) == expected


@pytest.mark.parametrize("raw", ["", "13", "81", "25.5", "twenty", "-20", "20 years", "14,0"])
def test_parse_age_invalid(raw: str) -> None:
    assert parse_age(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("30", 30.0),
        ("72.5", 72.5),
        ("250", 250.0),
        (" 68.25 ", 68.25),
    ],
)
def test_parse_weight_valid(raw: str, expected: float) -> None:
    assert parse_weight_kg(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "29.9", "250.1", "72,5", "72.5.1", ".5", "70.", "70 kg", "-70"],
)
def test_parse_weight_invalid(raw: str) -> None:
    assert parse_weight_kg(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("120", 120.0),
        ("175.5", 175.5),
        ("230", 230.0),
    ],
)
def test_parse_height_valid(raw: str, expected: float) -> None:
    assert parse_height_cm(raw) == expected


@pytest.mark.parametrize("raw", ["", "119.9", "230.1", "175,5", "175 cm", "175.5.0", "175."])
def test_parse_height_invalid(raw: str) -> None:
    assert parse_height_cm(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("0:00", time(0, 0)),
        ("00:00", time(0, 0)),
        ("7:30", time(7, 30)),
        ("07:30", time(7, 30)),
        ("19:05", time(19, 5)),
        ("23:59", time(23, 59)),
        ("7:30 AM", time(7, 30)),
        ("7:30am", time(7, 30)),
        ("7:30pm", time(19, 30)),
        ("7:30 PM", time(19, 30)),
        ("12:00 AM", time(0, 0)),
        ("12:30 am", time(0, 30)),
        ("12:00 PM", time(12, 0)),
        ("12:30 pm", time(12, 30)),
    ],
)
def test_parse_reminder_time_valid(raw: str, expected: time) -> None:
    assert parse_reminder_time(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "7 AM",
        "7am",
        "24:00",
        "25:10",
        "7:60",
        "7:5",
        "0:30 AM",
        "00:30 AM",
        "13:00 PM",
        "7:30  AM",
        "noon",
    ],
)
def test_parse_reminder_time_invalid(raw: str) -> None:
    assert parse_reminder_time(raw) is None
