"""Deterministic readiness score computation (pure code, no DB imports)."""

from __future__ import annotations

from collections.abc import Mapping

from app.core.rules import (
    MISSED_PENALTY_EACH,
    MISSED_PENALTY_MAX,
    MOOD_PENALTIES,
    READINESS_BASE,
    SLEEP_PENALTY_5_TO_6H,
    SLEEP_PENALTY_6_TO_7H,
    SLEEP_PENALTY_7H_OR_MORE,
    SLEEP_PENALTY_UNDER_5H,
    SORENESS_PENALTY_PER_POINT,
)


def clamp_score(score: int | float) -> int:
    """Clamp a readiness score into the inclusive [0, 100] range."""
    return max(0, min(100, int(score)))


def _sleep_penalty(sleep_hours: float | None) -> int:
    if sleep_hours is None:
        return 0
    if isinstance(sleep_hours, bool) or not (0.0 <= sleep_hours <= 24.0):
        raise ValueError(f"sleep_hours must be between 0 and 24, got {sleep_hours!r}")
    if sleep_hours < 5.0:
        return SLEEP_PENALTY_UNDER_5H
    if sleep_hours < 6.0:
        return SLEEP_PENALTY_5_TO_6H
    if sleep_hours < 7.0:
        return SLEEP_PENALTY_6_TO_7H
    return SLEEP_PENALTY_7H_OR_MORE


def compute_readiness(
    *,
    mood: str,
    soreness_json: Mapping[str, int] | None = None,
    sleep_hours: float | None = None,
    missed_count: int = 0,
) -> tuple[int, dict[str, int]]:
    """Compute readiness score (0..100) and penalty breakdown."""
    if mood not in MOOD_PENALTIES:
        raise ValueError(f"Unknown mood value: {mood!r}")

    if isinstance(missed_count, bool) or not isinstance(missed_count, int) or missed_count < 0:
        raise ValueError(f"missed_count must be a non-negative integer, got {missed_count!r}")

    soreness_penalty = 0
    if soreness_json:
        highest = 0
        for muscle, value in soreness_json.items():
            if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 5):
                raise ValueError(
                    f"Soreness for {muscle!r} must be an integer between 1 and 5, got {value!r}"
                )
            if value > highest:
                highest = value
        soreness_penalty = (highest - 1) * SORENESS_PENALTY_PER_POINT

    mood_penalty = MOOD_PENALTIES[mood]
    sleep_penalty = _sleep_penalty(sleep_hours)
    missed_penalty = min(missed_count * MISSED_PENALTY_EACH, MISSED_PENALTY_MAX)

    raw_score = (
        READINESS_BASE
        - soreness_penalty
        - mood_penalty
        - sleep_penalty
        - missed_penalty
    )
    breakdown = {
        "soreness": soreness_penalty,
        "mood": mood_penalty,
        "sleep": sleep_penalty,
        "missed": missed_penalty,
    }
    return clamp_score(raw_score), breakdown
