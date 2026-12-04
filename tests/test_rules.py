"""Tests for global rule constants."""

from app.core import rules


def test_rules_constants_exist_with_exact_values() -> None:
    assert rules.MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD == 48
    assert type(rules.MIN_REST_HOURS_SAME_MUSCLE_GROUP_HARD) is int

    assert rules.MIN_REST_DAYS_PER_WEEK == 1
    assert type(rules.MIN_REST_DAYS_PER_WEEK) is int

    assert rules.MAX_WEEKLY_VOLUME_INCREASE_PCT == 10
    assert type(rules.MAX_WEEKLY_VOLUME_INCREASE_PCT) is int

    assert rules.MAX_TRAINING_DAYS_IN_A_ROW == 3
    assert type(rules.MAX_TRAINING_DAYS_IN_A_ROW) is int

    assert rules.READINESS_LOW_THRESHOLD == 60
    assert type(rules.READINESS_LOW_THRESHOLD) is int

    assert rules.READINESS_LOW_INTENSITY_CAP_PCT == 70
    assert type(rules.READINESS_LOW_INTENSITY_CAP_PCT) is int

    assert rules.READINESS_REST_THRESHOLD == 40
    assert type(rules.READINESS_REST_THRESHOLD) is int

    assert rules.MAX_PLANNER_RETRIES == 3
    assert type(rules.MAX_PLANNER_RETRIES) is int

    assert rules.SESSION_MAY_EXCEED_SLOT is False
    assert type(rules.SESSION_MAY_EXCEED_SLOT) is bool

    assert rules.AUTO_APPLY_MAX_CHANGE == frozenset({"intensity_changed", "exercise_swapped"})
    assert isinstance(rules.AUTO_APPLY_MAX_CHANGE, frozenset)

    assert not hasattr(rules, "SESSION_DURATION_TOLERANCE_MIN")
