"""Deterministic recovery assessment (pure code, no LLM, no DB imports)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, timedelta

from app.agents.schemas import Intensity, MuscleGroup, RecoveryAssessment
from app.core.rules import (
    READINESS_LOW_THRESHOLD,
    READINESS_REST_THRESHOLD,
    RECOVERY_AVOID_DAYS,
    SORENESS_AVOID_MIN,
)


def readiness_to_intensity_cap(readiness_score: int) -> Intensity:
    """Map readiness score to an intensity cap per Phase 5 rules."""
    if readiness_score >= READINESS_LOW_THRESHOLD:
        return Intensity.HIGH
    if readiness_score >= READINESS_REST_THRESHOLD:
        return Intensity.MODERATE
    return Intensity.MOBILITY


def assess_recovery(
    *,
    checkin_date: date,
    readiness_score: int,
    soreness_json: Mapping[str, int] | None = None,
    breakdown: Mapping[str, int] | None = None,
) -> RecoveryAssessment:
    """Build a deterministic RecoveryAssessment from a check-in and readiness score."""
    del breakdown  # Accepted for signature parity with core/readiness.py output.
    intensity_cap = readiness_to_intensity_cap(readiness_score)
    avoid: list[MuscleGroup] = []
    if soreness_json:
        for muscle_name, level in soreness_json.items():
            if level >= SORENESS_AVOID_MIN:
                avoid.append(MuscleGroup(muscle_name))
    avoid.sort(key=lambda mg: mg.value)
    return RecoveryAssessment(
        readiness_score=readiness_score,
        intensity_cap=intensity_cap,
        muscle_groups_to_avoid=avoid,
        date=checkin_date,
    )


def build_recovery_windows(
    assessment: RecoveryAssessment,
) -> tuple[dict[date, Intensity], dict[date, set[MuscleGroup]]]:
    """Build per-date intensity caps (check-in date only) and avoid sets (check-in + next day)."""
    date_caps: dict[date, Intensity] = {assessment.date: assessment.intensity_cap}
    avoid_by_date: dict[date, set[MuscleGroup]] = {}
    if assessment.muscle_groups_to_avoid:
        avoid_set = set(assessment.muscle_groups_to_avoid)
        for offset in range(RECOVERY_AVOID_DAYS):
            avoid_by_date[assessment.date + timedelta(days=offset)] = set(avoid_set)
    return date_caps, avoid_by_date
