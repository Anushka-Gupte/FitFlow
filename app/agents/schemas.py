"""Pydantic schemas for workout plans, scheduling inputs, and validation results."""

from __future__ import annotations

from datetime import date, time
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Focus(StrEnum):
    UPPER = "upper"
    LOWER = "lower"
    FULL_BODY = "full_body"
    PUSH = "push"
    PULL = "pull"
    LEGS = "legs"
    CORE = "core"
    CARDIO = "cardio"
    MOBILITY = "mobility"
    REST = "rest"


class Intensity(StrEnum):
    HIGH = "high"
    MODERATE = "moderate"
    LIGHT = "light"
    MOBILITY = "mobility"


class MuscleGroup(StrEnum):
    CHEST = "chest"
    BACK = "back"
    SHOULDERS = "shoulders"
    BICEPS = "biceps"
    TRICEPS = "triceps"
    QUADS = "quads"
    HAMSTRINGS = "hamstrings"
    GLUTES = "glutes"
    CALVES = "calves"
    CORE = "core"
    FULL_BODY = "full_body"


class EquipmentType(StrEnum):
    GYM = "gym"
    DUMBBELLS = "dumbbells"
    BANDS = "bands"
    BODYWEIGHT = "bodyweight"


class AvailabilitySlot(BaseModel):
    """A weekly recurring availability slot (weekday 0 = Monday .. 6 = Sunday)."""

    weekday: int = Field(ge=0, le=6)
    start_time: time
    end_time: time

    @model_validator(mode="after")
    def check_time_order(self) -> AvailabilitySlot:
        if self.start_time >= self.end_time:
            raise ValueError("start_time must be earlier than end_time")
        return self


class ScheduleOverrideData(BaseModel):
    """A date-range schedule override limiting duration or marking dates unavailable."""

    start_date: date
    end_date: date
    max_duration_min: int | None = Field(default=None, ge=1)
    unavailable: bool = False
    note: str | None = None

    @model_validator(mode="after")
    def check_date_order(self) -> ScheduleOverrideData:
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        return self


class ExerciseEntry(BaseModel):
    """A single prescribed exercise inside a workout session."""

    name: str = Field(min_length=1)
    muscle_group: MuscleGroup
    equipment_required: EquipmentType
    sets: int = Field(ge=1, le=10)
    reps: int | None = Field(default=None, ge=1, le=50)
    duration_sec: int | None = Field(default=None, ge=5, le=600)
    rest_sec: int = Field(ge=0, le=600)
    notes: str | None = None

    @model_validator(mode="after")
    def check_exactly_one_prescription_metric(self) -> ExerciseEntry:
        has_reps = self.reps is not None
        has_duration = self.duration_sec is not None
        if has_reps == has_duration:
            raise ValueError("ExerciseEntry must specify exactly one of reps or duration_sec")
        return self


class Session(BaseModel):
    """A single scheduled session inside a weekly workout plan."""

    date: date
    start_time: time
    duration_min: int = Field(ge=10, le=180)
    focus: Focus
    intensity: Intensity
    muscle_groups: list[MuscleGroup]
    exercises: list[ExerciseEntry]

    @model_validator(mode="after")
    def check_rest_session_is_empty(self) -> Session:
        if self.focus == Focus.REST and (self.muscle_groups or self.exercises):
            raise ValueError("A rest session must have empty muscle_groups and no exercises")
        return self


class WeeklyPlan(BaseModel):
    """A structured weekly workout plan starting on a Monday."""

    week_start_date: date
    sessions: list[Session]

    @field_validator("week_start_date")
    @classmethod
    def check_monday(cls, value: date) -> date:
        if value.weekday() != 0:
            raise ValueError("week_start_date must be a Monday (weekday 0)")
        return value


class Violation(BaseModel):
    """A deterministic validation violation found in a WeeklyPlan."""

    code: str
    message: str
    session_date: date | None = None


class AvailabilityWindow(BaseModel):
    """A raw free-time window returned by the Context Agent."""

    weekday: int
    start: str
    end: str


class AvailabilityParse(BaseModel):
    """Structured output of parsing a user's busy/free times text."""

    windows: list[AvailabilityWindow] = Field(default_factory=list)
    needs_clarification: bool
    clarification_question: str | None = None


class RecoveryAssessment(BaseModel):
    """Deterministic recovery assessment derived from a user's check-in."""

    readiness_score: int = Field(ge=0, le=100)
    intensity_cap: Intensity
    muscle_groups_to_avoid: list[MuscleGroup] = Field(default_factory=list)
    date: date


class AdaptedSessionsOutput(BaseModel):
    """Structured planner output containing sessions for allowed dates only."""

    sessions: list[Session] = Field(default_factory=list)


class PlanChange(BaseModel):
    """A single deterministic difference between two weekly plans."""

    type: str
    date: date
    from_date: date | None = None
    to_date: date | None = None
    old_value: str | None = None
    new_value: str | None = None
    details: str | None = None


class PlanDiff(BaseModel):
    """Structured diff between an original and proposed weekly plan."""

    changes: list[PlanChange] = Field(default_factory=list)
    total_volume_before: float
    total_volume_after: float
    changed_dates: list[date] = Field(default_factory=list)


class GoalType(StrEnum):
    FAT_LOSS = "fat_loss"
    MUSCLE_GAIN = "muscle_gain"
    STRENGTH = "strength"
    GENERAL_FITNESS = "general_fitness"


class ChangeIntent(StrEnum):
    SCHEDULE_OVERRIDE = "schedule_override"
    AVAILABILITY_CHANGE = "availability_change"
    EQUIPMENT_CHANGE = "equipment_change"
    EXERCISE_RESTRICTION = "exercise_restriction"
    INJURY_REPORT = "injury_report"
    GOAL_CHANGE = "goal_change"
    MOVE_SESSION = "move_session"
    SHORTEN_SESSIONS = "shorten_sessions"
    OTHER = "other"


class DateRefKind(StrEnum):
    ABSOLUTE = "absolute"
    WEEKDAY = "weekday"
    RELATIVE_DAYS = "relative_days"


class DateRef(BaseModel):
    """Structured date reference returned by the Context Agent (resolved in code)."""

    kind: DateRefKind
    month: int | None = None
    day: int | None = None
    year: int | None = None
    weekday: int | None = None
    which: Literal["this", "next"] | None = None
    days: int | None = None


class ContextUpdate(BaseModel):
    """Structured interpretation of a user's free-text plan change request."""

    intent: ChangeIntent
    start_date: DateRef | None = None
    end_date: DateRef | None = None
    unavailable_dates: list[DateRef] = Field(default_factory=list)
    max_duration_min: int | None = None
    availability_windows: list[AvailabilityWindow] = Field(default_factory=list)
    restricted_terms: list[str] = Field(default_factory=list)
    muscle_groups: list[MuscleGroup] = Field(default_factory=list)
    duration_days: int | None = None
    add_equipment: list[EquipmentType] = Field(default_factory=list)
    remove_equipment: list[EquipmentType] = Field(default_factory=list)
    new_goal: GoalType | None = None
    move_from: DateRef | None = None
    move_to: DateRef | None = None
    needs_clarification: bool = False
    clarification_question: str | None = None


class Explanation(BaseModel):
    """Structured explanation returned by the Explainer Agent."""

    summary: str
    why: list[str]
    impact: str


class WeeklyStats(BaseModel):
    """Deterministic Monday-to-Saturday weekly review statistics."""

    week_start_date: date
    completed: int
    planned: int
    partial: int
    skipped: int
    missed: int
    adherence_pct: int
    avg_rpe: float | None = None
    avg_readiness: float | None = None
    planned_volume: float
    previous_volume: float | None = None
    volume_change_pct: float | None = None
    next_week_max_volume_increase_pct: int
