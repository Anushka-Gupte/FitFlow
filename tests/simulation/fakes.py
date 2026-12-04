"""Deterministic fake clock, fake Telegram bot, exercise catalogue, and fake LLMs for simulation."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from telegram import Bot

from app.agents.llm_client import LLMCallError
from app.agents.schemas import (
    AdaptedSessionsOutput,
    ChangeIntent,
    ContextUpdate,
    DateRef,
    EquipmentType,
    ExerciseEntry,
    Explanation,
    Focus,
    GoalType,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.core.rules import MAX_TRAINING_DAYS_IN_A_ROW, MIN_REST_DAYS_PER_WEEK
from app.core.validator import INTENSITY_ORDER, compute_plan_volume

# ---------------------------------------------------------------------------
# Injected simulation clock (never reads wall time)
# ---------------------------------------------------------------------------


class SimClock:
    """Single monotonic simulation clock shared across scheduler, handlers, and bot."""

    def __init__(self, initial_utc: datetime) -> None:
        if initial_utc.tzinfo is None:
            initial_utc = initial_utc.replace(tzinfo=UTC)
        self._now_utc = initial_utc.astimezone(UTC)

    def set(self, dt: datetime) -> None:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        self._now_utc = dt.astimezone(UTC)

    def advance(self, delta: timedelta) -> None:
        self._now_utc = self._now_utc + delta

    def now_utc(self) -> datetime:
        return self._now_utc

    def now_in_tz(self, tz_name: str) -> datetime:
        return self._now_utc.astimezone(ZoneInfo(tz_name))


# ---------------------------------------------------------------------------
# Recording fake Telegram bot (stores sim_time with every message)
# ---------------------------------------------------------------------------


class SimRecordingBot(Bot):
    """Fake Telegram Bot that records (sim_time, chat_id, text, reply_markup) and never hits API."""

    def __init__(self, clock: SimClock, token: str = "123456:SIM_FAKE_TOKEN") -> None:
        super().__init__(token=token)
        self._clock = clock
        self._messages: list[tuple[datetime, int, str, Any]] = []
        self._answered_callbacks: list[dict[str, Any]] = []
        self._next_msg_id = 1000

    @property
    def messages(self) -> list[tuple[datetime, int, str, Any]]:
        return self._messages

    @property
    def answered_callbacks(self) -> list[dict[str, Any]]:
        return self._answered_callbacks

    async def initialize(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def _post(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Real Telegram API call attempted in simulation: {args!r}")

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        reply_markup: Any = None,
        **kwargs: Any,
    ) -> Any:
        self._next_msg_id += 1
        self._messages.append((self._clock.now_utc(), int(chat_id), text, reply_markup))
        return SimpleNamespace(
            message_id=self._next_msg_id,
            chat_id=int(chat_id),
            text=text,
            reply_markup=reply_markup,
        )

    async def edit_message_reply_markup(
        self,
        chat_id: int | str | None = None,
        message_id: int | None = None,
        reply_markup: Any = None,
        **kwargs: Any,
    ) -> Any:
        return True

    async def answer_callback_query(
        self,
        callback_query_id: str,
        text: str | None = None,
        show_alert: bool | None = None,
        **kwargs: Any,
    ) -> bool:
        self._answered_callbacks.append(
            {
                "sim_time": self._clock.now_utc(),
                "callback_query_id": callback_query_id,
                "text": text,
                "show_alert": show_alert,
            }
        )
        return True


# ---------------------------------------------------------------------------
# Fixed exercise catalogue (>= 6 exercises per MuscleGroup per EquipmentType)
# ---------------------------------------------------------------------------

_BASE_EXERCISES: dict[MuscleGroup, tuple[str, ...]] = {
    MuscleGroup.CHEST: (
        "Push-Up",
        "Incline Press",
        "Chest Fly",
        "Floor Press",
        "Svend Press",
        "Decline Push-Up",
    ),
    MuscleGroup.BACK: (
        "Row",
        "Pullover",
        "Reverse Fly",
        "Superman Hold",
        "Face Pull",
        "Lat Pulldown",
    ),
    MuscleGroup.SHOULDERS: (
        "Overhead Press",
        "Lateral Raise",
        "Front Raise",
        "Arnold Press",
        "Upright Row",
        "Pike Press",
    ),
    MuscleGroup.BICEPS: (
        "Bicep Curl",
        "Hammer Curl",
        "Concentration Curl",
        "Zottman Curl",
        "Incline Curl",
        "Isometric Curl",
    ),
    MuscleGroup.TRICEPS: (
        "Tricep Dip",
        "Overhead Extension",
        "Kickback",
        "Close-Grip Press",
        "Skull Crusher",
        "Diamond Push-Up",
    ),
    MuscleGroup.QUADS: (
        "Squat",
        "Reverse Lunge",
        "Split Squat",
        "Step-Up",
        "Wall Sit",
        "Sissy Squat",
    ),
    MuscleGroup.HAMSTRINGS: (
        "Romanian Deadlift",
        "Good Morning",
        "Leg Curl",
        "Single-Leg Hinge",
        "Glute-Ham Bridge",
        "Nordic Lower",
    ),
    MuscleGroup.GLUTES: (
        "Glute Bridge",
        "Hip Thrust",
        "Clamshell",
        "Frog Pump",
        "Donkey Kick",
        "Lateral Walk",
    ),
    MuscleGroup.CALVES: (
        "Standing Calf Raise",
        "Seated Calf Raise",
        "Single-Leg Calf Raise",
        "Tibialis Raise",
        "Calf Hop",
        "Pogo Bounce",
    ),
    MuscleGroup.CORE: (
        "Dead Bug",
        "Bird Dog",
        "Hollow Hold",
        "Side Plank",
        "Bicycle Crunch",
        "Pallof Press",
    ),
    MuscleGroup.FULL_BODY: (
        "Thruster",
        "Clean and Press",
        "Bear Crawl",
        "Turkish Get-Up",
        "Inchworm",
        "Swing",
    ),
}

_EQUIP_PREFIX: dict[EquipmentType, str] = {
    EquipmentType.BODYWEIGHT: "Bodyweight",
    EquipmentType.DUMBBELLS: "Dumbbell",
    EquipmentType.BANDS: "Band",
    EquipmentType.GYM: "Gym Machine",
}

EXERCISE_CATALOGUE: dict[tuple[MuscleGroup, EquipmentType], tuple[str, ...]] = {
    (mg, eq): tuple(f"{_EQUIP_PREFIX[eq]} {name}" for name in names)
    for mg, names in _BASE_EXERCISES.items()
    for eq in EquipmentType
}

_FOCUS_FOR_MUSCLE: dict[MuscleGroup, Focus] = {
    MuscleGroup.CHEST: Focus.PUSH,
    MuscleGroup.BACK: Focus.PULL,
    MuscleGroup.SHOULDERS: Focus.UPPER,
    MuscleGroup.BICEPS: Focus.PULL,
    MuscleGroup.TRICEPS: Focus.PUSH,
    MuscleGroup.QUADS: Focus.LOWER,
    MuscleGroup.HAMSTRINGS: Focus.LEGS,
    MuscleGroup.GLUTES: Focus.LOWER,
    MuscleGroup.CALVES: Focus.LEGS,
    MuscleGroup.CORE: Focus.CORE,
    MuscleGroup.FULL_BODY: Focus.FULL_BODY,
}

_ROTATION_MUSCLES: tuple[MuscleGroup, ...] = (
    MuscleGroup.CHEST,
    MuscleGroup.QUADS,
    MuscleGroup.BACK,
    MuscleGroup.GLUTES,
    MuscleGroup.SHOULDERS,
    MuscleGroup.CORE,
    MuscleGroup.HAMSTRINGS,
)


def _allowed_equipment_set(equipment: list[str]) -> set[EquipmentType]:
    allowed: set[EquipmentType] = {EquipmentType.BODYWEIGHT}
    for raw in equipment:
        try:
            eq = EquipmentType(raw)
            allowed.add(eq)
            if eq == EquipmentType.GYM:
                allowed.add(EquipmentType.DUMBBELLS)
                allowed.add(EquipmentType.BANDS)
        except ValueError:
            pass
    return allowed


def _pick_exercise(
    muscle: MuscleGroup,
    allowed_eq: set[EquipmentType],
    restricted_terms: set[str],
    sets: int = 3,
    reps: int = 10,
) -> ExerciseEntry:
    # Prefer non-bodyweight when available, else bodyweight (always allowed).
    ordered_eq = [
        eq
        for eq in (
            EquipmentType.DUMBBELLS,
            EquipmentType.BANDS,
            EquipmentType.GYM,
            EquipmentType.BODYWEIGHT,
        )
        if eq in allowed_eq
    ]
    for eq in ordered_eq:
        for name in EXERCISE_CATALOGUE[(muscle, eq)]:
            low = name.lower()
            if not any(term in low for term in restricted_terms):
                return ExerciseEntry(
                    name=name,
                    muscle_group=muscle,
                    equipment_required=eq,
                    sets=sets,
                    reps=reps,
                    rest_sec=60,
                )
    # Fallback safe mobility/core bodyweight name
    return ExerciseEntry(
        name=f"Bodyweight {muscle.value.replace('_', ' ').title()} Control",
        muscle_group=muscle,
        equipment_required=EquipmentType.BODYWEIGHT,
        sets=sets,
        reps=reps,
        rest_sec=60,
    )


def _slot_duration_min(slot: dict[str, Any]) -> int:
    st = time.fromisoformat(slot["start_time"])
    et = time.fromisoformat(slot["end_time"])
    return (et.hour * 60 + et.minute) - (st.hour * 60 + st.minute)


def _best_slot_for_date(
    d: date,
    slots: list[dict[str, Any]],
    overrides: list[dict[str, Any]],
    session_length_min: int,
) -> tuple[time, int] | None:
    active_ov = [
        ov
        for ov in overrides
        if date.fromisoformat(ov["start_date"]) <= d <= date.fromisoformat(ov["end_date"])
    ]
    if any(ov.get("unavailable") for ov in active_ov):
        return None
    caps = [ov["max_duration_min"] for ov in active_ov if ov.get("max_duration_min") is not None]
    max_len = min([session_length_min, *caps]) if caps else session_length_min
    if max_len < 10:
        return None
    day_slots = [s for s in slots if s["weekday"] == d.weekday()]
    for s in sorted(day_slots, key=lambda x: x["start_time"]):
        avail = _slot_duration_min(s)
        dur = min(avail, max_len)
        if dur >= 10:
            return time.fromisoformat(s["start_time"]), dur
    return None


def _select_training_dates(
    candidate_dates: list[date],
    target_count: int,
    prior_training_dates: set[date],
) -> list[date]:
    """Select up to target_count dates respecting <=3 consecutive days and >=1 rest day."""
    if target_count <= 0 or not candidate_dates:
        return []
    chosen: list[date] = []

    def _breaks_consecutive(d: date, current: set[date]) -> bool:
        combined = prior_training_dates | current | {d}
        # Count contiguous run containing d
        run = 1
        prev = d - timedelta(days=1)
        while prev in combined:
            run += 1
            prev -= timedelta(days=1)
        nxt = d + timedelta(days=1)
        while nxt in combined:
            run += 1
            nxt += timedelta(days=1)
        return run > MAX_TRAINING_DAYS_IN_A_ROW

    # First pass: prefer spaced days (every other day)
    chosen_set: set[date] = set()
    for d in candidate_dates:
        if len(chosen) >= target_count:
            break
        if (d - timedelta(days=1)) in chosen_set:
            continue
        if _breaks_consecutive(d, chosen_set):
            continue
        chosen.append(d)
        chosen_set.add(d)

    # Second pass: fill remaining allowed dates respecting consecutive limit
    for d in candidate_dates:
        if len(chosen) >= target_count:
            break
        if d in chosen_set:
            continue
        if _breaks_consecutive(d, chosen_set):
            continue
        chosen.append(d)
        chosen_set.add(d)

    return sorted(chosen)


def _pick_safe_muscle(
    d: date,
    idx: int,
    avoid_set: set[MuscleGroup],
    hard_muscles_by_date: dict[date, set[MuscleGroup]],
) -> MuscleGroup:
    for offset in range(len(_ROTATION_MUSCLES)):
        mg = _ROTATION_MUSCLES[(idx + offset) % len(_ROTATION_MUSCLES)]
        if mg in avoid_set:
            continue
        conflict = False
        for delta in (-1, 1):
            adj = hard_muscles_by_date.get(d + timedelta(days=delta), set())
            if mg in adj or MuscleGroup.FULL_BODY in adj:
                conflict = True
                break
        if not conflict:
            return mg
    return MuscleGroup.CORE


# ---------------------------------------------------------------------------
# Deterministic Fake LLM router
# ---------------------------------------------------------------------------


class DeterministicFakeLLM:
    """Deterministic rule-based fake LLM for Planner, Context, and Explainer agents."""

    def __init__(
        self,
        *,
        rng_provider: Callable[[], random.Random],
        violation_prob: float = 0.2,
        explainer_bad_prob: float = 0.2,
    ) -> None:
        self._rng_provider = rng_provider
        self._violation_prob = violation_prob
        self._explainer_bad_prob = explainer_bad_prob
        self.calls_by_agent: dict[str, int] = {
            "planner": 0,
            "adapt_planner": 0,
            "context": 0,
            "explainer": 0,
        }
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        system_prompt: str = kwargs["messages"][0]["content"]
        user_content: str = kwargs["messages"][-1]["content"]
        payload: dict[str, Any] = json.loads(user_content)

        if "facts" in payload:
            self.calls_by_agent["explainer"] += 1
            content = self._handle_explainer(payload)
        elif "user_text" in payload and "today" in payload:
            self.calls_by_agent["context"] += 1
            content = self._handle_context(payload)
        elif "allowed_dates" in payload and "current_sessions_on_allowed_dates" in payload:
            self.calls_by_agent["adapt_planner"] += 1
            content = self._handle_adapt_plan(payload)
        elif "week_start_date" in payload and "slots" in payload:
            self.calls_by_agent["planner"] += 1
            content = self._handle_weekly_plan(payload)
        else:
            raise ValueError(f"Unexpected fake LLM payload keys: {sorted(payload.keys())}")

        _ = system_prompt
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    def _handle_weekly_plan(self, payload: dict[str, Any]) -> str:
        rng = self._rng_provider()
        week_start = date.fromisoformat(payload["week_start_date"])
        days_per_week = int(payload["days_per_week"])
        session_length_min = int(payload["session_length_min"])
        slots: list[dict[str, Any]] = payload["slots"]
        overrides: list[dict[str, Any]] = payload.get("overrides", [])
        allowed_eq = _allowed_equipment_set(payload.get("equipment", ["bodyweight"]))
        restricted_terms = {t.lower() for t in payload.get("restricted_exercise_terms", [])}
        avoid_raw: dict[str, list[str]] = payload.get("avoid_by_date", {})
        avoid_by_date = {
            date.fromisoformat(k): {MuscleGroup(m) for m in v}
            for k, v in avoid_raw.items()
        }
        intensity_cap = Intensity(
            (payload.get("recovery_constraints") or {}).get("intensity_cap", "high")
        )
        base_intensity = (
            Intensity.MODERATE
            if INTENSITY_ORDER[Intensity.MODERATE] <= INTENSITY_ORDER[intensity_cap]
            else intensity_cap
        )

        prev_week_sessions = [
            Session.model_validate(s) for s in payload.get("previous_week_sessions", [])
        ]
        prior_training_dates = {
            s.date for s in prev_week_sessions if s.focus != Focus.REST
        }
        hard_muscles_by_date: dict[date, set[MuscleGroup]] = {}
        for s in prev_week_sessions:
            if s.focus != Focus.REST and s.intensity in (Intensity.MODERATE, Intensity.HIGH):
                hard_muscles_by_date[s.date] = set(s.muscle_groups)

        # Target volume matching previous week if provided
        prev_plan_sessions = [
            Session.model_validate(s) for s in payload.get("previous_plan_sessions", [])
        ]
        sets_val, reps_val = 3, 10
        if prev_plan_sessions:
            prev_plan_obj = WeeklyPlan(
                week_start_date=week_start - timedelta(days=7),
                sessions=prev_plan_sessions,
            )
            prev_vol, _ = compute_plan_volume(prev_plan_obj)
            # Keep same or slightly lower volume to strictly respect 0% or 10% cap
            if prev_vol > 0 and days_per_week > 0:
                per_session = prev_vol / days_per_week
                reps_val = max(5, min(15, int(per_session // 3)))
                sets_val = 3

        week_dates = [week_start + timedelta(days=i) for i in range(7)]
        fitting: dict[date, tuple[time, int]] = {}
        for d in week_dates:
            fit = _best_slot_for_date(d, slots, overrides, session_length_min)
            if fit is not None:
                fitting[d] = fit

        max_allowed_days = min(days_per_week, 7 - MIN_REST_DAYS_PER_WEEK, len(fitting))
        chosen_dates = _select_training_dates(
            sorted(fitting.keys()), max_allowed_days, prior_training_dates
        )

        sessions: list[Session] = []
        for idx, d in enumerate(chosen_dates):
            st, dur = fitting[d]
            mg = _pick_safe_muscle(d, idx, avoid_by_date.get(d, set()), hard_muscles_by_date)
            ex = _pick_exercise(mg, allowed_eq, restricted_terms, sets=sets_val, reps=reps_val)
            sessions.append(
                Session(
                    date=d,
                    start_time=st,
                    duration_min=dur,
                    focus=_FOCUS_FOR_MUSCLE[mg],
                    intensity=base_intensity,
                    muscle_groups=[mg],
                    exercises=[ex],
                )
            )
            if base_intensity in (Intensity.MODERATE, Intensity.HIGH):
                hard_muscles_by_date[d] = {mg}

        # On attempt 1 (no violations yet), inject 1 deliberate violation with prob 0.2
        if not payload.get("violations") and sessions and rng.random() < self._violation_prob:
            choices = ["no_slot", "consecutive_muscle"]
            if EquipmentType.GYM not in allowed_eq:
                choices.append("equipment_mismatch")
            kind = rng.choice(choices)
            if kind == "no_slot":
                sessions[0] = sessions[0].model_copy(update={"start_time": time(3, 0)})
            elif kind == "equipment_mismatch":
                bad_ex = sessions[0].exercises[0].model_copy(
                    update={"equipment_required": EquipmentType.GYM}
                )
                sessions[0] = sessions[0].model_copy(update={"exercises": [bad_ex]})
            elif kind == "consecutive_muscle" and len(sessions) >= 2:
                # Force same muscle on adjacent date if possible, else no_slot
                s0 = sessions[0]
                adj_date = s0.date + timedelta(days=1)
                if adj_date <= week_start + timedelta(days=6):
                    sessions[1] = sessions[1].model_copy(
                        update={
                            "date": adj_date,
                            "muscle_groups": list(s0.muscle_groups),
                            "intensity": Intensity.MODERATE,
                        }
                    )
                else:
                    sessions[0] = sessions[0].model_copy(update={"start_time": time(3, 0)})

        return WeeklyPlan(week_start_date=week_start, sessions=sessions).model_dump_json()

    def _handle_adapt_plan(self, payload: dict[str, Any]) -> str:
        rng = self._rng_provider()
        allowed_dates = [date.fromisoformat(d) for d in payload["allowed_dates"]]
        current_sessions = [
            Session.model_validate(s)
            for s in payload.get("current_sessions_on_allowed_dates", [])
        ]
        to_reschedule: list[dict[str, Any]] = payload.get("sessions_to_reschedule", [])
        slots: list[dict[str, Any]] = payload.get("remaining_free_slots", [])
        overrides: list[dict[str, Any]] = payload.get("overrides", [])
        session_length_min = int(payload.get("session_length_min", 45))
        allowed_eq = _allowed_equipment_set(payload.get("equipment", ["bodyweight"]))
        restricted_terms = {t.lower() for t in payload.get("restricted_exercise_terms", [])}
        date_caps = {
            date.fromisoformat(k): Intensity(v)
            for k, v in payload.get("date_intensity_caps", {}).items()
        }
        avoid_by_date = {
            date.fromisoformat(k): {MuscleGroup(m) for m in v}
            for k, v in payload.get("avoid_by_date", {}).items()
        }

        fitting: dict[date, tuple[time, int]] = {}
        for d in allowed_dates:
            fit = _best_slot_for_date(d, slots, overrides, session_length_min)
            if fit is not None:
                fitting[d] = fit

        # Minimal edit of existing allowed sessions
        kept: list[Session] = []
        occupied: set[date] = set()
        hard_muscles_by_date: dict[date, set[MuscleGroup]] = {}
        overflow_resched: list[dict[str, Any]] = list(to_reschedule)

        for s in sorted(current_sessions, key=lambda x: x.date):
            if s.focus == Focus.REST:
                continue
            fit = fitting.get(s.date)
            if fit is None:
                # Date became unavailable -> reschedule it
                overflow_resched.append(
                    {
                        "focus": s.focus.value,
                        "muscle_groups": [m.value for m in s.muscle_groups],
                        "duration_min": s.duration_min,
                    }
                )
                continue

            st, max_dur = fit
            new_dur = min(s.duration_min, max_dur)
            cap = date_caps.get(s.date, Intensity.HIGH)
            new_intensity = (
                cap if INTENSITY_ORDER[s.intensity] > INTENSITY_ORDER[cap] else s.intensity
            )
            avoid = avoid_by_date.get(s.date, set())

            new_muscles = list(s.muscle_groups)
            new_focus = s.focus
            if any(m in avoid for m in new_muscles) or (
                MuscleGroup.FULL_BODY in new_muscles and avoid
            ):
                safe_mg = _pick_safe_muscle(s.date, 0, avoid, hard_muscles_by_date)
                new_muscles = [safe_mg]
                new_focus = _FOCUS_FOR_MUSCLE[safe_mg]

            new_exercises: list[ExerciseEntry] = []
            for ex in s.exercises:
                bad_eq = ex.equipment_required not in allowed_eq
                bad_rst = any(term in ex.name.lower() for term in restricted_terms)
                bad_mg = ex.muscle_group in avoid or ex.muscle_group not in new_muscles
                if bad_eq or bad_rst or bad_mg:
                    target_mg = new_muscles[0] if new_muscles else MuscleGroup.CORE
                    new_exercises.append(
                        _pick_exercise(
                            target_mg,
                            allowed_eq,
                            restricted_terms,
                            sets=ex.sets,
                            reps=ex.reps or 10,
                        )
                    )
                else:
                    new_exercises.append(ex)

            updated = s.model_copy(
                update={
                    "start_time": st,
                    "duration_min": new_dur,
                    "focus": new_focus,
                    "intensity": new_intensity,
                    "muscle_groups": new_muscles,
                    "exercises": new_exercises,
                }
            )
            kept.append(updated)
            occupied.add(s.date)
            if new_intensity in (Intensity.MODERATE, Intensity.HIGH):
                hard_muscles_by_date[s.date] = set(new_muscles)

        # Place sessions needing rescheduling on free fitting allowed dates
        free_dates = [d for d in sorted(fitting.keys()) if d not in occupied]
        for idx, item in enumerate(overflow_resched):
            if not free_dates:
                break
            target_d = free_dates.pop(0)
            st, max_dur = fitting[target_d]
            avoid = avoid_by_date.get(target_d, set())
            mg = _pick_safe_muscle(target_d, idx, avoid, hard_muscles_by_date)
            cap = date_caps.get(target_d, Intensity.HIGH)
            intensity = (
                Intensity.MODERATE
                if INTENSITY_ORDER[Intensity.MODERATE] <= INTENSITY_ORDER[cap]
                else cap
            )
            ex = _pick_exercise(mg, allowed_eq, restricted_terms)
            kept.append(
                Session(
                    date=target_d,
                    start_time=st,
                    duration_min=min(int(item.get("duration_min", 45)), max_dur),
                    focus=_FOCUS_FOR_MUSCLE[mg],
                    intensity=intensity,
                    muscle_groups=[mg],
                    exercises=[ex],
                )
            )
            occupied.add(target_d)
            if intensity in (Intensity.MODERATE, Intensity.HIGH):
                hard_muscles_by_date[target_d] = {mg}

        kept.sort(key=lambda s: (s.date, s.start_time))

        # Deliberate violation on attempt 1 with prob 0.2
        if not payload.get("violations") and kept and rng.random() < self._violation_prob:
            if EquipmentType.GYM not in allowed_eq:
                bad_ex = kept[0].exercises[0].model_copy(
                    update={"equipment_required": EquipmentType.GYM}
                )
                kept[0] = kept[0].model_copy(update={"exercises": [bad_ex]})
            else:
                kept[0] = kept[0].model_copy(update={"start_time": time(3, 0)})

        return AdaptedSessionsOutput(sessions=kept).model_dump_json()

    def _handle_context(self, payload: dict[str, Any]) -> str:
        text = str(payload.get("user_text", "")).lower()
        today = date.fromisoformat(payload["today"])
        if "exam" in text:
            return ContextUpdate(
                intent=ChangeIntent.SHORTEN_SESSIONS,
                start_date=DateRef(kind="exact", exact=today),
                end_date=DateRef(kind="exact", exact=today + timedelta(days=4)),
                max_duration_min=20,
            ).model_dump_json()
        if "no squat" in text or "avoid squat" in text:
            return ContextUpdate(
                intent=ChangeIntent.EXERCISE_RESTRICTION,
                restricted_terms=["squat"],
            ).model_dump_json()
        if "bought bands" in text or "add bands" in text:
            return ContextUpdate(
                intent=ChangeIntent.EQUIPMENT_CHANGE,
                add_equipment=[EquipmentType.BANDS],
            ).model_dump_json()
        if "move" in text:
            active_dates = [
                date.fromisoformat(s["date"])
                for s in payload.get("active_sessions", [])
                if date.fromisoformat(s["date"]) >= today
            ]
            if active_dates:
                from_d = active_dates[0]
                to_d = from_d + timedelta(days=1)
                return ContextUpdate(
                    intent=ChangeIntent.MOVE_SESSION,
                    move_from=DateRef(kind="exact", exact=from_d),
                    move_to=DateRef(kind="exact", exact=to_d),
                ).model_dump_json()
        if "strength" in text:
            return ContextUpdate(
                intent=ChangeIntent.GOAL_CHANGE,
                new_goal=GoalType.STRENGTH,
            ).model_dump_json()
        return ContextUpdate(intent=ChangeIntent.OTHER).model_dump_json()

    def _handle_explainer(self, payload: dict[str, Any]) -> str:
        rng = self._rng_provider()
        is_retry = "verification_errors" in payload
        if not is_retry and rng.random() < self._explainer_bad_prob:
            # Invented date -> triggers verification failure & retry/fallback!
            return Explanation(
                summary="Updated your schedule for 2099-01-01.",
                why=["Adjusted your upcoming training."],
                impact="Your plan stays balanced.",
            ).model_dump_json()
        if is_retry and rng.random() < 0.5:
            # Half of retries also fail verification to exercise template fallback!
            return Explanation(
                summary="Still mentioning 2099-01-01.",
                why=["Adjusted your upcoming training."],
                impact="Your plan stays balanced.",
            ).model_dump_json()
        # Grounded explanation using no invented dates/numbers/muscles/exercises
        return Explanation(
            summary="Updated your training plan to match your current constraints.",
            why=["Applied your latest schedule and recovery rules."],
            impact="Your training week stays balanced and safe.",
        ).model_dump_json()


class MaxCallsReached(Exception):
    """Raised in --real-llm mode when --max-calls is reached."""


class CappedRealLLMClient:
    """Wrapper around a real (or test-injected) LLM client enforcing --max-calls."""

    def __init__(self, inner_client: Any, *, max_calls: int) -> None:
        self._inner = inner_client
        self.max_calls = max_calls
        self.total_calls = 0
        self.llm_call_errors = 0
        self.calls_by_agent: dict[str, int] = {
            "planner": 0,
            "adapt_planner": 0,
            "explainer": 0,
        }
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        if self.total_calls >= self.max_calls:
            raise MaxCallsReached(f"Reached max LLM calls limit ({self.max_calls})")
        self.total_calls += 1
        user_content: str = kwargs["messages"][-1]["content"]
        try:
            payload = json.loads(user_content)
        except Exception:
            payload = {}
        if "facts" in payload:
            self.calls_by_agent["explainer"] += 1
        elif "allowed_dates" in payload:
            self.calls_by_agent["adapt_planner"] += 1
        else:
            self.calls_by_agent["planner"] += 1
        try:
            return await self._inner.chat.completions.create(**kwargs)
        except Exception as exc:
            self.llm_call_errors += 1
            raise LLMCallError(str(exc)) from exc
