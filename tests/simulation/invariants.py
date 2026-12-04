"""Phase 8 simulation invariant checker (all 11 invariants) and validation tracker."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents import planner_agent
from app.agents.schemas import WeeklyPlan
from app.bot import handlers, messages
from app.core import validator
from app.db import repositories as repo
from app.db.models import (
    ChangeLog,
    Event,
    PlanStatus,
    PlanVersion,
    UserDecision,
    WorkoutLog,
    WorkoutStatus,
)
from app.orchestrator import graph

_TECH_FAILURE_MESSAGES: frozenset[str] = frozenset(
    {
        messages.ADAPTATION_ERROR_UNCHANGED_TEXT,
        messages.PLAN_GENERATION_FAILED_TEXT,
        messages.WEEKLY_REVIEW_FAILED_TEXT,
    }
)


def plan_json_hash(plan_json: dict[str, Any]) -> str:
    """Return a canonical SHA-256 hash of a WeeklyPlan JSON dict."""
    canonical = json.dumps(plan_json, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ValidationTracker:
    """Wraps validate_plan and save_plan_version to verify invariant 2 and track attempts."""

    def __init__(self) -> None:
        self.validated_hashes: set[str] = set()
        self.unvalidated_saves: list[str] = []
        self.validate_calls: int = 0
        self.validate_passes: int = 0
        self.attempt_sequences: list[int] = []
        self._current_attempts: int = 0

    @contextmanager
    def active(self):
        orig_validate = validator.validate_plan
        orig_save = repo.save_plan_version
        tracker = self

        def _wrapped_validate(plan: WeeklyPlan, *args: Any, **kwargs: Any):
            tracker.validate_calls += 1
            tracker._current_attempts += 1
            violations = orig_validate(plan, *args, **kwargs)
            if not violations:
                tracker.validate_passes += 1
                tracker.validated_hashes.add(plan_json_hash(plan.model_dump(mode="json")))
                tracker.attempt_sequences.append(tracker._current_attempts)
                tracker._current_attempts = 0
            return violations

        async def _wrapped_save(
            session: AsyncSession,
            *,
            user_id: int,
            version_number: int,
            week_start_date: Any,
            status: PlanStatus,
            plan_json: dict[str, Any],
            created_by_event: str | None = None,
        ) -> PlanVersion:
            h = plan_json_hash(plan_json)
            if h not in tracker.validated_hashes:
                tracker.unvalidated_saves.append(
                    f"Invariant 2: plan_version v{version_number} for user_id={user_id} "
                    f"(week={week_start_date}, event={created_by_event}) "
                    "saved without passing validate_plan"
                )
            return await orig_save(
                session,
                user_id=user_id,
                version_number=version_number,
                week_start_date=week_start_date,
                status=status,
                plan_json=plan_json,
                created_by_event=created_by_event,
            )

        validator.validate_plan = _wrapped_validate  # type: ignore[assignment]
        planner_agent.validate_plan = _wrapped_validate  # type: ignore[assignment]
        graph.validate_plan = _wrapped_validate  # type: ignore[assignment]
        handlers.validate_plan = _wrapped_validate  # type: ignore[assignment]
        repo.save_plan_version = _wrapped_save  # type: ignore[assignment]
        try:
            yield self
        finally:
            validator.validate_plan = orig_validate  # type: ignore[assignment]
            planner_agent.validate_plan = orig_validate  # type: ignore[assignment]
            graph.validate_plan = orig_validate  # type: ignore[assignment]
            handlers.validate_plan = orig_validate  # type: ignore[assignment]
            repo.save_plan_version = orig_save  # type: ignore[assignment]


def _is_training_proactive_message(text: str) -> bool:
    """Return True for check-in, session prompt, or weekly review messages."""
    lower = text.lower()
    return (
        lower.startswith("good morning!")
        or "how did today's" in lower
        or lower.startswith("weekly review")
        or lower.startswith("next week's plan")
        or "next week's plan is still waiting" in lower
    )


async def check_all_invariants(
    session: AsyncSession,
    *,
    mode: str,
    bot_messages: list[tuple[datetime, int, str, Any]],
    validation_tracker: ValidationTracker,
    pause_intervals_by_chat: dict[int, list[tuple[datetime, datetime | None]]],
    safety_flag_checks: list[dict[str, Any]],
    workout_log_snapshots: dict[int, dict[str, Any]],
    check_end_of_run: bool = False,
) -> list[str]:
    """Run all 11 Phase 8 invariants and return a list of violation descriptions."""
    violations: list[str] = []

    plan_rows = list(
        (await session.execute(select(PlanVersion).order_by(PlanVersion.id.asc()))).scalars().all()
    )
    change_rows = list(
        (await session.execute(select(ChangeLog).order_by(ChangeLog.id.asc()))).scalars().all()
    )
    event_rows = list(
        (await session.execute(select(Event).order_by(Event.id.asc()))).scalars().all()
    )
    log_rows = list(
        (await session.execute(select(WorkoutLog).order_by(WorkoutLog.id.asc()))).scalars().all()
    )

    # Invariant 1: At most one active plan version per user per week_start_date
    active_by_user_week: dict[tuple[int, Any], list[int]] = defaultdict(list)
    plans_by_id: dict[int, PlanVersion] = {}
    plans_by_user: dict[int, list[PlanVersion]] = defaultdict(list)
    for p in plan_rows:
        plans_by_id[p.id] = p
        plans_by_user[p.user_id].append(p)
        if p.status == PlanStatus.ACTIVE:
            active_by_user_week[(p.user_id, p.week_start_date)].append(p.id)
    for (uid, wstart), ids in active_by_user_week.items():
        if len(ids) > 1:
            violations.append(
                f"Invariant 1: user_id={uid} has {len(ids)} active plans for week {wstart}: {ids}"
            )

    # Invariant 2: Every saved plan version was validated first
    violations.extend(validation_tracker.unvalidated_saves)

    # Invariant 3: version_number strictly increases with creation order per user
    for uid, plist in plans_by_user.items():
        prev_v = 0
        for p in plist:
            if p.version_number <= prev_v:
                violations.append(
                    f"Invariant 3: user_id={uid} version_number did not strictly increase "
                    f"(id={p.id}, v={p.version_number}, prev={prev_v})"
                )
            prev_v = p.version_number

    # Invariant 4: At most one workout_missed event per (plan_version_id, date)
    missed_keys: dict[tuple[Any, Any], list[int]] = defaultdict(list)
    for ev in event_rows:
        if ev.type == "workout_missed" and isinstance(ev.payload_json, dict):
            key = (ev.payload_json.get("plan_version_id"), ev.payload_json.get("session_date"))
            missed_keys[key].append(ev.id)
    for key, ids in missed_keys.items():
        if len(ids) > 1:
            violations.append(
                f"Invariant 4: duplicate workout_missed events for {key}: {ids}"
            )

    # Invariant 5: At end of run, no event has processed = false
    if check_end_of_run:
        unprocessed = [ev.id for ev in event_rows if not ev.processed]
        if unprocessed:
            violations.append(
                f"Invariant 5: unprocessed events remaining at end of run: {unprocessed}"
            )

    # Invariant 6: No check-in, session prompt or weekly message during a pause interval
    # Invariant 7: Every sent message <= 4096 chars; every callback data <= 64 bytes
    # Invariant 11 (messages part): In fake mode, zero technical-failure user messages
    for sim_ts, chat_id, text, reply_markup in bot_messages:
        if len(text) > 4096:
            violations.append(
                f"Invariant 7: message to chat_id={chat_id} length {len(text)} > 4096"
            )
        if reply_markup is not None and hasattr(reply_markup, "inline_keyboard"):
            for row in reply_markup.inline_keyboard:
                for btn in row:
                    cb = getattr(btn, "callback_data", None)
                    if cb is not None and len(cb.encode("utf-8")) > 64:
                        violations.append(
                            f"Invariant 7: callback_data {cb!r} exceeds 64 bytes"
                        )
        if _is_training_proactive_message(text):
            for p_start, p_end in pause_intervals_by_chat.get(chat_id, []):
                if sim_ts >= p_start and (p_end is None or sim_ts < p_end):
                    violations.append(
                        f"Invariant 6: proactive message sent to paused chat_id={chat_id} "
                        f"at {sim_ts.isoformat()}"
                    )
        if mode == "fake" and text in _TECH_FAILURE_MESSAGES:
            violations.append(
                f"Invariant 11: technical-failure message sent to chat_id={chat_id}: {text!r}"
            )

    # Invariant 8: Safety-flagged message caused 0 fake LLM calls and 0 orchestrator runs
    for chk in safety_flag_checks:
        if chk["llm_delta"] != 0 or chk["orch_delta"] != 0:
            violations.append(
                f"Invariant 8: safety-flagged message for chat_id={chk['chat_id']} caused "
                f"llm_delta={chk['llm_delta']}, orch_delta={chk['orch_delta']}"
            )

    # Invariant 9: change_logs references & decision matches target version status
    for cl in change_rows:
        to_v = plans_by_id.get(cl.to_version_id)
        if to_v is None or to_v.user_id != cl.user_id:
            violations.append(
                f"Invariant 9: change_log id={cl.id} to_version_id={cl.to_version_id} "
                "missing or wrong user"
            )
            continue
        if cl.from_version_id is not None:
            from_v = plans_by_id.get(cl.from_version_id)
            if from_v is None or from_v.user_id != cl.user_id:
                violations.append(
                    f"Invariant 9: change_log id={cl.id} from_version_id={cl.from_version_id} "
                    "missing or wrong user"
                )
        dec = cl.user_decision
        st = to_v.status
        valid_match = (
            (dec == UserDecision.REJECTED and st == PlanStatus.REJECTED)
            or (
                dec in (UserDecision.ACCEPTED, UserDecision.AUTO_APPLIED)
                and st in (PlanStatus.ACTIVE, PlanStatus.SUPERSEDED)
            )
            or (dec == UserDecision.PENDING and st == PlanStatus.PENDING_APPROVAL)
            or (dec == UserDecision.UNDONE and st == PlanStatus.SUPERSEDED)
        )
        if not valid_match:
            violations.append(
                f"Invariant 9: change_log id={cl.id} decision={dec.value} does not match "
                f"to_version status={st.value}"
            )

    # Invariant 10: No workout_logs row deleted, and no unauthorized edit after creation
    current_log_ids = {row.id for row in log_rows}
    for prev_id in list(workout_log_snapshots.keys()):
        if prev_id not in current_log_ids:
            violations.append(f"Invariant 10: workout_logs id={prev_id} was deleted")
    for row in log_rows:
        snap = workout_log_snapshots.get(row.id)
        if snap is None:
            workout_log_snapshots[row.id] = {
                "user_id": row.user_id,
                "plan_version_id": row.plan_version_id,
                "session_date": row.session_date,
                "status": row.status,
                "rpe": row.rpe,
            }
        else:
            # Only allowed edit in Phase 4B flow: rpe filled in from None on a DONE/PARTIAL log
            immutable_changed = (
                snap["user_id"] != row.user_id
                or snap["plan_version_id"] != row.plan_version_id
                or snap["session_date"] != row.session_date
                or snap["status"] != row.status
            )
            rpe_changed = snap["rpe"] != row.rpe
            allowed_rpe_edit = (
                rpe_changed
                and snap["rpe"] is None
                and row.status in (WorkoutStatus.DONE, WorkoutStatus.PARTIAL)
            )
            if immutable_changed or (rpe_changed and not allowed_rpe_edit):
                violations.append(
                    f"Invariant 10: workout_logs id={row.id} mutated unexpectedly "
                    f"(was {snap}, now status={row.status}, rpe={row.rpe})"
                )
            elif allowed_rpe_edit:
                snap["rpe"] = row.rpe

    # Invariant 11 (events part): In fake mode, zero events carry 'error' key in payload_json
    if mode == "fake":
        for ev in event_rows:
            if isinstance(ev.payload_json, dict) and "error" in ev.payload_json:
                violations.append(
                    f"Invariant 11: event id={ev.id} ({ev.type}) has error in payload_json"
                )

    return violations
