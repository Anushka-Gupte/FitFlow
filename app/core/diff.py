"""Deterministic plan diff and change classification (pure code, no LLM)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from app.agents.schemas import Focus, Intensity, PlanChange, PlanDiff, Session, WeeklyPlan
from app.core.rules import AUTO_APPLY_MAX_CHANGE
from app.core.validator import INTENSITY_ORDER, compute_plan_volume

ChangeClassification = Literal["no_change", "auto_apply", "needs_confirmation"]


def _session_signature(session: Session) -> tuple[Focus, frozenset[str]]:
    return (session.focus, frozenset(m.value for m in session.muscle_groups))


def diff_plans(old_plan: WeeklyPlan, new_plan: WeeklyPlan) -> PlanDiff:
    """Compare two WeeklyPlans by date and return structured changes + volume totals."""
    old_by_date: dict[date, Session] = {
        s.date: s for s in old_plan.sessions if s.focus != Focus.REST
    }
    new_by_date: dict[date, Session] = {
        s.date: s for s in new_plan.sessions if s.focus != Focus.REST
    }

    vol_before, _ = compute_plan_volume(old_plan)
    vol_after, _ = compute_plan_volume(new_plan)

    changes: list[PlanChange] = []

    removed_dates = sorted(set(old_by_date) - set(new_by_date))
    added_dates = sorted(set(new_by_date) - set(old_by_date))

    matched_added: set[date] = set()
    matched_removed: set[date] = set()

    for old_d in removed_dates:
        old_sig = _session_signature(old_by_date[old_d])
        for new_d in added_dates:
            if new_d in matched_added:
                continue
            if _session_signature(new_by_date[new_d]) == old_sig:
                matched_removed.add(old_d)
                matched_added.add(new_d)
                changes.append(
                    PlanChange(
                        type="session_moved",
                        date=new_d,
                        from_date=old_d,
                        to_date=new_d,
                        old_value=old_d.isoformat(),
                        new_value=new_d.isoformat(),
                        details=(
                            f"Moved {old_by_date[old_d].focus.value} session from "
                            f"{old_d.isoformat()} to {new_d.isoformat()}"
                        ),
                    )
                )
                break

    for old_d in removed_dates:
        if old_d not in matched_removed:
            changes.append(
                PlanChange(
                    type="session_removed",
                    date=old_d,
                    from_date=old_d,
                    old_value=old_by_date[old_d].focus.value,
                    details=(
                        f"Removed {old_by_date[old_d].focus.value} session on "
                        f"{old_d.isoformat()}"
                    ),
                )
            )

    for new_d in added_dates:
        if new_d not in matched_added:
            changes.append(
                PlanChange(
                    type="session_added",
                    date=new_d,
                    to_date=new_d,
                    new_value=new_by_date[new_d].focus.value,
                    details=(
                        f"Added {new_by_date[new_d].focus.value} session on "
                        f"{new_d.isoformat()}"
                    ),
                )
            )

    common_dates = sorted(set(old_by_date) & set(new_by_date))
    for d in common_dates:
        old_s = old_by_date[d]
        new_s = new_by_date[d]

        if old_s.intensity != new_s.intensity:
            changes.append(
                PlanChange(
                    type="intensity_changed",
                    date=d,
                    old_value=old_s.intensity.value,
                    new_value=new_s.intensity.value,
                    details=(
                        f"Changed intensity on {d.isoformat()} from "
                        f"{old_s.intensity.value} to {new_s.intensity.value}"
                    ),
                )
            )

        if old_s.duration_min != new_s.duration_min:
            changes.append(
                PlanChange(
                    type="duration_changed",
                    date=d,
                    old_value=str(old_s.duration_min),
                    new_value=str(new_s.duration_min),
                    details=(
                        f"Changed duration on {d.isoformat()} from "
                        f"{old_s.duration_min} to {new_s.duration_min} min"
                    ),
                )
            )

        if len(old_s.exercises) == len(new_s.exercises):
            swapped = False
            workload_diff = False
            other_exercise_diff = False
            for old_ex, new_ex in zip(old_s.exercises, new_s.exercises, strict=False):
                if old_ex.name != new_ex.name:
                    if old_ex.muscle_group == new_ex.muscle_group:
                        swapped = True
                        changes.append(
                            PlanChange(
                                type="exercise_swapped",
                                date=d,
                                old_value=old_ex.name,
                                new_value=new_ex.name,
                                details=(
                                    f"Swapped {old_ex.name} -> {new_ex.name} on {d.isoformat()}"
                                ),
                            )
                        )
                    else:
                        other_exercise_diff = True
                elif (
                    old_ex.sets != new_ex.sets
                    or old_ex.reps != new_ex.reps
                    or old_ex.duration_sec != new_ex.duration_sec
                    or old_ex.rest_sec != new_ex.rest_sec
                ):
                    workload_diff = True

            if workload_diff or other_exercise_diff or (
                not swapped and old_s.focus != new_s.focus
            ):
                changes.append(
                    PlanChange(
                        type="workload_changed",
                        date=d,
                        details=f"Adjusted exercises/workload on {d.isoformat()}",
                    )
                )
        else:
            changes.append(
                PlanChange(
                    type="workload_changed",
                    date=d,
                    details=f"Changed exercise list on {d.isoformat()}",
                )
            )

    changed_dates = sorted({c.date for c in changes})
    return PlanDiff(
        changes=changes,
        total_volume_before=vol_before,
        total_volume_after=vol_after,
        changed_dates=changed_dates,
    )


def classify_diff(diff: PlanDiff) -> ChangeClassification:
    """Classify a PlanDiff as no_change, auto_apply, or needs_confirmation."""
    if not diff.changes:
        return "no_change"

    for change in diff.changes:
        if change.type not in AUTO_APPLY_MAX_CHANGE:
            return "needs_confirmation"
        if change.type == "intensity_changed":
            if change.old_value is None or change.new_value is None:
                return "needs_confirmation"
            old_rank = INTENSITY_ORDER[Intensity(change.old_value)]
            new_rank = INTENSITY_ORDER[Intensity(change.new_value)]
            if new_rank >= old_rank:
                return "needs_confirmation"

    return "auto_apply"
