"""Telegram inline keyboard builders for onboarding and plan actions."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from app.agents.schemas import MuscleGroup
from app.bot.messages import EQUIPMENT_LABELS, GOAL_LABELS, LEVEL_LABELS
from app.db.models import EquipmentItem, FitnessLevel, Goal


def _cb(prefix: str, step: str, value: str) -> str:
    data = f"{prefix}:{step}:{value}"
    if len(data.encode("utf-8")) > 64:
        raise ValueError(f"Callback data exceeds 64 bytes: {data!r}")
    return data


def _ob_cb(step: str, value: str) -> str:
    return _cb("ob", step, value)


def _plan_cb(action: str, plan_version_id: int) -> str:
    return _cb("plan", action, str(plan_version_id))


def goal_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton(GOAL_LABELS[goal], callback_data=_ob_cb("goal", goal.value))]
            for goal in (
                Goal.FAT_LOSS,
                Goal.MUSCLE_GAIN,
                Goal.STRENGTH,
                Goal.GENERAL_FITNESS,
            )
        ]
    )


def level_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    LEVEL_LABELS[level], callback_data=_ob_cb("level", level.value)
                )
            ]
            for level in (
                FitnessLevel.BEGINNER,
                FitnessLevel.INTERMEDIATE,
                FitnessLevel.ADVANCED,
            )
        ]
    )


def equipment_keyboard(selected: Collection[EquipmentItem]) -> InlineKeyboardMarkup:
    selected_set = set(selected)
    rows: list[list[InlineKeyboardButton]] = []
    for item in (
        EquipmentItem.GYM,
        EquipmentItem.DUMBBELLS,
        EquipmentItem.BANDS,
        EquipmentItem.BODYWEIGHT,
    ):
        prefix = "✅ " if item in selected_set else ""
        rows.append(
            [
                InlineKeyboardButton(
                    f"{prefix}{EQUIPMENT_LABELS[item]}",
                    callback_data=_ob_cb("equipment", item.value),
                )
            ]
        )
    rows.append([InlineKeyboardButton("Done", callback_data=_ob_cb("equipment", "done"))])
    return InlineKeyboardMarkup(rows)


def days_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(str(day), callback_data=_ob_cb("days", str(day)))
                for day in (2, 3, 4, 5)
            ]
        ]
    )


def session_length_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    f"{minutes} min", callback_data=_ob_cb("session_length", str(minutes))
                )
                for minutes in (30, 45, 60)
            ]
        ]
    )


def availability_confirm_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Looks right", callback_data=_ob_cb("availability_confirm", "confirm")
                ),
                InlineKeyboardButton(
                    "Re-enter", callback_data=_ob_cb("availability_confirm", "reenter")
                ),
            ]
        ]
    )


def limitations_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("None", callback_data=_ob_cb("limitations", "none"))]]
    )


def medical_gate_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "I have medical clearance, continue",
                    callback_data=_ob_cb("medical_gate", "continue"),
                )
            ],
            [
                InlineKeyboardButton(
                    "Stop for now",
                    callback_data=_ob_cb("medical_gate", "stop"),
                )
            ],
        ]
    )


def summary_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Confirm", callback_data=_ob_cb("summary", "confirm")),
                InlineKeyboardButton("Start over", callback_data=_ob_cb("summary", "restart")),
            ]
        ]
    )


def plan_approval_keyboard(plan_version_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Looks good", callback_data=_plan_cb("approve", plan_version_id)
                ),
                InlineKeyboardButton(
                    "Change something", callback_data=_plan_cb("change", plan_version_id)
                ),
            ],
            [
                InlineKeyboardButton(
                    "View details", callback_data=_plan_cb("details", plan_version_id)
                )
            ],
        ]
    )


def plan_active_keyboard(plan_version_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Change something", callback_data=_plan_cb("change", plan_version_id)
                ),
                InlineKeyboardButton(
                    "View details", callback_data=_plan_cb("details", plan_version_id)
                ),
            ]
        ]
    )


def plan_retry_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Try again", callback_data=_plan_cb("retry", 0))]]
    )


def plan_create_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Create my plan", callback_data=_plan_cb("create", 0))]]
    )


def _ci_cb(step: str, checkin_date: date, value: str) -> str:
    data = f"ci:{step}:{checkin_date.isoformat()}:{value}"
    if len(data.encode("utf-8")) > 64:
        raise ValueError(f"Callback data exceeds 64 bytes: {data!r}")
    return data


def _sl_cb(step: str, plan_version_id: int, session_date: date, value: str) -> str:
    data = f"sl:{step}:{plan_version_id}:{session_date.isoformat()}:{value}"
    if len(data.encode("utf-8")) > 64:
        raise ValueError(f"Callback data exceeds 64 bytes: {data!r}")
    return data


CHECKIN_MUSCLE_GROUPS: tuple[MuscleGroup, ...] = tuple(
    m for m in MuscleGroup if m != MuscleGroup.FULL_BODY
)


def checkin_mood_keyboard(checkin_date: date) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Great", callback_data=_ci_cb("mood", checkin_date, "great")),
                InlineKeyboardButton("Okay", callback_data=_ci_cb("mood", checkin_date, "okay")),
                InlineKeyboardButton(
                    "Tired/Sore", callback_data=_ci_cb("mood", checkin_date, "tired_sore")
                ),
            ]
        ]
    )


def checkin_muscles_keyboard(
    checkin_date: date, selected: Collection[str]
) -> InlineKeyboardMarkup:
    selected_set = set(selected)
    rows: list[list[InlineKeyboardButton]] = []
    current_row: list[InlineKeyboardButton] = []
    for muscle in CHECKIN_MUSCLE_GROUPS:
        prefix = "✅ " if muscle.value in selected_set else ""
        label = f"{prefix}{muscle.value.replace('_', ' ').title()}"
        current_row.append(
            InlineKeyboardButton(label, callback_data=_ci_cb("muscles", checkin_date, muscle.value))
        )
        if len(current_row) == 2:
            rows.append(current_row)
            current_row = []
    if current_row:
        rows.append(current_row)
    rows.append(
        [InlineKeyboardButton("Done", callback_data=_ci_cb("muscles", checkin_date, "done"))]
    )
    return InlineKeyboardMarkup(rows)


def checkin_soreness_keyboard(checkin_date: date) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    str(level), callback_data=_ci_cb("soreness", checkin_date, str(level))
                )
                for level in range(1, 6)
            ]
        ]
    )


def checkin_sleep_keyboard(checkin_date: date) -> InlineKeyboardMarkup:
    options = (
        ("Under 5h", "4.5"),
        ("5 to 6h", "5.5"),
        ("6 to 7h", "6.5"),
        ("7 to 8h", "7.5"),
        ("Over 8h", "8.5"),
    )
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton(label, callback_data=_ci_cb("sleep", checkin_date, val))]
            for label, val in options
        ]
    )


def session_log_status_keyboard(
    plan_version_id: int, session_date: date
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Done", callback_data=_sl_cb("status", plan_version_id, session_date, "done")
                ),
                InlineKeyboardButton(
                    "Skipped",
                    callback_data=_sl_cb("status", plan_version_id, session_date, "skipped"),
                ),
                InlineKeyboardButton(
                    "Partially",
                    callback_data=_sl_cb("status", plan_version_id, session_date, "partial"),
                ),
            ]
        ]
    )


def session_log_rpe_keyboard(
    plan_version_id: int, session_date: date
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    str(rpe), callback_data=_sl_cb("rpe", plan_version_id, session_date, str(rpe))
                )
                for rpe in range(1, 6)
            ],
            [
                InlineKeyboardButton(
                    str(rpe), callback_data=_sl_cb("rpe", plan_version_id, session_date, str(rpe))
                )
                for rpe in range(6, 11)
            ],
        ]
    )


def session_log_weights_keyboard(
    plan_version_id: int, session_date: date
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Yes", callback_data=_sl_cb("weights", plan_version_id, session_date, "yes")
                ),
                InlineKeyboardButton(
                    "Skip", callback_data=_sl_cb("weights", plan_version_id, session_date, "skip")
                ),
            ]
        ]
    )


def session_log_exercise_keyboard(
    plan_version_id: int, session_date: date
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Skip this exercise",
                    callback_data=_sl_cb("ex", plan_version_id, session_date, "skip"),
                ),
                InlineKeyboardButton(
                    "Stop logging",
                    callback_data=_sl_cb("ex", plan_version_id, session_date, "stop"),
                ),
            ]
        ]
    )


def change_proposal_keyboard(change_log_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Accept", callback_data=_cb("chg", "accept", str(change_log_id))
                ),
                InlineKeyboardButton(
                    "Keep original", callback_data=_cb("chg", "keep", str(change_log_id))
                ),
            ]
        ]
    )


def safety_resume_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("I'm okay to continue", callback_data="safety:resume")]]
    )


def change_something_button_keyboard(plan_version_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Change something", callback_data=_plan_cb("change", plan_version_id)
                )
            ]
        ]
    )


def change_menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("Move a session", callback_data="menu:move")],
            [InlineKeyboardButton("Shorter workouts", callback_data="menu:shorten")],
            [InlineKeyboardButton("Swap an exercise", callback_data="menu:swap")],
            [InlineKeyboardButton("Injury or pain", callback_data="menu:injury")],
            [InlineKeyboardButton("Change my goal", callback_data="menu:goal")],
            [InlineKeyboardButton("Cancel", callback_data="menu:cancel")],
        ]
    )


def change_confirm_keyboard(nonce: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Confirm", callback_data=_cb("ctx", "confirm", nonce)),
                InlineKeyboardButton("Cancel", callback_data=_cb("ctx", "cancel", nonce)),
            ]
        ]
    )


def injury_duration_keyboard(nonce: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("3 days", callback_data=f"inj:3:{nonce}"),
                InlineKeyboardButton("7 days", callback_data=f"inj:7:{nonce}"),
                InlineKeyboardButton("14 days", callback_data=f"inj:14:{nonce}"),
            ],
            [InlineKeyboardButton("Until I tell you", callback_data=f"inj:until:{nonce}")],
            [InlineKeyboardButton("Cancel", callback_data=f"inj:cancel:{nonce}")],
        ]
    )


def guide_dates_keyboard(
    step: str, options: list[tuple[str, str]], nonce: str
) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(label, callback_data=f"g:{step}:{val}:{nonce}")]
        for label, val in options
    ]
    rows.append([InlineKeyboardButton("Cancel", callback_data=f"g:cancel:0:{nonce}")])
    return InlineKeyboardMarkup(rows)


def guide_shorten_duration_keyboard(nonce: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("15 min", callback_data=f"g:sdur:15:{nonce}"),
                InlineKeyboardButton("20 min", callback_data=f"g:sdur:20:{nonce}"),
                InlineKeyboardButton("30 min", callback_data=f"g:sdur:30:{nonce}"),
            ],
            [InlineKeyboardButton("Cancel", callback_data=f"g:cancel:0:{nonce}")],
        ]
    )


def guide_shorten_scope_keyboard(nonce: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Today only", callback_data=f"g:sscope:today:{nonce}"),
                InlineKeyboardButton(
                    "Rest of this week", callback_data=f"g:sscope:week:{nonce}"
                ),
            ],
            [InlineKeyboardButton("Cancel", callback_data=f"g:cancel:0:{nonce}")],
        ]
    )


def guide_exercises_keyboard(
    exercise_names: list[str], nonce: str
) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(name, callback_data=f"g:sex:{idx}:{nonce}")]
        for idx, name in enumerate(exercise_names)
    ]
    rows.append([InlineKeyboardButton("Cancel", callback_data=f"g:cancel:0:{nonce}")])
    return InlineKeyboardMarkup(rows)


def guide_goal_keyboard(nonce: str) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(GOAL_LABELS[g], callback_data=f"g:goal:{g.value}:{nonce}")]
        for g in (Goal.FAT_LOSS, Goal.MUSCLE_GAIN, Goal.STRENGTH, Goal.GENERAL_FITNESS)
    ]
    rows.append([InlineKeyboardButton("Cancel", callback_data=f"g:cancel:0:{nonce}")])
    return InlineKeyboardMarkup(rows)


def restriction_remove_keyboard(restriction_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Remove", callback_data=f"rst:remove:{restriction_id}")]]
    )


def undo_change_keyboard(change_log_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Undo", callback_data=f"undo:{change_log_id}")]]
    )


def history_details_keyboard(change_log_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("Details", callback_data=f"hist:show:{change_log_id}")]]
    )


def weekly_review_keyboard(
    plan_version_id: int, *, allow_repeat: bool = True
) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton("Looks good", callback_data=f"wk:ok:{plan_version_id}")
    ]
    if allow_repeat:
        buttons.append(
            InlineKeyboardButton(
                "Repeat this week", callback_data=f"wk:repeat:{plan_version_id}"
            )
        )
    return InlineKeyboardMarkup([buttons])


def weekly_retry_keyboard(week_start_date: date) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Try again", callback_data=f"wk:retry:{week_start_date.isoformat()}"
                )
            ]
        ]
    )
