"""Phase 4A integration and unit tests: availability_confirm, plan generation, /plan, /today."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from conftest import RecordingFakeBot, make_callback_update, make_text_update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.schemas import (
    AvailabilityParse,
    AvailabilitySlot,
    AvailabilityWindow,
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.bot import messages, onboarding
from app.bot.handlers import build_telegram_application, schedule_initial_plan_generation
from app.core.validator import validate_plan
from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    EquipmentItem,
    FitnessLevel,
    Goal,
    PlanStatus,
    WorkoutStatus,
)

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
WEDNESDAY = date(2026, 12, 9)


class _ScriptedGroq:
    """Fake Groq client returning scripted responses in sequence."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))]
        )


def _two_day_plan(week_start: date = MONDAY) -> WeeklyPlan:
    return WeeklyPlan(
        week_start_date=week_start,
        sessions=[
            Session(
                date=week_start,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[
                    ExerciseEntry(
                        name="Push-Up",
                        muscle_group=MuscleGroup.CHEST,
                        equipment_required=EquipmentType.BODYWEIGHT,
                        sets=3,
                        reps=12,
                        rest_sec=60,
                    )
                ],
            ),
            Session(
                date=date.fromordinal(week_start.toordinal() + 2),
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.LOWER,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[
                    ExerciseEntry(
                        name="Air Squat",
                        muscle_group=MuscleGroup.QUADS,
                        equipment_required=EquipmentType.BODYWEIGHT,
                        sets=3,
                        reps=15,
                        rest_sec=60,
                    )
                ],
            ),
        ],
    )


def _two_day_availability_json() -> str:
    return AvailabilityParse(
        windows=[
            AvailabilityWindow(weekday=0, start="07:00", end="08:00"),
            AvailabilityWindow(weekday=2, start="07:00", end="08:00"),
        ],
        needs_clarification=False,
    ).model_dump_json()


@pytest.mark.parametrize(
    ("today_val", "expected_monday"),
    [
        (date(2026, 12, 7), date(2026, 12, 14)),  # Monday -> next Monday (+7)
        (date(2026, 12, 8), date(2026, 12, 14)),  # Tuesday -> next Monday (+6)
        (date(2026, 12, 12), date(2026, 12, 14)),  # Saturday -> +2
        (date(2026, 12, 13), date(2026, 12, 14)),  # Sunday -> tomorrow (+1)
    ],
)
def test_next_monday_after_boundaries(today_val: date, expected_monday: date) -> None:
    assert onboarding.next_monday_after(today_val) == expected_monday
    assert expected_monday.weekday() == 0
    assert expected_monday > today_val


def test_validator_two_sessions_same_day() -> None:
    slots = [
        AvailabilitySlot(weekday=0, start_time=time(7, 0), end_time=time(9, 0)),
        AvailabilitySlot(weekday=2, start_time=time(7, 0), end_time=time(9, 0)),
    ]
    # Pass: one session per date
    assert (
        validate_plan(
            _two_day_plan(MONDAY),
            week_start_date=MONDAY,
            days_per_week=2,
            session_length_min=45,
            slots=slots,
            equipment=[EquipmentType.BODYWEIGHT],
        )
        == []
    )

    # Fail: two sessions on Monday
    two_same_day = WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            _two_day_plan(MONDAY).sessions[0],
            Session(
                date=MONDAY,
                start_time=time(8, 0),
                duration_min=30,
                focus=Focus.CORE,
                intensity=Intensity.LIGHT,
                muscle_groups=[MuscleGroup.CORE],
                exercises=[
                    ExerciseEntry(
                        name="Plank",
                        muscle_group=MuscleGroup.CORE,
                        equipment_required=EquipmentType.BODYWEIGHT,
                        sets=3,
                        duration_sec=45,
                        rest_sec=30,
                    )
                ],
            ),
        ],
    )
    violations = validate_plan(
        two_same_day,
        week_start_date=MONDAY,
        days_per_week=1,
        session_length_min=45,
        slots=slots,
        equipment=[EquipmentType.BODYWEIGHT],
    )
    assert any(v.code == "TWO_SESSIONS_SAME_DAY" for v in violations)


async def test_workout_logs_unique_plan_session_date_constraint(
    db_session: AsyncSession,
) -> None:
    user = await repo.create_user(db_session, telegram_chat_id=60001, timezone="UTC")
    plan = await repo.save_plan_version(
        db_session,
        user_id=user.id,
        version_number=1,
        week_start_date=MONDAY,
        status=PlanStatus.ACTIVE,
        plan_json=_two_day_plan(MONDAY).model_dump(mode="json"),
    )
    await repo.save_workout_log(
        db_session,
        user_id=user.id,
        plan_version_id=plan.id,
        session_date=MONDAY,
        status=WorkoutStatus.DONE,
    )
    await db_session.commit()

    with pytest.raises(IntegrityError):
        await repo.save_workout_log(
            db_session,
            user_id=user.id,
            plan_version_id=plan.id,
            session_date=MONDAY,
            status=WorkoutStatus.MISSED,
        )
    await db_session.rollback()


async def test_availability_confirm_reenter_looks_right_and_resume(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    chat_id = 60002
    fake_groq = _ScriptedGroq([_two_day_availability_json(), _two_day_availability_json()])
    bot1 = RecordingFakeBot()
    app1 = build_telegram_application(
        bot=bot1,
        session_factory=db_session_factory,
        default_timezone="UTC",
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
    )
    await app1.initialize()
    try:
        # Seed user at busy_times with days=2, session_length=45
        async with db_session_factory() as session:
            user = await repo.create_user(
                session,
                telegram_chat_id=chat_id,
                timezone="UTC",
                onboarding_step=onboarding.STEP_BUSY_TIMES,
            )
            await repo.save_profile(
                session,
                user.id,
                goal=Goal.STRENGTH,
                level=FitnessLevel.BEGINNER,
                days_per_week=2,
                session_length_min=45,
            )
            await session.commit()

        # Submit busy times -> moves to availability_confirm
        await app1.process_update(
            make_text_update(bot1, chat_id, "Free Mon and Wed 7-8am", update_id=1)
        )
        assert "Monday: 07:00-08:00" in bot1.sent_messages[-1]["text"]

        # Tap Re-enter -> deletes onboarding rows and returns to busy_times
        await app1.process_update(
            make_callback_update(
                bot1, chat_id, "ob:availability_confirm:reenter", update_id=2, callback_id="c2"
            )
        )
        assert bot1.sent_messages[-1]["text"] == messages.QUESTION_BUSY_TIMES
        async with db_session_factory() as session:
            u = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert u is not None and u.onboarding_step == onboarding.STEP_BUSY_TIMES
            assert await repo.list_availability_rules(session, u.id) == []

        # Submit busy times again -> back to availability_confirm
        await app1.process_update(
            make_text_update(bot1, chat_id, "Free Mon and Wed 7-8am", update_id=3)
        )
    finally:
        await app1.shutdown()

    # Resume with fresh Application at availability_confirm -> rebuilds from DB rows
    bot2 = RecordingFakeBot()
    app2 = build_telegram_application(
        bot=bot2,
        session_factory=db_session_factory,
        default_timezone="UTC",
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
    )
    await app2.initialize()
    try:
        await app2.process_update(make_text_update(bot2, chat_id, "/start", update_id=4))
        assert "Monday: 07:00-08:00" in bot2.sent_messages[-1]["text"]
        assert "Wednesday: 07:00-08:00" in bot2.sent_messages[-1]["text"]

        # Tap Looks right -> advances to limitations
        await app2.process_update(
            make_callback_update(
                bot2, chat_id, "ob:availability_confirm:confirm", update_id=5, callback_id="c5"
            )
        )
        assert bot2.sent_messages[-1]["text"] == messages.QUESTION_LIMITATIONS
    finally:
        await app2.shutdown()

    async with db_session_factory() as session:
        u = await repo.get_user_by_telegram_chat_id(session, chat_id)
        assert u is not None and u.onboarding_step == onboarding.STEP_LIMITATIONS


async def test_confirm_twice_creates_one_plan_and_approve_change_details(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    chat_id = 60003
    fake_groq = _ScriptedGroq(
        [_two_day_plan(MONDAY).model_dump_json(), _two_day_plan(MONDAY).model_dump_json()]
    )
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
        now_fn=lambda tz: datetime(2026, 12, 3, 10, 0, tzinfo=ZoneInfo(tz)),
    )
    await ptb_app.initialize()
    try:
        async with db_session_factory() as session:
            user = await repo.create_user(
                session,
                telegram_chat_id=chat_id,
                timezone="UTC",
                onboarding_step=onboarding.STEP_SUMMARY,
            )
            await repo.save_profile(
                session,
                user.id,
                goal=Goal.STRENGTH,
                level=FitnessLevel.BEGINNER,
                age=25,
                days_per_week=2,
                session_length_min=45,
                limitations_text="None",
                reminder_time=time(7, 30),
            )
            await repo.replace_user_equipment(session, user.id, [EquipmentItem.BODYWEIGHT])
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=0,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=2,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await session.commit()
            user_id = user.id

        # Tap Confirm and also simulate a second concurrent generation trigger
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:summary:confirm", update_id=1, callback_id="c1"
            )
        )
        t2 = schedule_initial_plan_generation(ptb_app, fake_bot, chat_id, user_id)
        await asyncio.gather(*list(ptb_app.bot_data["background_tasks"]), t2)

        async with db_session_factory() as session:
            plans = await repo.list_plan_versions(session, user_id)
            assert len(plans) == 1
            plan_row = plans[0]
            assert plan_row.version_number == 1
            assert plan_row.status == PlanStatus.PENDING_APPROVAL
            assert plan_row.created_by_event == "onboarding_completed"
            plan_id = plan_row.id

        # Change something on pending plan -> asks to tap Looks good first, stays pending_approval
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, f"plan:change:{plan_id}", update_id=2, callback_id="p-chg"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.PLAN_APPROVE_FIRST_TEXT

        # View details -> sends one message per training session (2 sessions)
        sent_before = len(fake_bot.sent_messages)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, f"plan:details:{plan_id}", update_id=3, callback_id="p-det"
            )
        )
        assert len(fake_bot.sent_messages) - sent_before == 2
        assert "Push-Up" in fake_bot.sent_messages[-2]["text"]
        assert "Air Squat" in fake_bot.sent_messages[-1]["text"]

        # Looks good -> activates plan
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, f"plan:approve:{plan_id}", update_id=4, callback_id="p-ok"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.PLAN_APPROVED_TEXT

        # Stale Looks good -> alert, changes nothing
        sent_before_stale = len(fake_bot.sent_messages)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, f"plan:approve:{plan_id}", update_id=5, callback_id="p-stale"
            )
        )
        assert len(fake_bot.sent_messages) == sent_before_stale
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        plan_row = await repo.get_plan_version_by_id(session, plan_id)
        assert plan_row is not None and plan_row.status == PlanStatus.ACTIVE


async def test_generation_failure_saves_nothing_and_try_again_succeeds(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    chat_id = 60004
    fake_groq = _ScriptedGroq(
        [TimeoutError("groq down"), _two_day_plan(MONDAY).model_dump_json()]
    )
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
        now_fn=lambda tz: datetime(2026, 12, 3, 10, 0, tzinfo=ZoneInfo(tz)),
    )
    await ptb_app.initialize()
    try:
        async with db_session_factory() as session:
            user = await repo.create_user(
                session,
                telegram_chat_id=chat_id,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            await repo.save_profile(
                session,
                user.id,
                goal=Goal.STRENGTH,
                level=FitnessLevel.BEGINNER,
                days_per_week=2,
                session_length_min=45,
            )
            await repo.replace_user_equipment(session, user.id, [EquipmentItem.BODYWEIGHT])
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=0,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=2,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await session.commit()
            user_id = user.id

        task = schedule_initial_plan_generation(ptb_app, fake_bot, chat_id, user_id)
        await task

        assert fake_bot.sent_messages[-1]["text"] == messages.PLAN_GENERATION_FAILED_TEXT
        async with db_session_factory() as session:
            assert await repo.list_plan_versions(session, user_id) == []

        # Tap Try again -> succeeds and saves version 1
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "plan:retry:0", update_id=2, callback_id="retry-1"
            )
        )
        await asyncio.gather(*list(ptb_app.bot_data["background_tasks"]))

        async with db_session_factory() as session:
            plans = await repo.list_plan_versions(session, user_id)
            assert len(plans) == 1
            assert plans[0].status == PlanStatus.PENDING_APPROVAL
    finally:
        await ptb_app.shutdown()


async def test_today_and_plan_commands_across_all_states(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    chat_id = 60005
    current_date = [date(2026, 12, 3)]  # Before plan week
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=lambda tz: datetime(
            current_date[0].year,
            current_date[0].month,
            current_date[0].day,
            9,
            0,
            tzinfo=ZoneInfo(tz),
        ),
    )
    await ptb_app.initialize()
    try:
        async with db_session_factory() as session:
            user = await repo.create_user(
                session,
                telegram_chat_id=chat_id,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            await session.commit()
            user_id = user.id

        # 1. No plan yet: /plan offers Create my plan, /today says no plan
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/plan", update_id=1))
        assert fake_bot.sent_messages[-1]["text"] == messages.NO_PLAN_YET_TEXT
        markup = fake_bot.sent_messages[-1]["reply_markup"]
        assert any(
            btn.text == "Create my plan"
            for row in markup.inline_keyboard
            for btn in row
        )

        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/today", update_id=2))
        assert fake_bot.sent_messages[-1]["text"] == messages.NO_PLAN_YET_TEXT

        # 2. Seed a pending_approval plan for week of Monday 2026-12-07
        async with db_session_factory() as session:
            plan_row = await repo.save_plan_version(
                session,
                user_id=user_id,
                version_number=1,
                week_start_date=MONDAY,
                status=PlanStatus.PENDING_APPROVAL,
                plan_json=_two_day_plan(MONDAY).model_dump(mode="json"),
            )
            await session.commit()
            plan_id = plan_row.id

        # /plan shows pending plan with approval buttons
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/plan", update_id=3))
        assert "Pending approval" in fake_bot.sent_messages[-1]["text"]

        # /today outside plan week + pending note
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/today", update_id=4))
        assert "outside your current plan week" in fake_bot.sent_messages[-1]["text"]
        assert "awaiting your approval" in fake_bot.sent_messages[-1]["text"]

        # Activate plan
        async with db_session_factory() as session:
            await repo.update_plan_version_status(session, plan_id, PlanStatus.ACTIVE)
            await session.commit()

        # /today on training day (Monday)
        current_date[0] = MONDAY
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/today", update_id=5))
        assert "Upper at 07:00 (45 min)" in fake_bot.sent_messages[-1]["text"]
        assert "awaiting your approval" not in fake_bot.sent_messages[-1]["text"]

        # /today on rest day (Tuesday)
        current_date[0] = TUESDAY
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/today", update_id=6))
        assert "rest day" in fake_bot.sent_messages[-1]["text"].lower()

        # /plan shows active plan
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/plan", update_id=7))
        assert "Active" in fake_bot.sent_messages[-1]["text"]
    finally:
        await ptb_app.shutdown()


def test_format_session_details_splits_over_4000_chars() -> None:
    many_exercises = [
        ExerciseEntry(
            name=f"Very Descriptive Exercise Name Number {i:03d} With Extra Detail",
            muscle_group=MuscleGroup.CHEST,
            equipment_required=EquipmentType.BODYWEIGHT,
            sets=3,
            reps=12,
            rest_sec=60,
            notes="Keep elbows tucked and control the eccentric phase slowly.",
        )
        for i in range(60)
    ]
    sess = Session(
        date=MONDAY,
        start_time=time(7, 0),
        duration_min=45,
        focus=Focus.UPPER,
        intensity=Intensity.MODERATE,
        muscle_groups=[MuscleGroup.CHEST],
        exercises=many_exercises,
    )
    chunks = messages.format_session_details(sess)
    assert len(chunks) > 1
    assert all(len(c) <= 4000 for c in chunks)
