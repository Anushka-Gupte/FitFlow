"""End-to-end onboarding state machine tests using a recording fake Telegram Bot."""

from __future__ import annotations

from datetime import date, datetime, time
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from conftest import RecordingFakeBot, make_callback_update, make_text_update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.schemas import (
    AvailabilityParse,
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
from app.bot.handlers import build_telegram_application
from app.db import repositories as repo
from app.db.models import AvailabilitySource, EquipmentItem, FitnessLevel, Goal


class _DefaultFakeGroq:
    """Fake Groq client returning feasible availability windows and a valid 4-day plan."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        sys_msg = kwargs["messages"][0]["content"]
        if "FREE weekly workout time windows" in sys_msg:
            content = AvailabilityParse(
                windows=[
                    AvailabilityWindow(weekday=0, start="18:00", end="19:30"),
                    AvailabilityWindow(weekday=1, start="18:00", end="19:30"),
                    AvailabilityWindow(weekday=3, start="18:00", end="19:30"),
                    AvailabilityWindow(weekday=5, start="09:00", end="10:30"),
                ],
                needs_clarification=False,
            ).model_dump_json()
        else:
            # Valid 4-day plan for week starting Monday 2026-12-07
            plan = WeeklyPlan(
                week_start_date=date(2026, 12, 7),
                sessions=[
                    Session(
                        date=date(2026, 12, 7),
                        start_time=time(18, 0),
                        duration_min=45,
                        focus=Focus.UPPER,
                        intensity=Intensity.MODERATE,
                        muscle_groups=[MuscleGroup.CHEST],
                        exercises=[
                            ExerciseEntry(
                                name="DB Press",
                                muscle_group=MuscleGroup.CHEST,
                                equipment_required=EquipmentType.DUMBBELLS,
                                sets=3,
                                reps=10,
                                rest_sec=60,
                            )
                        ],
                    ),
                    Session(
                        date=date(2026, 12, 8),
                        start_time=time(18, 0),
                        duration_min=45,
                        focus=Focus.LOWER,
                        intensity=Intensity.MODERATE,
                        muscle_groups=[MuscleGroup.QUADS],
                        exercises=[
                            ExerciseEntry(
                                name="Goblet Squat",
                                muscle_group=MuscleGroup.QUADS,
                                equipment_required=EquipmentType.DUMBBELLS,
                                sets=3,
                                reps=10,
                                rest_sec=60,
                            )
                        ],
                    ),
                    Session(
                        date=date(2026, 12, 10),
                        start_time=time(18, 0),
                        duration_min=45,
                        focus=Focus.PULL,
                        intensity=Intensity.MODERATE,
                        muscle_groups=[MuscleGroup.BACK],
                        exercises=[
                            ExerciseEntry(
                                name="DB Row",
                                muscle_group=MuscleGroup.BACK,
                                equipment_required=EquipmentType.DUMBBELLS,
                                sets=3,
                                reps=10,
                                rest_sec=60,
                            )
                        ],
                    ),
                    Session(
                        date=date(2026, 12, 12),
                        start_time=time(9, 0),
                        duration_min=45,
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
                                rest_sec=45,
                            )
                        ],
                    ),
                ],
            )
            content = plan.model_dump_json()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _fixed_now(tz: str) -> datetime:
    return datetime(2026, 12, 3, 12, 0, tzinfo=ZoneInfo(tz))


def _make_test_app(
    fake_bot: RecordingFakeBot,
    db_session_factory: async_sessionmaker[AsyncSession],
    default_timezone: str = "UTC",
):
    return build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone=default_timezone,
        llm_client=_DefaultFakeGroq(),  # type: ignore[arg-type]
        llm_model="test-model",
        now_fn=_fixed_now,
    )


async def _drive_to_limitations(
    ptb_app,
    fake_bot: RecordingFakeBot,
    chat_id: int,
) -> None:
    """Advance a new user through onboarding up to the limitations prompt."""
    await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/start", update_id=1))
    await ptb_app.process_update(
        make_callback_update(fake_bot, chat_id, "ob:goal:strength", update_id=2, callback_id="c2")
    )
    await ptb_app.process_update(
        make_callback_update(
            fake_bot, chat_id, "ob:level:intermediate", update_id=3, callback_id="c3"
        )
    )
    await ptb_app.process_update(make_text_update(fake_bot, chat_id, "29", update_id=4))
    await ptb_app.process_update(make_text_update(fake_bot, chat_id, "74.5", update_id=5))
    await ptb_app.process_update(make_text_update(fake_bot, chat_id, "178", update_id=6))
    await ptb_app.process_update(
        make_callback_update(
            fake_bot, chat_id, "ob:equipment:dumbbells", update_id=7, callback_id="c7"
        )
    )
    await ptb_app.process_update(
        make_callback_update(fake_bot, chat_id, "ob:equipment:done", update_id=8, callback_id="c8")
    )
    await ptb_app.process_update(
        make_callback_update(fake_bot, chat_id, "ob:days:4", update_id=9, callback_id="c9")
    )
    await ptb_app.process_update(
        make_callback_update(
            fake_bot, chat_id, "ob:session_length:45", update_id=10, callback_id="c10"
        )
    )
    await ptb_app.process_update(
        make_text_update(fake_bot, chat_id, "Busy Mon-Fri 9-6, free evenings", update_id=11)
    )
    await ptb_app.process_update(
        make_callback_update(
            fake_bot,
            chat_id,
            "ob:availability_confirm:confirm",
            update_id=110,
            callback_id="c110",
        )
    )


async def test_full_onboarding_happy_path_and_db_rows(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = _make_test_app(fake_bot, db_session_factory, default_timezone="Asia/Kolkata")
    await ptb_app.initialize()
    try:
        chat_id = 50001
        await _drive_to_limitations(ptb_app, fake_bot, chat_id)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:limitations:none", update_id=12, callback_id="c12"
            )
        )
        await ptb_app.process_update(
            make_text_update(fake_bot, chat_id, "7:30 AM", update_id=13)
        )
        assert "Please review your profile:" in fake_bot.sent_messages[-1]["text"]
        assert "Monday:" in fake_bot.sent_messages[-1]["text"]

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:summary:confirm", update_id=14, callback_id="c14"
            )
        )
        assert any(m["text"] == messages.PLAN_GENERATING_TEXT for m in fake_bot.sent_messages)
        for task in list(ptb_app.bot_data["background_tasks"]):
            await task
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, 50001)
        assert user is not None
        assert user.timezone == "Asia/Kolkata"
        assert user.onboarding_complete is True
        assert user.onboarding_step == onboarding.STEP_DONE

        profile = await repo.get_profile_by_user_id(session, user.id)
        assert profile is not None
        assert profile.goal == Goal.STRENGTH
        assert profile.level == FitnessLevel.INTERMEDIATE
        assert profile.age == 29
        assert profile.weight_kg == 74.5
        assert profile.height_cm == 178.0
        assert profile.days_per_week == 4
        assert profile.session_length_min == 45
        assert profile.busy_times_text == "Busy Mon-Fri 9-6, free evenings"
        assert profile.limitations_text == "None"
        assert profile.medical_clearance is None
        assert profile.reminder_time == time(7, 30)

        equipment = await repo.list_user_equipment(session, user.id)
        assert [row.item for row in equipment] == [EquipmentItem.DUMBBELLS]


async def test_validation_errors_do_not_advance_step(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = _make_test_app(fake_bot, db_session_factory)
    await ptb_app.initialize()
    try:
        chat_id = 50002
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/start", update_id=1))

        # Typing text on a button step must not advance.
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "strength", update_id=2))
        assert fake_bot.sent_messages[-2]["text"] == messages.USE_BUTTONS_ERROR_TEXT
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_GOAL

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:goal:fat_loss", update_id=3, callback_id="c3"
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:level:beginner", update_id=4, callback_id="c4"
            )
        )

        # Invalid age -> error + re-ask, step stays age
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "13", update_id=5))
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_INVALID_AGE
        async with db_session_factory() as session:
            user = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert user is not None and user.onboarding_step == onboarding.STEP_AGE

        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "14", update_id=6))

        # Invalid weight (comma) -> error + re-ask, step stays weight
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "70,5", update_id=7))
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_INVALID_WEIGHT
        async with db_session_factory() as session:
            user = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert user is not None and user.onboarding_step == onboarding.STEP_WEIGHT

        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "70.5", update_id=8))

        # Invalid height -> error + re-ask, step stays height
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "231", update_id=9))
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_INVALID_HEIGHT
        async with db_session_factory() as session:
            user = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert user is not None and user.onboarding_step == onboarding.STEP_HEIGHT

        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "170", update_id=10))
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:bodyweight", update_id=11, callback_id="c11"
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:done", update_id=12, callback_id="c12"
            )
        )
        await ptb_app.process_update(
            make_callback_update(fake_bot, chat_id, "ob:days:3", update_id=13, callback_id="c13")
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:session_length:30", update_id=14, callback_id="c14"
            )
        )
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "   ", update_id=15))
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_EMPTY_TEXT
        await ptb_app.process_update(
            make_text_update(fake_bot, chat_id, "Free mornings", update_id=16)
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                chat_id,
                "ob:availability_confirm:confirm",
                update_id=160,
                callback_id="c160",
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:limitations:none", update_id=17, callback_id="c17"
            )
        )

        # Invalid reminder time ("7 AM" without minutes) -> error + re-ask, step stays reminder_time
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "7 AM", update_id=18))
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_INVALID_REMINDER_TIME
        async with db_session_factory() as session:
            user = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert user is not None and user.onboarding_step == onboarding.STEP_REMINDER_TIME
    finally:
        await ptb_app.shutdown()


async def test_equipment_toggling_and_done_rules(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    await ptb_app.initialize()
    try:
        chat_id = 50003
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/start", update_id=1))
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:goal:muscle_gain", update_id=2, callback_id="c2"
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:level:advanced", update_id=3, callback_id="c3"
            )
        )
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "32", update_id=4))
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "80", update_id=5))
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "180", update_id=6))

        # Done with nothing selected -> error, stays at equipment
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:done", update_id=7, callback_id="c7"
            )
        )
        assert fake_bot.sent_messages[-2]["text"] == messages.ERROR_NO_EQUIPMENT_SELECTED

        # Select gym -> checkmark appears in edited keyboard
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:gym", update_id=8, callback_id="c8"
            )
        )
        edited_markup = fake_bot.edited_markups[-1]["reply_markup"]
        button_texts = [btn.text for row in edited_markup.inline_keyboard for btn in row]
        assert "✅ Gym" in button_texts

        # Deselect gym -> checkmark removed
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:gym", update_id=9, callback_id="c9"
            )
        )
        edited_markup = fake_bot.edited_markups[-1]["reply_markup"]
        button_texts = [btn.text for row in edited_markup.inline_keyboard for btn in row]
        assert "Gym" in button_texts
        assert "✅ Gym" not in button_texts

        # Select bands & dumbbells then Done -> advances to days
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:bands", update_id=10, callback_id="c10"
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:dumbbells", update_id=11, callback_id="c11"
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:equipment:done", update_id=12, callback_id="c12"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_DAYS
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, 50003)
        assert user is not None and user.onboarding_step == onboarding.STEP_DAYS
        items = {row.item for row in await repo.list_user_equipment(session, user.id)}
        assert items == {EquipmentItem.BANDS, EquipmentItem.DUMBBELLS}


async def test_stale_button_changes_nothing(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    await ptb_app.initialize()
    try:
        chat_id = 50004
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/start", update_id=1))
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:goal:strength", update_id=2, callback_id="c2"
            )
        )
        sent_before = len(fake_bot.sent_messages)

        # Tap stale goal button while on level step
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:goal:fat_loss", update_id=3, callback_id="stale-1"
            )
        )
        assert len(fake_bot.sent_messages) == sent_before
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
        assert fake_bot.answered_callbacks[-1]["text"] == messages.STALE_BUTTON_ALERT_TEXT
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, 50004)
        assert user is not None and user.onboarding_step == onboarding.STEP_LEVEL
        profile = await repo.get_profile_by_user_id(session, user.id)
        assert profile is not None and profile.goal == Goal.STRENGTH


async def test_resume_with_fresh_application_and_session(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    chat_id = 50005

    # First server instance progresses to age step
    bot1 = RecordingFakeBot()
    app1 = build_telegram_application(
        bot=bot1,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    await app1.initialize()
    try:
        await app1.process_update(make_text_update(bot1, chat_id, "/start", update_id=1))
        await app1.process_update(
            make_callback_update(bot1, chat_id, "ob:goal:general_fitness", update_id=2)
        )
        await app1.process_update(
            make_callback_update(bot1, chat_id, "ob:level:beginner", update_id=3)
        )
    finally:
        await app1.shutdown()

    # Fresh Application instance simulates server restart
    bot2 = RecordingFakeBot()
    app2 = build_telegram_application(
        bot=bot2,
        session_factory=db_session_factory,
        default_timezone="UTC",
    )
    await app2.initialize()
    try:
        # /start mid-onboarding re-sends the stored step question
        await app2.process_update(make_text_update(bot2, chat_id, "/start", update_id=4))
        assert bot2.sent_messages[-1]["text"] == messages.QUESTION_AGE

        # Answering age continues cleanly to weight
        await app2.process_update(make_text_update(bot2, chat_id, "25", update_id=5))
        assert bot2.sent_messages[-1]["text"] == messages.QUESTION_WEIGHT
    finally:
        await app2.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, chat_id)
        assert user is not None and user.onboarding_step == onboarding.STEP_WEIGHT
        profile = await repo.get_profile_by_user_id(session, user.id)
        assert profile is not None and profile.age == 25


async def test_safety_gate_continue_stop_restart_hearth_and_none(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = _make_test_app(fake_bot, db_session_factory)
    await ptb_app.initialize()
    try:
        # Case A: Red-flag text -> Continue -> medical_clearance=True -> reminder_time
        chat_continue = 50006
        await _drive_to_limitations(ptb_app, fake_bot, chat_continue)
        await ptb_app.process_update(
            make_text_update(fake_bot, chat_continue, "Mild chest pain last year", update_id=20)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.MEDICAL_GATE_TEXT
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                chat_continue,
                "ob:medical_gate:continue",
                update_id=21,
                callback_id="mg-c",
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_REMINDER_TIME

        # Case B: Red-flag text -> Stop for now -> /start clears rows and restarts at goal
        chat_stop = 50007
        await _drive_to_limitations(ptb_app, fake_bot, chat_stop)
        async with db_session_factory() as session:
            stop_user = await repo.get_user_by_telegram_chat_id(session, chat_stop)
            assert stop_user is not None
            await repo.add_availability_rule(
                session,
                user_id=stop_user.id,
                weekday=0,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await session.commit()

        await ptb_app.process_update(
            make_text_update(fake_bot, chat_stop, "Recent knee surgery", update_id=30)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.MEDICAL_GATE_TEXT
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                chat_stop,
                "ob:medical_gate:stop",
                update_id=31,
                callback_id="mg-s",
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.STOPPED_TEXT
        async with db_session_factory() as session:
            stop_user = await repo.get_user_by_telegram_chat_id(session, chat_stop)
            assert stop_user is not None and stop_user.onboarding_step == onboarding.STEP_STOPPED
            stop_profile = await repo.get_profile_by_user_id(session, stop_user.id)
            assert stop_profile is not None and stop_profile.medical_clearance is False

        await ptb_app.process_update(
            make_text_update(fake_bot, chat_stop, "/start", update_id=32)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_GOAL

        # Case C: "hearth" -> no red flag -> reminder_time, medical_clearance stays None
        chat_hearth = 50008
        await _drive_to_limitations(ptb_app, fake_bot, chat_hearth)
        await ptb_app.process_update(
            make_text_update(fake_bot, chat_hearth, "I warm up by the hearth", update_id=40)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_REMINDER_TIME

        # Case D: None button -> stores "None", no gate, medical_clearance stays None
        chat_none = 50009
        await _drive_to_limitations(ptb_app, fake_bot, chat_none)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_none, "ob:limitations:none", update_id=50, callback_id="lim-n"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_REMINDER_TIME
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        u_cont = await repo.get_user_by_telegram_chat_id(session, 50006)
        assert u_cont is not None and u_cont.onboarding_step == onboarding.STEP_REMINDER_TIME
        p_cont = await repo.get_profile_by_user_id(session, u_cont.id)
        assert p_cont is not None and p_cont.medical_clearance is True

        u_stop = await repo.get_user_by_telegram_chat_id(session, 50007)
        assert u_stop is not None and u_stop.onboarding_step == onboarding.STEP_GOAL
        assert await repo.get_profile_by_user_id(session, u_stop.id) is None
        assert await repo.list_user_equipment(session, u_stop.id) == []
        assert await repo.list_availability_rules(session, u_stop.id) == []

        u_hearth = await repo.get_user_by_telegram_chat_id(session, 50008)
        assert u_hearth is not None and u_hearth.onboarding_step == onboarding.STEP_REMINDER_TIME
        p_hearth = await repo.get_profile_by_user_id(session, u_hearth.id)
        assert p_hearth is not None and p_hearth.medical_clearance is None

        u_none = await repo.get_user_by_telegram_chat_id(session, 50009)
        assert u_none is not None and u_none.onboarding_step == onboarding.STEP_REMINDER_TIME
        p_none = await repo.get_profile_by_user_id(session, u_none.id)
        assert p_none is not None
        assert p_none.limitations_text == "None"
        assert p_none.medical_clearance is None


async def test_start_over_clears_three_tables_and_restarts(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = _make_test_app(fake_bot, db_session_factory)
    await ptb_app.initialize()
    try:
        chat_id = 50010
        await _drive_to_limitations(ptb_app, fake_bot, chat_id)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:limitations:none", update_id=12, callback_id="c12"
            )
        )
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "19:05", update_id=13))

        # Seed an availability rule to confirm Start over deletes all 3 tables.
        async with db_session_factory() as session:
            user = await repo.get_user_by_telegram_chat_id(session, chat_id)
            assert user is not None
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=2,
                start_time=time(18, 0),
                end_time=time(19, 0),
                source=AvailabilitySource.ONBOARDING,
            )
            await session.commit()

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:summary:restart", update_id=14, callback_id="c14"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.QUESTION_GOAL
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, 50010)
        assert user is not None
        assert user.onboarding_step == onboarding.STEP_GOAL
        assert user.onboarding_complete is False
        assert await repo.get_profile_by_user_id(session, user.id) is None
        assert await repo.list_user_equipment(session, user.id) == []
        assert await repo.list_availability_rules(session, user.id) == []


async def test_start_for_completed_user_changes_nothing_and_commands_work(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    ptb_app = _make_test_app(fake_bot, db_session_factory)
    await ptb_app.initialize()
    try:
        chat_id = 50011
        await _drive_to_limitations(ptb_app, fake_bot, chat_id)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:limitations:none", update_id=12, callback_id="c12"
            )
        )
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "08:00", update_id=13))
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, chat_id, "ob:summary:confirm", update_id=14, callback_id="c14"
            )
        )
        for task in list(ptb_app.bot_data["background_tasks"]):
            await task

        # /start after completion does not reset anything
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/start", update_id=15))
        assert fake_bot.sent_messages[-1]["text"] == messages.ALREADY_ONBOARDED_TEXT

        # /help and /settings
        await ptb_app.process_update(make_text_update(fake_bot, chat_id, "/help", update_id=16))
        assert fake_bot.sent_messages[-1]["text"] == messages.HELP_TEXT

        await ptb_app.process_update(
            make_text_update(fake_bot, chat_id, "/settings", update_id=17)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.SETTINGS_UNAVAILABLE_TEXT
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        user = await repo.get_user_by_telegram_chat_id(session, 50011)
        assert user is not None
        assert user.onboarding_complete is True
        assert user.onboarding_step == onboarding.STEP_DONE
        profile = await repo.get_profile_by_user_id(session, user.id)
        assert profile is not None and profile.goal == Goal.STRENGTH
