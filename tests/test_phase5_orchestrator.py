"""Phase 5 orchestrator, event dispatch, and Telegram Accept/Keep integration tests."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, time
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from conftest import RecordingFakeBot, make_callback_update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.llm_client import LLMCallError
from app.agents.schemas import (
    AdaptedSessionsOutput,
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
from app.core.rules import MAX_PLANNER_RETRIES
from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    EquipmentItem,
    FitnessLevel,
    Goal,
    Mood,
    PlanStatus,
    UserDecision,
    WorkoutStatus,
)
from app.orchestrator.events import (
    EVENT_LOW_READINESS,
    EVENT_WORKOUT_MISSED,
    EventDispatcher,
)
from app.scheduler.jobs import create_scheduler, session_prompt_job_id

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
WEDNESDAY = date(2026, 12, 9)
THURSDAY = date(2026, 12, 10)
FRIDAY = date(2026, 12, 11)
SATURDAY = date(2026, 12, 12)
SUNDAY = date(2026, 12, 13)


class _FailingExplainerClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        raise LLMCallError("explainer disabled in Phase 5 test")


class _ScriptedGroq:
    def __init__(self, responses: list[str], delay_sec: float = 0.0) -> None:
        self._responses = list(responses)
        self._delay_sec = delay_sec
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._delay_sec:
            await asyncio.sleep(self._delay_sec)
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _ex(
    name: str,
    muscle: MuscleGroup,
    sets: int = 3,
    reps: int = 10,
) -> ExerciseEntry:
    return ExerciseEntry(
        name=name,
        muscle_group=muscle,
        equipment_required=EquipmentType.BODYWEIGHT,
        sets=sets,
        reps=reps,
        rest_sec=60,
    )


def _three_day_plan() -> WeeklyPlan:
    return WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            Session(
                date=MONDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[_ex("Push-Up", MuscleGroup.CHEST)],
            ),
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.LOWER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[_ex("Air Squat", MuscleGroup.QUADS)],
            ),
            Session(
                date=FRIDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.PULL,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.BACK],
                exercises=[_ex("Inverted Row", MuscleGroup.BACK)],
            ),
        ],
    )


async def _seed_user_with_active_plan(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    chat_id: int,
    plan: WeeklyPlan | None = None,
    days_per_week: int = 3,
) -> tuple[int, int]:
    async with session_factory() as session:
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
            level=FitnessLevel.INTERMEDIATE,
            days_per_week=days_per_week,
            session_length_min=45,
            reminder_time=time(7, 0),
        )
        await repo.replace_user_equipment(session, user.id, [EquipmentItem.BODYWEIGHT])
        for weekday in range(7):
            await repo.add_availability_rule(
                session,
                user_id=user.id,
                weekday=weekday,
                start_time=time(7, 0),
                end_time=time(8, 0),
                source=AvailabilitySource.ONBOARDING,
            )
        p = plan or _three_day_plan()
        plan_row = await repo.save_plan_version(
            session,
            user_id=user.id,
            version_number=1,
            week_start_date=p.week_start_date,
            status=PlanStatus.ACTIVE,
            plan_json=p.model_dump(mode="json"),
        )
        await session.commit()
        return user.id, plan_row.id


async def test_monday_missed_moves_to_thursday_accept_rebuilds_jobs_and_stale_accept(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user_id, plan_v1_id = await _seed_user_with_active_plan(
        db_session_factory, chat_id=80001
    )

    # Monday missed -> workout_logs(missed) + workout_missed event
    async with db_session_factory() as session:
        await repo.save_workout_log(
            session,
            user_id=user_id,
            plan_version_id=plan_v1_id,
            session_date=MONDAY,
            status=WorkoutStatus.MISSED,
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WORKOUT_MISSED,
            payload_json={
                "plan_version_id": plan_v1_id,
                "session_date": MONDAY.isoformat(),
                "focus": "upper",
            },
        )
        await session.commit()
        event_id = ev.id

    # Fake planner moves Monday Upper to Thursday and keeps Wed + adjusts Fri to moderate
    adapted_json = AdaptedSessionsOutput(
        sessions=[
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.LOWER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[_ex("Air Squat", MuscleGroup.QUADS)],
            ),
            Session(
                date=THURSDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[_ex("Push-Up", MuscleGroup.CHEST)],
            ),
            Session(
                date=FRIDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.PULL,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.BACK],
                exercises=[_ex("Inverted Row", MuscleGroup.BACK)],
            ),
        ]
    ).model_dump_json()

    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()
    now_fn = lambda tz: datetime(2026, 12, 8, 9, 0, tzinfo=ZoneInfo(tz))  # noqa: E731
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=now_fn,
        llm_client=_ScriptedGroq([adapted_json]),  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
        scheduler=scheduler,
    )

    # Dispatch same event twice -> only ONE adaptation and ONE message!
    t1 = dispatcher.dispatch_event(event_id)
    t2 = dispatcher.dispatch_event(event_id)
    await asyncio.gather(t1, t2)

    assert len(fake_bot.sent_messages) == 1
    assert "What changed:" in fake_bot.sent_messages[0]["text"]

    async with db_session_factory() as session:
        plans = await repo.list_plan_versions(session, user_id)
        assert len(plans) == 2
        assert plans[0].status == PlanStatus.ACTIVE  # v1 stays active until Accept
        assert plans[1].version_number == 2
        assert plans[1].status == PlanStatus.PENDING_APPROVAL
        assert plans[1].created_by_event == EVENT_WORKOUT_MISSED
        plan_v2_id = plans[1].id

        pending_cl = await repo.get_pending_change_log(session, user_id)
        assert pending_cl is not None
        assert any(c["type"] == "session_moved" for c in pending_cl.diff_json["changes"])
        assert pending_cl.explanation_json["source"] == "template"
        change_log_id = pending_cl.id

        # Missed log row must remain untouched
        mon_log = await repo.get_workout_log_for_session(session, plan_v1_id, MONDAY)
        assert mon_log is not None and mon_log.status == WorkoutStatus.MISSED

    # Tap Accept -> v2 becomes active, v1 superseded, rebuild_user_jobs schedules Thu prompt
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=now_fn,
        scheduler=scheduler,
        event_dispatcher=dispatcher,
    )
    await ptb_app.initialize()
    try:
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 80001, f"chg:accept:{change_log_id}", update_id=1, callback_id="acc-1"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.ADAPTATION_ACCEPTED_TEXT
        assert scheduler.get_job(session_prompt_job_id(plan_v2_id, THURSDAY)) is not None

        # Stale Accept -> alert and no changes
        sent_before = len(fake_bot.sent_messages)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 80001, f"chg:accept:{change_log_id}", update_id=2, callback_id="acc-2"
            )
        )
        assert len(fake_bot.sent_messages) == sent_before
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        v1 = await repo.get_plan_version_by_id(session, plan_v1_id)
        v2 = await repo.get_plan_version_by_id(session, plan_v2_id)
        cl = await repo.get_change_log_by_id(session, change_log_id)
        assert v1 is not None and v1.status == PlanStatus.SUPERSEDED
        assert v2 is not None and v2.status == PlanStatus.ACTIVE
        assert cl is not None and cl.user_decision == UserDecision.ACCEPTED


async def test_low_readiness_sore_quads_auto_apply_and_mobility_cap_below_40(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    # Case A: Readiness 55 + sore quads (4) on Wednesday -> cap moderate, avoid quads
    user_id, plan_v1_id = await _seed_user_with_active_plan(
        db_session_factory, chat_id=80002
    )
    async with db_session_factory() as session:
        # Mark Monday done (frozen!)
        await repo.save_workout_log(
            session,
            user_id=user_id,
            plan_version_id=plan_v1_id,
            session_date=MONDAY,
            status=WorkoutStatus.DONE,
        )
        ci = await repo.save_recovery_checkin(
            session,
            user_id=user_id,
            checkin_date=WEDNESDAY,
            mood=Mood.TIRED_SORE,
            readiness_score=55,
            sleep_hours=6.5,
            soreness_json={"quads": 4},
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_LOW_READINESS,
            payload_json={
                "checkin_id": ci.id,
                "date": WEDNESDAY.isoformat(),
                "readiness": 55,
            },
        )
        await session.commit()
        ev_id = ev.id

    # Attempt 1 violates avoid_by_date (full_body on Wed), Attempt 2 swaps to core at moderate!
    bad_fb = AdaptedSessionsOutput(
        sessions=[
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.FULL_BODY,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.FULL_BODY],
                exercises=[_ex("Burpee", MuscleGroup.FULL_BODY)],
            ),
            _three_day_plan().sessions[2],
        ]
    ).model_dump_json()
    good_core = AdaptedSessionsOutput(
        sessions=[
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.CORE,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.CORE],
                exercises=[_ex("Dead Bug", MuscleGroup.CORE)],
            ),
            _three_day_plan().sessions[2],
        ]
    ).model_dump_json()

    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()
    now_wed = lambda tz: datetime(2026, 12, 9, 8, 0, tzinfo=ZoneInfo(tz))  # noqa: E731
    fake_groq = _ScriptedGroq([bad_fb, good_core])
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=now_wed,
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
        scheduler=scheduler,
    )
    result = await dispatcher.process_event(ev_id)
    assert result is not None
    assert len(fake_groq.calls) == 2  # Retried after AVOIDED_MUSCLE_TRAINED on full_body!

    # Case B: Readiness 35 (< 40) -> cap=mobility, auto-apply intensity reduction, NO buttons
    u2_id, p2_v1_id = await _seed_user_with_active_plan(db_session_factory, chat_id=80003)
    async with db_session_factory() as session:
        await repo.save_workout_log(
            session,
            user_id=u2_id,
            plan_version_id=p2_v1_id,
            session_date=MONDAY,
            status=WorkoutStatus.DONE,
        )
        ci2 = await repo.save_recovery_checkin(
            session,
            user_id=u2_id,
            checkin_date=WEDNESDAY,
            mood=Mood.TIRED_SORE,
            readiness_score=35,
            sleep_hours=4.5,
            soreness_json={},
        )
        ev2 = await repo.create_event(
            session,
            user_id=u2_id,
            event_type=EVENT_LOW_READINESS,
            payload_json={"checkin_id": ci2.id, "date": WEDNESDAY.isoformat(), "readiness": 35},
        )
        await session.commit()
        ev2_id = ev2.id

    # Only lowers Wednesday intensity from high -> mobility (auto_apply!)
    mobility_wed = AdaptedSessionsOutput(
        sessions=[
            Session(
                date=WEDNESDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.LOWER,
                intensity=Intensity.MOBILITY,
                muscle_groups=[MuscleGroup.QUADS],
                exercises=[_ex("Air Squat", MuscleGroup.QUADS)],
            ),
            _three_day_plan().sessions[2],
        ]
    ).model_dump_json()

    bot2 = RecordingFakeBot()
    sched2 = create_scheduler()
    disp2 = EventDispatcher(
        session_factory=db_session_factory,
        bot=bot2,
        now_fn=now_wed,
        llm_client=_ScriptedGroq([mobility_wed]),  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
        scheduler=sched2,
    )
    res2 = await disp2.process_event(ev2_id)
    assert res2 is not None and res2.classification == "auto_apply"
    undo_markup = bot2.sent_messages[-1]["reply_markup"]
    assert undo_markup is not None
    assert undo_markup.inline_keyboard[0][0].text == "Undo"
    assert undo_markup.inline_keyboard[0][0].callback_data == f"undo:{res2.change_log_id}"
    assert sched2.get_job(session_prompt_job_id(res2.new_plan_version_id, FRIDAY)) is not None

    async with db_session_factory() as session:
        old_p = await repo.get_plan_version_by_id(session, p2_v1_id)
        new_p = await repo.get_plan_version_by_id(session, res2.new_plan_version_id)
        assert old_p is not None and old_p.status == PlanStatus.SUPERSEDED
        assert new_p is not None and new_p.status == PlanStatus.ACTIVE


async def test_non_allowed_date_failure_after_3_attempts_keep_original_and_superseding_pending(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user_id, plan_v1_id = await _seed_user_with_active_plan(
        db_session_factory, chat_id=80004
    )
    async with db_session_factory() as session:
        await repo.save_workout_log(
            session,
            user_id=user_id,
            plan_version_id=plan_v1_id,
            session_date=MONDAY,
            status=WorkoutStatus.MISSED,
        )
        ev_fail = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WORKOUT_MISSED,
            payload_json={"session_date": MONDAY.isoformat(), "focus": "upper"},
        )
        await session.commit()
        ev_fail_id = ev_fail.id

    # Planner keeps returning MONDAY (a non-allowed frozen date!) -> DATE_NOT_ALLOWED x3 -> fail
    bad_date_json = AdaptedSessionsOutput(
        sessions=[_three_day_plan().sessions[0]]
    ).model_dump_json()
    fake_bot = RecordingFakeBot()
    now_tue = lambda tz: datetime(2026, 12, 8, 9, 0, tzinfo=ZoneInfo(tz))  # noqa: E731
    fake_groq_fail = _ScriptedGroq([bad_date_json] * MAX_PLANNER_RETRIES)
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=now_tue,
        llm_client=fake_groq_fail,  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
    )
    res_fail = await dispatcher.process_event(ev_fail_id)
    assert res_fail is not None and res_fail.early_exit_reason == "planner_failure"
    assert len(fake_groq_fail.calls) == MAX_PLANNER_RETRIES == 3
    assert "stays as it is" in fake_bot.sent_messages[-1]["text"]

    async with db_session_factory() as session:
        # Nothing new saved
        assert len(await repo.list_plan_versions(session, user_id)) == 1

    # Create 2 sequential proposals: first pending rejected by second, then Keep original
    valid_move_thu = AdaptedSessionsOutput(
        sessions=[
            _three_day_plan().sessions[1],
            Session(
                date=THURSDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[_ex("Push-Up", MuscleGroup.CHEST)],
            ),
            _three_day_plan().sessions[2],
        ]
    ).model_dump_json()
    valid_move_sat = AdaptedSessionsOutput(
        sessions=[
            _three_day_plan().sessions[1],
            _three_day_plan().sessions[2],
            Session(
                date=SATURDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.HIGH,
                muscle_groups=[MuscleGroup.CHEST],
                exercises=[_ex("Push-Up", MuscleGroup.CHEST)],
            ),
        ]
    ).model_dump_json()

    async with db_session_factory() as session:
        ev1 = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WORKOUT_MISSED,
            payload_json={"session_date": MONDAY.isoformat(), "focus": "upper"},
        )
        ev2 = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WORKOUT_MISSED,
            payload_json={"session_date": MONDAY.isoformat(), "focus": "upper"},
        )
        await session.commit()
        ev1_id, ev2_id = ev1.id, ev2.id

    disp2 = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=now_tue,
        llm_client=_ScriptedGroq([valid_move_thu, valid_move_sat]),  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
    )
    r1 = await disp2.process_event(ev1_id)
    r2 = await disp2.process_event(ev2_id)
    assert r1 is not None and r2 is not None

    async with db_session_factory() as session:
        p_first = await repo.get_plan_version_by_id(session, r1.new_plan_version_id)
        p_second = await repo.get_plan_version_by_id(session, r2.new_plan_version_id)
        cl_first = await repo.get_change_log_by_id(session, r1.change_log_id)
        assert p_first is not None and p_first.status == PlanStatus.REJECTED
        assert cl_first is not None and cl_first.user_decision == UserDecision.REJECTED
        assert p_second is not None and p_second.status == PlanStatus.PENDING_APPROVAL

    # Keep original on the second proposal -> v3 rejected, v1 stays active
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=now_tue,
    )
    await ptb_app.initialize()
    try:
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 80004, f"chg:keep:{r2.change_log_id}", update_id=10, callback_id="k1"
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.ADAPTATION_KEPT_ORIGINAL_TEXT
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        v1 = await repo.get_plan_version_by_id(session, plan_v1_id)
        v3 = await repo.get_plan_version_by_id(session, r2.new_plan_version_id)
        assert v1 is not None and v1.status == PlanStatus.ACTIVE
        assert v3 is not None and v3.status == PlanStatus.REJECTED


async def test_concurrent_events_serialized_and_logged_allowed_date_frozen(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user_id, plan_v1_id = await _seed_user_with_active_plan(
        db_session_factory, chat_id=80005
    )
    async with db_session_factory() as session:
        # Mark Monday done AND Wednesday done (even though Wednesday is >= first_changeable_date!)
        await repo.save_workout_log(
            session,
            user_id=user_id,
            plan_version_id=plan_v1_id,
            session_date=MONDAY,
            status=WorkoutStatus.DONE,
        )
        await repo.save_workout_log(
            session,
            user_id=user_id,
            plan_version_id=plan_v1_id,
            session_date=WEDNESDAY,
            status=WorkoutStatus.DONE,
        )
        ev_a = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_LOW_READINESS,
            payload_json={"date": TUESDAY.isoformat(), "readiness": 50},
        )
        ev_b = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_LOW_READINESS,
            payload_json={"date": TUESDAY.isoformat(), "readiness": 50},
        )
        await session.commit()
        ev_a_id, ev_b_id = ev_a.id, ev_b.id

    # Planner keeps Friday as-is -> no_change, verifies Wednesday (logged!) is NOT in allowed_dates
    keep_fri = AdaptedSessionsOutput(
        sessions=[_three_day_plan().sessions[2]]
    ).model_dump_json()
    fake_groq = _ScriptedGroq([keep_fri, keep_fri], delay_sec=0.05)
    fake_bot = RecordingFakeBot()
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=lambda tz: datetime(2026, 12, 8, 9, 0, tzinfo=ZoneInfo(tz)),
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="test-model",
        explainer_client=_FailingExplainerClient(),  # type: ignore[arg-type]
    )

    t1 = dispatcher.dispatch_event(ev_a_id)
    t2 = dispatcher.dispatch_event(ev_b_id)
    res1, res2 = await asyncio.gather(t1, t2)

    assert res1 is not None and res2 is not None
    assert WEDNESDAY not in res1.allowed_dates
    assert WEDNESDAY in res1.frozen_dates
    assert MONDAY in res1.frozen_dates
    assert len(fake_groq.calls) == 2
