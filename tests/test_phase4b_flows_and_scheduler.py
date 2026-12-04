"""Phase 4B tests: check-ins, session logging, missed jobs, timezones, and scheduler rebuild."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import pytest
from conftest import RecordingFakeBot, make_callback_update, make_text_update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.schemas import (
    EquipmentType,
    ExerciseEntry,
    Focus,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.bot import messages, onboarding
from app.bot.handlers import build_telegram_application, parse_exercise_log_text
from app.db import repositories as repo
from app.db.models import Mood, PlanStatus, WorkoutStatus
from app.scheduler.jobs import (
    checkin_job_id,
    create_scheduler,
    missed_check_job_id,
    rebuild_jobs_and_catch_up,
    run_daily_checkin_job,
    run_missed_check_job,
    schedule_user_jobs,
    session_prompt_job_id,
)

MONDAY = date(2026, 12, 7)
TUESDAY = date(2026, 12, 8)
WEDNESDAY = date(2026, 12, 9)


def _sample_plan() -> WeeklyPlan:
    return WeeklyPlan(
        week_start_date=MONDAY,
        sessions=[
            Session(
                date=MONDAY,
                start_time=time(7, 0),
                duration_min=45,
                focus=Focus.UPPER,
                intensity=Intensity.MODERATE,
                muscle_groups=[MuscleGroup.CHEST, MuscleGroup.CORE],
                exercises=[
                    ExerciseEntry(
                        name="DB Bench Press",
                        muscle_group=MuscleGroup.CHEST,
                        equipment_required=EquipmentType.DUMBBELLS,
                        sets=3,
                        reps=10,
                        rest_sec=60,
                    ),
                    ExerciseEntry(
                        name="Plank",
                        muscle_group=MuscleGroup.CORE,
                        equipment_required=EquipmentType.BODYWEIGHT,
                        sets=3,
                        duration_sec=45,
                        rest_sec=30,
                    ),
                    ExerciseEntry(
                        name="Push-Up",
                        muscle_group=MuscleGroup.CHEST,
                        equipment_required=EquipmentType.BODYWEIGHT,
                        sets=3,
                        reps=12,
                        rest_sec=60,
                    ),
                ],
            ),
            Session(
                date=WEDNESDAY,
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
        ],
    )


@pytest.mark.parametrize(
    ("raw", "bw", "expected"),
    [
        ("3 x 10 @ 40", False, (3, 10, 40.0)),
        ("3×10@40.5kg", False, (3, 10, 40.5)),
        ("3X10 @ 0 KG", False, (3, 10, 0.0)),
        ("3 x 12", True, (3, 12, None)),
        ("3 x 12 @ 10", True, (3, 12, 10.0)),
        ("3 x 12", False, None),
        ("3 x 10 @ 40.25", False, None),
        ("3 x 10 @ 40,5", False, None),
        ("11 x 10 @ 40", False, None),
        ("3 x 51 @ 40", False, None),
        ("3 x 10 @ 500.1", False, None),
    ],
)
def test_parse_exercise_log_text_formats(
    raw: str, bw: bool, expected: tuple[int, int, float | None] | None
) -> None:
    assert parse_exercise_log_text(raw, allow_bodyweight_omission=bw) == expected


async def test_checkin_great_okay_tired_sore_and_stale_guards(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    today = [MONDAY]
    fake_bot = RecordingFakeBot()
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=lambda tz: datetime(
            today[0].year, today[0].month, today[0].day, 8, 0, tzinfo=ZoneInfo(tz)
        ),
    )
    await ptb_app.initialize()
    try:
        async with db_session_factory() as session:
            u1 = await repo.create_user(
                session,
                telegram_chat_id=71001,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            u2 = await repo.create_user(
                session,
                telegram_chat_id=71002,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            u3 = await repo.create_user(
                session,
                telegram_chat_id=71003,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            await session.commit()
            u1_id, u2_id, u3_id = u1.id, u2.id, u3.id

        # 1. Great -> readiness 100, duplicate tap is stale, yesterday date is stale
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71001,
                f"ci:mood:{MONDAY.isoformat()}:great",
                update_id=1,
                callback_id="g1",
            )
        )
        assert "100/100" in fake_bot.sent_messages[-1]["text"]

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 71001, f"ci:mood:{MONDAY.isoformat()}:okay", update_id=2, callback_id="g2"
            )
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 71002, "ci:mood:2026-12-06:great", update_id=3, callback_id="stale-d"
            )
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True

        # 2. Okay -> readiness 95
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 71002, f"ci:mood:{MONDAY.isoformat()}:okay", update_id=4, callback_id="o1"
            )
        )
        assert "95/100" in fake_bot.sent_messages[-1]["text"]

        # 3. Full Tired/Sore path on u3
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:mood:{MONDAY.isoformat()}:tired_sore",
                update_id=5,
                callback_id="t1",
            )
        )
        # Stale step tap (soreness before muscles Done) -> alert
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:soreness:{MONDAY.isoformat()}:4",
                update_id=6,
                callback_id="t-stale",
            )
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True

        # Done with no muscles selected -> error, stays at muscles
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:muscles:{MONDAY.isoformat()}:done",
                update_id=7,
                callback_id="t-empty",
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.CHECKIN_NO_MUSCLES_ERROR

        # Select hamstrings & quads -> Done -> soreness 4 -> sleep 5.5
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:muscles:{MONDAY.isoformat()}:hamstrings",
                update_id=8,
                callback_id="t-m1",
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:muscles:{MONDAY.isoformat()}:quads",
                update_id=9,
                callback_id="t-m2",
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:muscles:{MONDAY.isoformat()}:done",
                update_id=10,
                callback_id="t-done",
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:soreness:{MONDAY.isoformat()}:4",
                update_id=11,
                callback_id="t-sor",
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                71003,
                f"ci:sleep:{MONDAY.isoformat()}:5.5",
                update_id=12,
                callback_id="t-slp",
            )
        )
        # 100 - 30 (soreness 4) - 15 (tired_sore) - 15 (sleep 5.5) = 40
        assert "40/100" in fake_bot.sent_messages[-1]["text"]
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        c1 = await repo.get_recovery_checkin_for_date(session, u1_id, MONDAY)
        assert c1 is not None and c1.mood == Mood.GREAT and c1.readiness_score == 100
        c2 = await repo.get_recovery_checkin_for_date(session, u2_id, MONDAY)
        assert c2 is not None and c2.mood == Mood.OKAY and c2.readiness_score == 95
        c3 = await repo.get_recovery_checkin_for_date(session, u3_id, MONDAY)
        assert c3 is not None
        assert c3.mood == Mood.TIRED_SORE
        assert c3.soreness_json == {"hamstrings": 4, "quads": 4}
        assert c3.sleep_hours == 5.5
        assert c3.readiness_score == 40
        u3_row = await repo.get_user_by_id(session, u3_id)
        assert u3_row is not None and u3_row.flow_state is None


async def test_timezones_cron_fire_times_and_checkin_job_behavior(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()
    fixed_utc = datetime(2026, 12, 7, 0, 0, tzinfo=UTC)

    async with db_session_factory() as session:
        u_ist = await repo.create_user(
            session, telegram_chat_id=72001, timezone="Asia/Kolkata", onboarding_complete=True
        )
        p_ist = await repo.save_profile(session, u_ist.id, reminder_time=time(7, 30))
        plan_ist = await repo.save_plan_version(
            session,
            user_id=u_ist.id,
            version_number=1,
            week_start_date=MONDAY,
            status=PlanStatus.ACTIVE,
            plan_json=_sample_plan().model_dump(mode="json"),
        )

        u_ny = await repo.create_user(
            session, telegram_chat_id=72002, timezone="America/New_York", onboarding_complete=True
        )
        p_ny = await repo.save_profile(session, u_ny.id, reminder_time=time(7, 30))
        plan_ny = await repo.save_plan_version(
            session,
            user_id=u_ny.id,
            version_number=1,
            week_start_date=MONDAY,
            status=PlanStatus.ACTIVE,
            plan_json=_sample_plan().model_dump(mode="json"),
        )
        await session.commit()

    def now_fn(tz: str) -> datetime:
        return fixed_utc.astimezone(ZoneInfo(tz))

    schedule_user_jobs(
        scheduler,
        user=u_ist,
        profile=p_ist,
        plan_row=plan_ist,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=now_fn,
    )
    schedule_user_jobs(
        scheduler,
        user=u_ny,
        profile=p_ny,
        plan_row=plan_ny,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=now_fn,
    )

    ist_job = scheduler.get_job(checkin_job_id(u_ist.id))
    ny_job = scheduler.get_job(checkin_job_id(u_ny.id))
    assert ist_job is not None and ny_job is not None

    # Asia/Kolkata 07:30 on 2026-12-07 is 02:00 UTC
    ist_next = ist_job.trigger.get_next_fire_time(None, fixed_utc)
    assert ist_next is not None and ist_next.astimezone(UTC) == datetime(
        2026, 12, 7, 2, 0, tzinfo=UTC
    )
    # America/New_York (EST = UTC-5) 07:30 on 2026-12-07 is 12:30 UTC
    ny_next = ny_job.trigger.get_next_fire_time(None, fixed_utc)
    assert ny_next is not None and ny_next.astimezone(UTC) == datetime(
        2026, 12, 7, 12, 30, tzinfo=UTC
    )

    # Session prompt time is end + 60 min: Mon 07:00 + 45m + 60m = 08:45 local (03:15 UTC for IST)
    sp_job = scheduler.get_job(session_prompt_job_id(plan_ist.id, MONDAY))
    assert sp_job is not None
    assert sp_job.trigger.run_date.astimezone(UTC) == datetime(2026, 12, 7, 3, 15, tzinfo=UTC)

    # Check-in job outside plan week sends nothing
    await run_daily_checkin_job(
        u_ist.id,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 6, 7, 30, tzinfo=ZoneInfo(tz)),
    )
    assert fake_bot.sent_messages == []

    # Training day (Monday) sends training prompt
    await run_daily_checkin_job(
        u_ist.id,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 7, 7, 30, tzinfo=ZoneInfo(tz)),
    )
    assert "Today's workout: Upper" in fake_bot.sent_messages[-1]["text"]

    # Rest day (Tuesday) sends shorter rest-day prompt
    await run_daily_checkin_job(
        u_ist.id,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 8, 7, 30, tzinfo=ZoneInfo(tz)),
    )
    assert fake_bot.sent_messages[-1]["text"] == messages.CHECKIN_REST_DAY_PROMPT


async def test_session_logging_done_weights_skipped_and_partial(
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
        async with db_session_factory() as session:
            u1 = await repo.create_user(
                session,
                telegram_chat_id=73001,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            p1 = await repo.save_plan_version(
                session,
                user_id=u1.id,
                version_number=1,
                week_start_date=MONDAY,
                status=PlanStatus.ACTIVE,
                plan_json=_sample_plan().model_dump(mode="json"),
            )
            u2 = await repo.create_user(
                session,
                telegram_chat_id=73002,
                timezone="UTC",
                onboarding_step=onboarding.STEP_DONE,
                onboarding_complete=True,
            )
            p2 = await repo.save_plan_version(
                session,
                user_id=u2.id,
                version_number=1,
                week_start_date=MONDAY,
                status=PlanStatus.ACTIVE,
                plan_json=_sample_plan().model_dump(mode="json"),
            )
            await session.commit()
            p1_id, u2_id, p2_id = p1.id, u2.id, p2.id

        # u1: Done -> RPE 8 -> weights Yes -> DB Bench Press -> Push-Up (timed Plank skipped)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 73001, f"sl:status:{p1_id}:{MONDAY.isoformat()}:done", update_id=1
            )
        )
        # Second tap on logged session is stale
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 73001, f"sl:status:{p1_id}:{MONDAY.isoformat()}:done", update_id=2
            )
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True

        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 73001, f"sl:rpe:{p1_id}:{MONDAY.isoformat()}:8", update_id=3
            )
        )
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 73001, f"sl:weights:{p1_id}:{MONDAY.isoformat()}:yes", update_id=4
            )
        )
        assert "DB Bench Press" in fake_bot.sent_messages[-1]["text"]

        # Invalid weight format -> error + re-asks DB Bench Press
        await ptb_app.process_update(make_text_update(fake_bot, 73001, "3 x 10", update_id=5))
        assert fake_bot.sent_messages[-2]["text"] == messages.SESSION_LOG_INVALID_EXERCISE_ERROR

        # Valid DB Bench Press -> advances directly to Push-Up (skipping timed Plank)
        await ptb_app.process_update(
            make_text_update(fake_bot, 73001, "3 x 10 @ 40.5 kg", update_id=6)
        )
        assert "Push-Up" in fake_bot.sent_messages[-1]["text"]

        # Valid bodyweight Push-Up without @ kg -> finishes logging
        await ptb_app.process_update(make_text_update(fake_bot, 73001, "3 x 12", update_id=7))
        assert fake_bot.sent_messages[-1]["text"] == messages.SESSION_LOG_WEIGHTS_DONE_TEXT

        # u1 Wednesday: Partially
        await ptb_app.process_update(
            make_callback_update(
                fake_bot,
                73001,
                f"sl:status:{p1_id}:{WEDNESDAY.isoformat()}:partial",
                update_id=8,
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.SESSION_LOG_PARTIAL_TEXT

        # u2 Monday: Skipped -> workout_logs(skipped) + 1 workout_missed event(reason=skipped)
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 73002, f"sl:status:{p2_id}:{MONDAY.isoformat()}:skipped", update_id=9
            )
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.SESSION_LOG_SKIPPED_TEXT
    finally:
        await ptb_app.shutdown()

    async with db_session_factory() as session:
        mon_log = await repo.get_workout_log_for_session(session, p1_id, MONDAY)
        assert mon_log is not None and mon_log.status == WorkoutStatus.DONE and mon_log.rpe == 8
        ex_logs = await repo.list_exercise_logs_for_workout(session, mon_log.id)
        assert len(ex_logs) == 2
        assert ex_logs[0].exercise_name == "DB Bench Press" and ex_logs[0].weight_kg == 40.5
        assert ex_logs[1].exercise_name == "Push-Up" and ex_logs[1].weight_kg is None

        wed_log = await repo.get_workout_log_for_session(session, p1_id, WEDNESDAY)
        assert wed_log is not None and wed_log.status == WorkoutStatus.PARTIAL

        u2_events = await repo.list_unprocessed_events(session, u2_id)
        assert len(u2_events) == 1
        assert u2_events[0].type == "workout_missed"
        assert u2_events[0].payload_json["reason"] == "skipped"


async def test_missed_job_idempotency_startup_rebuild_catchup_and_approve_schedules(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()

    async with db_session_factory() as session:
        user = await repo.create_user(
            session,
            telegram_chat_id=74001,
            timezone="UTC",
            onboarding_step=onboarding.STEP_DONE,
            onboarding_complete=True,
        )
        await repo.save_profile(session, user.id, reminder_time=time(7, 0))
        plan_row = await repo.save_plan_version(
            session,
            user_id=user.id,
            version_number=1,
            week_start_date=MONDAY,
            status=PlanStatus.PENDING_APPROVAL,
            plan_json=_sample_plan().model_dump(mode="json"),
        )
        await session.commit()
        user_id, plan_id = user.id, plan_row.id

    # Looks good activates plan AND schedules jobs on attached scheduler
    ptb_app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=lambda tz: datetime(2026, 12, 6, 12, 0, tzinfo=ZoneInfo(tz)),
        scheduler=scheduler,
    )
    await ptb_app.initialize()
    try:
        await ptb_app.process_update(
            make_callback_update(
                fake_bot, 74001, f"plan:approve:{plan_id}", update_id=1, callback_id="app-1"
            )
        )
    finally:
        await ptb_app.shutdown()

    assert scheduler.get_job(checkin_job_id(user_id)) is not None
    assert scheduler.get_job(missed_check_job_id(user_id)) is not None
    assert scheduler.get_job(session_prompt_job_id(plan_id, MONDAY)) is not None
    assert scheduler.get_job(session_prompt_job_id(plan_id, WEDNESDAY)) is not None

    # Missed check run twice on Monday -> exactly 1 missed log and 1 workout_missed event
    first = await run_missed_check_job(
        user_id,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 7, 23, 59, tzinfo=ZoneInfo(tz)),
    )
    second = await run_missed_check_job(
        user_id,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 7, 23, 59, tzinfo=ZoneInfo(tz)),
    )
    assert first is True
    assert second is False

    # Startup rebuild on Thursday Dec 10 skips past prompts (Mon & Wed) and catches up Wed missed!
    rebuilt_scheduler = create_scheduler()
    await rebuild_jobs_and_catch_up(
        rebuilt_scheduler,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=lambda tz: datetime(2026, 12, 10, 10, 0, tzinfo=ZoneInfo(tz)),
    )
    assert rebuilt_scheduler.get_job(checkin_job_id(user_id)) is not None
    assert rebuilt_scheduler.get_job(missed_check_job_id(user_id)) is not None
    assert rebuilt_scheduler.get_job(session_prompt_job_id(plan_id, MONDAY)) is None
    assert rebuilt_scheduler.get_job(session_prompt_job_id(plan_id, WEDNESDAY)) is None

    async with db_session_factory() as session:
        logs = await repo.list_workout_logs(session, user_id)
        assert {(log.session_date, log.status) for log in logs} == {
            (MONDAY, WorkoutStatus.MISSED),
            (WEDNESDAY, WorkoutStatus.MISSED),
        }
        events = await repo.list_unprocessed_events(session, user_id)
        assert len(events) == 2
        assert {e.payload_json["session_date"] for e in events} == {
            MONDAY.isoformat(),
            WEDNESDAY.isoformat(),
        }
