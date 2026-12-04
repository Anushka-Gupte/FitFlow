"""Phase 7 integration tests: Undo, /history, multi-week active plans, weekly review, fan-out."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from conftest import RecordingFakeBot, make_callback_update, make_text_update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.schemas import (
    AdaptedSessionsOutput,
    EquipmentType,
    ExerciseEntry,
    Explanation,
    Focus,
    Intensity,
    MuscleGroup,
    Session,
    WeeklyPlan,
)
from app.bot import messages
from app.bot.handlers import build_telegram_application
from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    EquipmentItem,
    FitnessLevel,
    Goal,
    PlanStatus,
    UserDecision,
    WorkoutStatus,
)
from app.orchestrator.events import (
    EVENT_SCHEDULE_CHANGED,
    EVENT_WEEKLY_REVIEW_DUE,
    EVENT_WORKOUT_MISSED,
    EventDispatcher,
)
from app.scheduler.jobs import (
    create_scheduler,
    rebuild_jobs_and_catch_up,
    run_daily_checkin_job,
    run_missed_check_job,
    run_plan_nudge_job,
    run_weekly_review_job,
)


class FakeGroqRouter:
    """Fake AsyncGroq routing planner, adaptation, and explainer calls deterministically."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.payloads: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    async def _create(self, **kwargs: Any) -> Any:
        user_content = kwargs["messages"][-1]["content"]
        payload = json.loads(user_content)
        self.payloads.append(payload)
        result = self._handler(payload, kwargs["messages"][0]["content"])
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=result))]
        )


def _session(
    d: date,
    *,
    focus: Focus = Focus.UPPER,
    intensity: Intensity = Intensity.MODERATE,
    muscles: list[MuscleGroup] | None = None,
    ex_name: str = "Push-ups",
    sets: int = 3,
    reps: int = 10,
    duration_min: int = 45,
) -> Session:
    m = muscles if muscles is not None else [MuscleGroup.CHEST]
    return Session(
        date=d,
        start_time=time(8, 0),
        duration_min=duration_min,
        focus=focus,
        intensity=intensity,
        muscle_groups=m,
        exercises=[
            ExerciseEntry(
                name=ex_name,
                muscle_group=m[0],
                equipment_required=EquipmentType.BODYWEIGHT,
                sets=sets,
                reps=reps,
                rest_sec=60,
            )
        ],
    )


def _make_week_plan(
    week_start: date,
    *,
    intensity: Intensity = Intensity.MODERATE,
    ex_name: str = "Push-ups",
    sets: int = 3,
    reps: int = 10,
    duration_min: int = 45,
) -> WeeklyPlan:
    return WeeklyPlan(
        week_start_date=week_start,
        sessions=[
            _session(
                week_start,
                focus=Focus.UPPER,
                intensity=intensity,
                muscles=[MuscleGroup.CHEST],
                ex_name=ex_name,
                sets=sets,
                reps=reps,
                duration_min=duration_min,
            ),
            _session(
                week_start + timedelta(days=2),
                focus=Focus.LOWER,
                intensity=intensity,
                muscles=[MuscleGroup.QUADS],
                ex_name="Bodyweight Squat",
                sets=sets,
                reps=reps,
                duration_min=duration_min,
            ),
            _session(
                week_start + timedelta(days=4),
                focus=Focus.PULL,
                intensity=intensity,
                muscles=[MuscleGroup.BACK],
                ex_name="Inverted Row",
                sets=sets,
                reps=reps,
                duration_min=duration_min,
            ),
        ],
    )


async def _seed_user(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    chat_id: int,
    week_start: date,
    goal: Goal = Goal.GENERAL_FITNESS,
    plan: WeeklyPlan | None = None,
) -> tuple[int, int]:
    async with session_factory() as session:
        user = await repo.create_user(
            session,
            telegram_chat_id=chat_id,
            timezone="UTC",
            onboarding_complete=True,
        )
        await repo.save_profile(
            session,
            user.id,
            goal=goal,
            level=FitnessLevel.INTERMEDIATE,
            days_per_week=3,
            session_length_min=45,
            reminder_time=time(8, 0),
        )
        await repo.replace_user_equipment(session, user.id, [EquipmentItem.BODYWEIGHT])
        await repo.replace_availability_rules(
            session,
            user.id,
            [
                {
                    "weekday": wd,
                    "start_time": time(7, 0),
                    "end_time": time(10, 0),
                    "source": AvailabilitySource.ONBOARDING,
                }
                for wd in range(7)
            ],
        )
        wplan = plan if plan is not None else _make_week_plan(week_start)
        pver = await repo.save_plan_version(
            session,
            user_id=user.id,
            version_number=1,
            week_start_date=week_start,
            status=PlanStatus.ACTIVE,
            plan_json=wplan.model_dump(mode="json"),
            created_by_event="onboarding",
        )
        await session.commit()
        return user.id, pver.id


def _now_at(d: date, t: time = time(9, 0)):
    def _fn(tz_name: str) -> datetime:
        return datetime.combine(d, t, tzinfo=ZoneInfo(tz_name))

    return _fn


# ---------------------------------------------------------------------------
# 1. Undo: valid + all 5 refusal cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_undo_valid_and_refusals(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    week_start = date(2026, 5, 18)  # Monday
    user_id, v1_id = await _seed_user(
        db_session_factory, chat_id=7001, week_start=week_start
    )
    other_user_id, _ = await _seed_user(
        db_session_factory, chat_id=7002, week_start=week_start
    )

    v1_plan = _make_week_plan(week_start, intensity=Intensity.MODERATE)
    v2_plan = _make_week_plan(week_start, intensity=Intensity.LIGHT)

    async with db_session_factory() as session:
        await repo.update_plan_version_status(session, v1_id, PlanStatus.SUPERSEDED)
        v2 = await repo.save_plan_version(
            session,
            user_id=user_id,
            version_number=2,
            week_start_date=week_start,
            status=PlanStatus.ACTIVE,
            plan_json=v2_plan.model_dump(mode="json"),
            created_by_event="low_readiness",
        )
        cl = await repo.create_change_log(
            session,
            user_id=user_id,
            from_version_id=v1_id,
            to_version_id=v2.id,
            diff_json={"changes": []},
            explanation_json={"source": "template", "summary": "Lightened week."},
            user_decision=UserDecision.AUTO_APPLIED,
        )
        await session.commit()
        cl_id = cl.id
        v2_id = v2.id

    fake_bot = RecordingFakeBot()
    app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=_now_at(date(2026, 5, 19)),
    )
    await app.initialize()
    try:
        # Refusal 1: foreign user cannot undo another user's change
        await app.process_update(
            make_callback_update(fake_bot, 7002, f"undo:{cl_id}", update_id=1)
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_NOT_FOUND_TEXT

        # Refusal 2: invalid now (add restriction blocking Squat on upcoming Wed from v1)
        async with db_session_factory() as session:
            rst = await repo.create_user_restriction(
                session,
                user_id=user_id,
                kind="exercise",
                terms=["squat"],
                start_date=date(2026, 5, 18),
            )
            await session.commit()
            rst_id = rst.id

        await app.process_update(
            make_callback_update(fake_bot, 7001, f"undo:{cl_id}", update_id=2)
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_INVALID_NOW_TEXT

        # Remove restriction so undo becomes valid
        async with db_session_factory() as session:
            await repo.cancel_user_restriction(
                session, user_id, rst_id, datetime(2026, 5, 19, 10, 0, tzinfo=ZoneInfo("UTC"))
            )
            await session.commit()

        # Refusal 3: week ended (temporarily switch now_fn to next week)
        app.bot_data["now_fn"] = _now_at(date(2026, 5, 25))
        await app.process_update(
            make_callback_update(fake_bot, 7001, f"undo:{cl_id}", update_id=3)
        )
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_WEEK_ENDED_TEXT

        # Valid undo during the week
        app.bot_data["now_fn"] = _now_at(date(2026, 5, 19))
        await app.process_update(
            make_callback_update(fake_bot, 7001, f"undo:{cl_id}", update_id=4)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.UNDO_SUCCESS_TEXT
        assert fake_bot.sent_messages[-1]["reply_markup"] is None  # no Undo button!

        async with db_session_factory() as session:
            orig_cl = await repo.get_change_log_by_id(session, cl_id)
            assert orig_cl is not None and orig_cl.user_decision == UserDecision.UNDONE
            old_v2 = await repo.get_plan_version_by_id(session, v2_id)
            assert old_v2 is not None and old_v2.status == PlanStatus.SUPERSEDED
            active = await repo.get_active_plan_for_date(session, user_id, date(2026, 5, 19))
            assert active is not None and active.version_number == 3
            assert WeeklyPlan.model_validate(active.plan_json) == v1_plan
            recent_logs = await repo.list_recent_change_logs(session, user_id, limit=5)
            assert len(recent_logs) == 2
            assert recent_logs[0].user_decision == UserDecision.AUTO_APPLIED

        # Refusal 4: non-auto-applied (now UNDONE)
        await app.process_update(
            make_callback_update(fake_bot, 7001, f"undo:{cl_id}", update_id=5)
        )
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_NOT_AUTO_APPLIED_TEXT

        # Refusal 5: superseded auto_applied change
        async with db_session_factory() as session:
            sup_cl = await repo.create_change_log(
                session,
                user_id=user_id,
                from_version_id=v1_id,
                to_version_id=v2_id,  # v2 is SUPERSEDED
                diff_json={"changes": []},
                explanation_json={"source": "template", "summary": "Old auto."},
                user_decision=UserDecision.AUTO_APPLIED,
            )
            await session.commit()
            sup_cl_id = sup_cl.id

        await app.process_update(
            make_callback_update(fake_bot, 7001, f"undo:{sup_cl_id}", update_id=6)
        )
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_SUPERSEDED_TEXT
    finally:
        await app.shutdown()


# ---------------------------------------------------------------------------
# 2. /history command & Details ownership check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_command_and_details(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    week_start = date(2026, 5, 18)
    user_id, v1_id = await _seed_user(
        db_session_factory, chat_id=7101, week_start=week_start
    )
    _, _ = await _seed_user(db_session_factory, chat_id=7102, week_start=week_start)

    fake_bot = RecordingFakeBot()
    app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=_now_at(date(2026, 5, 19)),
    )
    await app.initialize()
    try:
        # Empty history
        await app.process_update(make_text_update(fake_bot, 7101, "/history", update_id=1))
        assert fake_bot.sent_messages[-1]["text"] == messages.HISTORY_EMPTY_TEXT

        # Seed 6 change logs covering all 5 decisions -> /history should return 5 newest
        decisions = [
            UserDecision.REJECTED,
            UserDecision.ACCEPTED,
            UserDecision.AUTO_APPLIED,
            UserDecision.PENDING,
            UserDecision.UNDONE,
            UserDecision.ACCEPTED,
        ]
        log_ids: list[int] = []
        async with db_session_factory() as session:
            for idx, dec in enumerate(decisions, start=1):
                row = await repo.create_change_log(
                    session,
                    user_id=user_id,
                    from_version_id=v1_id,
                    to_version_id=v1_id,
                    diff_json={"changes": []},
                    explanation_json={
                        "source": "template",
                        "summary": f"Change #{idx}",
                        "changes": [f"Adjusted session #{idx}"],
                        "why": [f"Reason #{idx}"],
                        "constraints": ["muscle_recovery_48h"],
                        "impact": "Balanced.",
                    },
                    user_decision=dec,
                )
                log_ids.append(row.id)
            await session.commit()

        before_count = len(fake_bot.sent_messages)
        await app.process_update(make_text_update(fake_bot, 7101, "/history", update_id=2))
        hist_msgs = fake_bot.sent_messages[before_count:]
        assert len(hist_msgs) == 5
        joined = "\n".join(m["text"] for m in hist_msgs)
        assert "Change #6" in joined
        assert "Change #1" not in joined
        assert "[accepted]" in joined
        assert "[auto-applied]" in joined
        assert "[pending]" in joined
        assert "[undone]" in joined

        # Own Details button works
        await app.process_update(
            make_callback_update(fake_bot, 7101, f"hist:show:{log_ids[-1]}", update_id=3)
        )
        assert "Adjusted session #6" in fake_bot.sent_messages[-1]["text"]
        assert "Constraints applied:" in fake_bot.sent_messages[-1]["text"]

        # Foreign user Details button rejected
        await app.process_update(
            make_callback_update(fake_bot, 7102, f"hist:show:{log_ids[-1]}", update_id=4)
        )
        assert fake_bot.answered_callbacks[-1]["show_alert"] is True
        assert fake_bot.answered_callbacks[-1]["text"] == messages.UNDO_NOT_FOUND_TEXT
    finally:
        await app.shutdown()


# ---------------------------------------------------------------------------
# 3. Multi-week active plans: unique index, lookup, check-in/missed in new week
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_week_active_plans_and_jobs(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)
    w2 = date(2026, 5, 25)
    user_id, v1_id = await _seed_user(db_session_factory, chat_id=7201, week_start=w1)

    # Second ACTIVE plan for DIFFERENT week succeeds
    async with db_session_factory() as session:
        v2 = await repo.save_plan_version(
            session,
            user_id=user_id,
            version_number=2,
            week_start_date=w2,
            status=PlanStatus.ACTIVE,
            plan_json=_make_week_plan(w2).model_dump(mode="json"),
            created_by_event="weekly_review",
        )
        await session.commit()
        v2_id = v2.id

    # Second ACTIVE plan for SAME week raises IntegrityError
    with pytest.raises(IntegrityError):
        async with db_session_factory() as session:
            await repo.save_plan_version(
                session,
                user_id=user_id,
                version_number=3,
                week_start_date=w2,
                status=PlanStatus.ACTIVE,
                plan_json=_make_week_plan(w2).model_dump(mode="json"),
                created_by_event="duplicate",
            )
            await session.commit()

    # Lookup returns covering week
    async with db_session_factory() as session:
        p1 = await repo.get_active_plan_for_date(session, user_id, date(2026, 5, 20))
        p2 = await repo.get_active_plan_for_date(session, user_id, date(2026, 5, 25))
        assert p1 is not None and p1.id == v1_id
        assert p2 is not None and p2.id == v2_id

    # Daily check-in & missed check on Monday of week 2 use v2
    fake_bot = RecordingFakeBot()
    await run_daily_checkin_job(
        user_id,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=_now_at(date(2026, 5, 25)),
    )
    assert len(fake_bot.sent_messages) == 1
    assert "Upper" in fake_bot.sent_messages[0]["text"]

    inserted = await run_missed_check_job(
        user_id,
        session_factory=db_session_factory,
        now_fn=_now_at(date(2026, 5, 25), time(23, 59)),
    )
    assert inserted is True
    async with db_session_factory() as session:
        log = await repo.get_workout_log_for_session(session, v2_id, date(2026, 5, 25))
        assert log is not None and log.status == WorkoutStatus.MISSED


# ---------------------------------------------------------------------------
# 4. Weekly review: progression, low-adherence cap 0, restrictions/overrides/goal,
#    Looks good, Repeat this week, Failure + Try again
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_weekly_review_full_lifecycle(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)
    w2 = date(2026, 5, 25)
    user_id, v1_id = await _seed_user(
        db_session_factory, chat_id=7301, week_start=w1, goal=Goal.STRENGTH
    )

    # Complete all 3 Mon-Sat sessions with RPE 7 -> 100% adherence -> cap 10%
    async with db_session_factory() as session:
        for d in (date(2026, 5, 18), date(2026, 5, 20), date(2026, 5, 22)):
            await repo.insert_workout_log_if_absent(
                session,
                user_id=user_id,
                plan_version_id=v1_id,
                session_date=d,
                status=WorkoutStatus.DONE,
                rpe=7,
            )
        # Add an override (Mon w2 unavailable) and restriction (avoid burpees) reaching into w2
        await repo.create_schedule_override(
            session,
            user_id=user_id,
            start_date=w2,
            end_date=w2,
            unavailable=True,
        )
        await repo.create_user_restriction(
            session,
            user_id=user_id,
            kind="exercise",
            terms=["burpee"],
            start_date=w1,
            end_date=w2 + timedelta(days=6),
        )
        await session.commit()

    def _router(payload: dict[str, Any], sys_prompt: str) -> str:
        if "facts" in payload:
            return Explanation(
                summary="Drafted next week's plan.",
                why=["Completed all planned sessions."],
                impact="Volume stays within the safe progression cap.",
            ).model_dump_json()
        # Planner call: avoid Mon w2 (unavailable) by using Tue/Thu/Sat
        tue_reps = 10 if payload.get("repeat_previous_week") else 11
        next_plan = WeeklyPlan(
            week_start_date=w2,
            sessions=[
                _session(
                    w2 + timedelta(days=1),
                    muscles=[MuscleGroup.CHEST],
                    sets=3,
                    reps=tue_reps,
                ),
                _session(
                    w2 + timedelta(days=3),
                    focus=Focus.LOWER,
                    muscles=[MuscleGroup.QUADS],
                    ex_name="Bodyweight Squat",
                    sets=3,
                    reps=10,
                ),
                _session(
                    w2 + timedelta(days=5),
                    focus=Focus.PULL,
                    muscles=[MuscleGroup.BACK],
                    ex_name="Inverted Row",
                    sets=3,
                    reps=10,
                ),
            ],
        )
        return next_plan.model_dump_json()

    fake_groq = FakeGroqRouter(_router)
    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=_now_at(date(2026, 5, 24)),
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="fake-model",
        scheduler=scheduler,
    )

    ev_id = await run_weekly_review_job(
        user_id,
        v1_id,
        session_factory=db_session_factory,
    )
    assert ev_id is not None

    # Duplicate weekly_review_due for same plan_version_id is prevented
    dup_id = await run_weekly_review_job(
        user_id,
        v1_id,
        session_factory=db_session_factory,
    )
    assert dup_id is None

    res = await dispatcher.process_event(ev_id)
    assert res is not None and res.new_plan_version_id is not None
    w2_pending_id = res.new_plan_version_id

    # Verify planner received goal=strength, cap=10, override, and restriction
    planner_payload = fake_groq.payloads[0]
    assert planner_payload["goal"] == "strength"
    assert planner_payload["max_volume_increase_pct"] == 10
    assert planner_payload["restricted_exercise_terms"] == ["burpee"]
    assert len(planner_payload["overrides"]) == 1

    # Verify buttons on last message: Looks good + Repeat this week
    last_markup = fake_bot.sent_messages[-1]["reply_markup"]
    btn_texts = [b.text for row in last_markup.inline_keyboard for b in row]
    assert btn_texts == ["Looks good", "Repeat this week"]

    # Tap "Repeat this week" -> generates repeated plan with ONLY "Looks good" button
    app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=_now_at(date(2026, 5, 24)),
        llm_client=fake_groq,  # type: ignore[arg-type]
        llm_model="fake-model",
        scheduler=scheduler,
        event_dispatcher=dispatcher,
    )
    await app.initialize()
    try:
        await app.process_update(
            make_callback_update(fake_bot, 7301, f"wk:repeat:{w2_pending_id}", update_id=1)
        )
        if dispatcher.background_tasks:
            for task in list(dispatcher.background_tasks):
                await task

        repeat_markup = fake_bot.sent_messages[-1]["reply_markup"]
        repeat_btns = [b.text for row in repeat_markup.inline_keyboard for b in row]
        assert repeat_btns == ["Looks good"]

        async with db_session_factory() as session:
            new_pending = await repo.get_pending_plan_version_for_week(session, user_id, w2)
            assert new_pending is not None
            new_pending_id = new_pending.id

        # Tap "Looks good" -> activates w2 WITHOUT superseding w1!
        await app.process_update(
            make_callback_update(fake_bot, 7301, f"wk:ok:{new_pending_id}", update_id=2)
        )
        assert fake_bot.sent_messages[-1]["text"] == messages.WEEKLY_REVIEW_ACCEPTED_TEXT

        async with db_session_factory() as session:
            p1_after = await repo.get_plan_version_by_id(session, v1_id)
            p2_after = await repo.get_plan_version_by_id(session, new_pending_id)
            assert p1_after is not None and p1_after.status == PlanStatus.ACTIVE
            assert p2_after is not None and p2_after.status == PlanStatus.ACTIVE
    finally:
        await app.shutdown()


@pytest.mark.asyncio
async def test_weekly_review_failure_and_retry_and_nudge_and_catchup(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)
    w2 = date(2026, 5, 25)
    user_id, v1_id = await _seed_user(db_session_factory, chat_id=7401, week_start=w1)

    # Failure saves nothing and sends Try again button
    failing_groq = FakeGroqRouter(lambda _p, _s: TimeoutError("groq down"))
    fake_bot = RecordingFakeBot()
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=_now_at(date(2026, 5, 24)),
        llm_client=failing_groq,  # type: ignore[arg-type]
        llm_model="fake-model",
    )
    async with db_session_factory() as session:
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WEEKLY_REVIEW_DUE,
            payload_json={"plan_version_id": v1_id, "week_start_date": w1.isoformat()},
        )
        await session.commit()
        ev_id = ev.id

    await dispatcher.process_event(ev_id)
    assert fake_bot.sent_messages[-1]["text"] == messages.WEEKLY_REVIEW_FAILED_TEXT
    markup = fake_bot.sent_messages[-1]["reply_markup"]
    assert markup.inline_keyboard[0][0].callback_data == f"wk:retry:{w2.isoformat()}"
    async with db_session_factory() as session:
        assert await repo.get_pending_plan_version_for_week(session, user_id, w2) is None

    # Nudge sends once when pending, and does nothing when paused
    async with db_session_factory() as session:
        await repo.save_plan_version(
            session,
            user_id=user_id,
            version_number=2,
            week_start_date=w2,
            status=PlanStatus.PENDING_APPROVAL,
            plan_json=_make_week_plan(w2).model_dump(mode="json"),
            created_by_event="weekly_review",
        )
        await session.commit()

    sent = await run_plan_nudge_job(
        user_id, w2, bot=fake_bot, session_factory=db_session_factory
    )
    assert sent is True
    assert fake_bot.sent_messages[-1]["text"] == messages.WEEKLY_PLAN_NUDGE_TEXT

    # When safety_paused, nudge and weekly_review_job do nothing
    async with db_session_factory() as session:
        await repo.set_user_safety_pause(session, user_id, paused=True)
        await session.commit()

    assert (
        await run_plan_nudge_job(
            user_id, w2, bot=fake_bot, session_factory=db_session_factory
        )
        is False
    )
    assert (
        await run_weekly_review_job(
            user_id, v1_id, session_factory=db_session_factory
        )
        is None
    )


@pytest.mark.asyncio
async def test_startup_and_resume_weekly_review_catchup(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)  # ended Sunday May 24
    user_id, v1_id = await _seed_user(db_session_factory, chat_id=7501, week_start=w1)

    created_events: list[int] = []
    fake_bot = RecordingFakeBot()
    scheduler = create_scheduler()

    # Startup catch-up on Monday May 25 creates weekly_review_due
    await rebuild_jobs_and_catch_up(
        scheduler,
        bot=fake_bot,
        session_factory=db_session_factory,
        now_fn=_now_at(date(2026, 5, 25)),
        on_event_created=created_events.append,
    )
    async with db_session_factory() as session:
        assert await repo.has_event_for_plan_version(
            session, user_id, "weekly_review_due", v1_id
        )

    # Resume catch-up for a paused user whose week ended
    user2_id, v2_id = await _seed_user(db_session_factory, chat_id=7502, week_start=w1)
    async with db_session_factory() as session:
        await repo.set_user_safety_pause(session, user2_id, paused=True)
        await session.commit()

    app = build_telegram_application(
        bot=fake_bot,
        session_factory=db_session_factory,
        default_timezone="UTC",
        now_fn=_now_at(date(2026, 5, 25)),
    )
    await app.initialize()
    try:
        await app.process_update(
            make_callback_update(fake_bot, 7502, "safety:resume", update_id=1)
        )
        async with db_session_factory() as session:
            assert await repo.has_event_for_plan_version(
                session, user2_id, "weekly_review_due", v2_id
            )
    finally:
        await app.shutdown()


# ---------------------------------------------------------------------------
# 5. Multi-week fan-out vs single-week event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_week_fanout_and_single_week_missed(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)
    w2 = date(2026, 5, 25)
    user_id, v1_id = await _seed_user(db_session_factory, chat_id=7601, week_start=w1)

    async with db_session_factory() as session:
        await repo.save_plan_version(
            session,
            user_id=user_id,
            version_number=2,
            week_start_date=w2,
            status=PlanStatus.ACTIVE,
            plan_json=_make_week_plan(w2).model_dump(mode="json"),
            created_by_event="weekly_review",
        )
        # Override shortening sessions to 30 min across both weeks
        await repo.create_schedule_override(
            session,
            user_id=user_id,
            start_date=w1,
            end_date=w2 + timedelta(days=6),
            max_duration_min=30,
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_SCHEDULE_CHANGED,
            payload_json={"date": w1.isoformat()},
        )
        await session.commit()
        ev_id = ev.id

    def _fanout_router(payload: dict[str, Any], _sys: str) -> str:
        if "facts" in payload:
            return Explanation(
                summary="Shortened sessions to fit your schedule.",
                why=["Session length limit changed."],
                impact="Sessions fit inside 30 min.",
            ).model_dump_json()
        # Adaptation planner call: return current allowed sessions shortened to 30 min
        adapted = [
            Session.model_validate(s).model_copy(update={"duration_min": 30})
            for s in payload["current_sessions_on_allowed_dates"]
        ]
        return AdaptedSessionsOutput(sessions=adapted).model_dump_json()

    fake_bot = RecordingFakeBot()
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=_now_at(date(2026, 5, 18)),
        llm_client=FakeGroqRouter(_fanout_router),  # type: ignore[arg-type]
        llm_model="fake-model",
    )

    await dispatcher.process_event(ev_id)

    # Should have 2 messages naming each week in chronological order + 2 change logs
    assert len(fake_bot.sent_messages) == 2
    assert f"Week of {w1.isoformat()}" in fake_bot.sent_messages[0]["text"]
    assert f"Week of {w2.isoformat()}" in fake_bot.sent_messages[1]["text"]

    async with db_session_factory() as session:
        logs = await repo.list_recent_change_logs(session, user_id, limit=10)
        assert len(logs) == 2

    # Now test workout_missed on w1 -> adapts ONLY w1 (1 message, not 2)
    fake_bot._sent_messages.clear()
    async with db_session_factory() as session:
        await repo.insert_workout_log_if_absent(
            session,
            user_id=user_id,
            plan_version_id=v1_id,
            session_date=w1,
            status=WorkoutStatus.MISSED,
        )
        ev_miss = await repo.create_event(
            session,
            user_id=user_id,
            event_type=EVENT_WORKOUT_MISSED,
            payload_json={"plan_version_id": v1_id, "session_date": w1.isoformat()},
        )
        await session.commit()
        ev_miss_id = ev_miss.id

    def _miss_router(payload: dict[str, Any], _sys: str) -> str:
        if "facts" in payload:
            return Explanation(
                summary="Moved your missed session to Tuesday.",
                why=["Monday was missed."],
                impact="Kept your training days.",
            ).model_dump_json()
        # Move missed Mon session to Tue (May 19) with 30 min duration
        adapted = [
            Session.model_validate(s).model_copy(update={"duration_min": 30})
            for s in payload["current_sessions_on_allowed_dates"]
        ]
        adapted.append(
            _session(
                date(2026, 5, 19),
                focus=Focus.UPPER,
                muscles=[MuscleGroup.CHEST],
                duration_min=30,
            )
        )
        return AdaptedSessionsOutput(sessions=adapted).model_dump_json()

    dispatcher.llm_client = FakeGroqRouter(_miss_router)  # type: ignore[assignment]
    await dispatcher.process_event(ev_miss_id)
    assert len(fake_bot.sent_messages) == 1
    assert f"Week of {w2.isoformat()}" not in fake_bot.sent_messages[0]["text"]


@pytest.mark.asyncio
async def test_explainer_plain_exception_still_applies_plan_with_template_source(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    w1 = date(2026, 5, 18)
    user_id, v1_id = await _seed_user(db_session_factory, chat_id=7701, week_start=w1)

    async with db_session_factory() as session:
        await repo.create_user_restriction(
            session,
            user_id=user_id,
            kind="exercise",
            terms=["squat"],
            start_date=w1,
            end_date=None,
        )
        ev = await repo.create_event(
            session,
            user_id=user_id,
            event_type="restriction_added",
            payload_json={"date": w1.isoformat(), "terms": ["squat"]},
        )
        await session.commit()
        ev_id = ev.id

    def _planner_router(payload: dict[str, Any], _sys: str) -> str:
        adapted = []
        for raw_s in payload["current_sessions_on_allowed_dates"]:
            s = Session.model_validate(raw_s)
            if s.date == date(2026, 5, 20):
                s = s.model_copy(
                    update={
                        "exercises": [
                            ExerciseEntry(
                                name="Reverse Lunge",
                                muscle_group=MuscleGroup.QUADS,
                                equipment_required=EquipmentType.BODYWEIGHT,
                                sets=3,
                                reps=10,
                                rest_sec=60,
                            )
                        ]
                    }
                )
            adapted.append(s)
        return AdaptedSessionsOutput(sessions=adapted).model_dump_json()

    class _ExplainerPlainException:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs: Any) -> Any:
            raise RuntimeError("unexpected explainer crash")

    fake_bot = RecordingFakeBot()
    dispatcher = EventDispatcher(
        session_factory=db_session_factory,
        bot=fake_bot,
        now_fn=_now_at(w1),
        llm_client=FakeGroqRouter(_planner_router),  # type: ignore[arg-type]
        llm_model="fake-model",
        explainer_client=_ExplainerPlainException(),  # type: ignore[arg-type]
    )

    result = await dispatcher.process_event(ev_id)
    assert result is not None
    assert result.classification == "auto_apply"
    assert result.new_plan_version_id is not None
    assert result.change_log_id is not None

    async with db_session_factory() as session:
        new_plan = await repo.get_plan_version_by_id(session, result.new_plan_version_id)
        old_plan = await repo.get_plan_version_by_id(session, v1_id)
        cl = await repo.get_change_log_by_id(session, result.change_log_id)
        assert new_plan is not None and new_plan.status == PlanStatus.ACTIVE
        assert old_plan is not None and old_plan.status == PlanStatus.SUPERSEDED
        assert cl is not None
        assert cl.explanation_json["source"] == "template"
