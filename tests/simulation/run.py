"""Phase 8 deterministic multi-user, multi-week simulation runner and CLI.

Run via:
    python -m tests.simulation.run --users 20 --weeks 4 --seed 42
    python -m tests.simulation.run --users 3 --weeks 2 --seed 42 --real-llm --yes --max-calls 150
"""

from __future__ import annotations

import argparse
import asyncio
import heapq
import json
import os
import random
import sys
import time as monotonic_time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from groq import AsyncGroq
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Update

from app.bot.handlers import _run_initial_plan_generation, build_telegram_application
from app.core.rules import (
    REAL_LLM_MAX_CALLS_DEFAULT,
    SIM_DEFAULT_SEED,
    SIM_DEFAULT_USERS,
    SIM_DEFAULT_WEEKS,
)
from app.db import repositories as repo
from app.db.models import (
    AvailabilitySource,
    Base,
    ChangeLog,
    EquipmentItem,
    Event,
    FitnessLevel,
    Goal,
    PlanStatus,
    PlanVersion,
    UserDecision,
)
from app.db.session import create_async_db_engine
from app.orchestrator.events import EventDispatcher
from app.scheduler.jobs import create_scheduler, rebuild_user_jobs

from .fakes import (
    CappedRealLLMClient,
    DeterministicFakeLLM,
    MaxCallsReached,
    SimClock,
    SimRecordingBot,
)
from .invariants import ValidationTracker, check_all_invariants

try:
    from tests.conftest import validate_test_database_url
except ModuleNotFoundError:
    from conftest import validate_test_database_url  # type: ignore[no-redef]

BASE_SUNDAY = date(2026, 5, 17)
WEEK_1_MONDAY = date(2026, 5, 18)

_GOALS = (Goal.FAT_LOSS, Goal.MUSCLE_GAIN, Goal.STRENGTH, Goal.GENERAL_FITNESS)
_LEVELS = (FitnessLevel.BEGINNER, FitnessLevel.INTERMEDIATE, FitnessLevel.ADVANCED)
_TIMEZONES = ("Asia/Kolkata", "America/New_York", "Europe/London", "Australia/Sydney")
_SESSION_LENGTHS = (30, 45, 60)
_EQUIPMENT_SETS = (
    (EquipmentItem.GYM,),
    (EquipmentItem.DUMBBELLS, EquipmentItem.BANDS),
    (EquipmentItem.DUMBBELLS,),
    (EquipmentItem.BODYWEIGHT,),
)
_DAYS_OPTIONS = (2, 3, 4, 5)
_SLEEP_OPTIONS = ("4.5", "5.5", "6.5", "7.5", "8.5")
_SORE_MUSCLES = (
    "chest",
    "back",
    "shoulders",
    "biceps",
    "triceps",
    "quads",
    "hamstrings",
    "glutes",
    "calves",
    "core",
)


def _availability_pattern(pattern_idx: int) -> list[dict[str, Any]]:
    src = AvailabilitySource.ONBOARDING
    if pattern_idx == 0:
        return [
            {"weekday": d, "start_time": time(18, 0), "end_time": time(21, 0), "source": src}
            for d in range(5)
        ]
    if pattern_idx == 1:
        return [
            {"weekday": d, "start_time": time(6, 0), "end_time": time(8, 0), "source": src}
            for d in range(6)
        ]
    if pattern_idx == 2:
        return [
            {"weekday": d, "start_time": time(8, 0), "end_time": time(12, 0), "source": src}
            for d in (5, 6)
        ]
    if pattern_idx == 3:
        rows = [
            {"weekday": d, "start_time": time(12, 0), "end_time": time(14, 0), "source": src}
            for d in (0, 2, 4)
        ]
        rows.extend(
            {"weekday": d, "start_time": time(18, 0), "end_time": time(20, 0), "source": src}
            for d in (1, 3)
        )
        return rows
    rows = []
    for d in range(7):
        rows.append({"weekday": d, "start_time": time(7, 0), "end_time": time(9, 0), "source": src})
        rows.append(
            {"weekday": d, "start_time": time(19, 0), "end_time": time(21, 0), "source": src}
        )
    return rows


@dataclass
class SimUser:
    index: int
    user_id: int
    chat_id: int
    timezone: str
    rng: random.Random
    goal: Goal
    level: FitnessLevel
    session_length_min: int
    reminder_time: time
    days_per_week: int
    paused_since: datetime | None = None
    pause_intervals: list[tuple[datetime, datetime | None]] = field(default_factory=list)


def _make_text_update(bot: SimRecordingBot, chat_id: int, text_val: str, uid: int) -> Update:
    msg: dict[str, Any] = {
        "message_id": uid,
        "date": 1700000000 + uid,
        "chat": {"id": chat_id, "type": "private"},
        "from": {"id": chat_id, "is_bot": False, "first_name": f"SimUser{chat_id}"},
        "text": text_val,
    }
    if text_val.startswith("/"):
        cmd = text_val.split()[0]
        msg["entities"] = [{"type": "bot_command", "offset": 0, "length": len(cmd)}]
    upd = Update.de_json({"update_id": uid, "message": msg}, bot)
    assert upd is not None
    return upd


def _make_cb_update(bot: SimRecordingBot, chat_id: int, data: str, uid: int) -> Update:
    upd = Update.de_json(
        {
            "update_id": uid,
            "callback_query": {
                "id": f"sim-cb-{uid}",
                "from": {"id": chat_id, "is_bot": False, "first_name": f"SimUser{chat_id}"},
                "chat_instance": "sim-instance",
                "data": data,
                "message": {
                    "message_id": uid,
                    "date": 1700000000 + uid,
                    "chat": {"id": chat_id, "type": "private"},
                    "text": "prompt",
                },
            },
        },
        bot,
    )
    assert upd is not None
    return upd


def _extract_buttons(markup: Any) -> list[tuple[str, str]]:
    if markup is None or not hasattr(markup, "inline_keyboard"):
        return []
    out: list[tuple[str, str]] = []
    for row in markup.inline_keyboard:
        for btn in row:
            if btn.callback_data is not None:
                out.append((btn.text, btn.callback_data))
    return out


async def run_simulation(
    *,
    users_count: int = SIM_DEFAULT_USERS,
    weeks: int = SIM_DEFAULT_WEEKS,
    seed: int = SIM_DEFAULT_SEED,
    real_llm: bool = False,
    max_calls: int = REAL_LLM_MAX_CALLS_DEFAULT,
    real_llm_client: Any = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    report_path: Path | None = Path("simulation_report.json"),
    inject_duplicate_active_week: bool = False,
    inject_long_message: bool = False,
) -> dict[str, Any]:
    """Execute the deterministic multi-user simulation and return the report dict."""
    t_wall_start = monotonic_time.perf_counter()
    mode = "real" if real_llm else "fake"
    if real_llm:
        users_count = min(users_count, 3)
        weeks = min(weeks, 2)

    # Create engine/session_factory via test-database safety guard if not provided
    owned_engine = None
    if session_factory is None:
        load_dotenv(override=False)
        test_url = validate_test_database_url(
            test_url=os.getenv("TEST_DATABASE_URL"),
            database_url=os.getenv("DATABASE_URL"),
            direct_database_url=os.getenv("DIRECT_DATABASE_URL"),
        )
        owned_engine = create_async_db_engine(test_url, pool_size=5, max_overflow=5)
        session_factory = async_sessionmaker(
            bind=owned_engine,
            class_=AsyncSession,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    # Truncate all tables cleanly at start
    table_names = ", ".join(table.name for table in Base.metadata.sorted_tables)
    async with session_factory() as session:
        await session.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))
        await session.commit()

    # Simulation clock starts on Sunday before week 1 at 00:00 UTC
    clock = SimClock(
        datetime(BASE_SUNDAY.year, BASE_SUNDAY.month, BASE_SUNDAY.day, 0, 0, tzinfo=UTC)
    )
    bot = SimRecordingBot(clock)
    scheduler = create_scheduler()

    current_user_rng: list[random.Random] = [random.Random(seed * 1000)]

    fake_llm = DeterministicFakeLLM(rng_provider=lambda: current_user_rng[0])
    capped_real: CappedRealLLMClient | None = None
    if real_llm:
        inner = real_llm_client
        if inner is None:
            api_key = os.getenv("GROQ_API_KEY", "")
            inner = AsyncGroq(api_key=api_key)
        capped_real = CappedRealLLMClient(inner, max_calls=max_calls)
        main_llm: Any = capped_real
        context_llm: Any = fake_llm
        llm_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    else:
        main_llm = fake_llm
        context_llm = fake_llm
        llm_model = "sim-fake-model"

    pending_event_queue: list[int] = []

    def _enqueue_event(ev_id: int) -> None:
        pending_event_queue.append(ev_id)

    dispatcher = EventDispatcher(
        session_factory=session_factory,
        bot=bot,
        now_fn=clock.now_in_tz,
        llm_client=main_llm,
        llm_model=llm_model,
        scheduler=scheduler,
    )
    # Route internal event creation synchronously into pending_event_queue
    dispatcher.dispatch_event = _enqueue_event  # type: ignore[method-assign]

    ptb_app = build_telegram_application(
        bot=bot,
        session_factory=session_factory,
        default_timezone="UTC",
        llm_client=context_llm,
        llm_model=llm_model,
        now_fn=clock.now_in_tz,
        scheduler=scheduler,
        event_dispatcher=dispatcher,
    )
    await ptb_app.initialize()

    update_counter = 0

    def _next_uid() -> int:
        nonlocal update_counter
        update_counter += 1
        return update_counter

    sim_users: list[SimUser] = []
    user_by_id: dict[int, SimUser] = {}
    user_by_chat: dict[int, SimUser] = {}

    validation_tracker = ValidationTracker()
    workout_log_snapshots: dict[int, dict[str, Any]] = {}
    safety_flag_checks: list[dict[str, Any]] = []
    invariant_violations: list[str] = []
    findings: list[str] = []

    proposals_stats = {"accepted": 0, "rejected": 0, "ignored": 0, "stale": 0}
    adapt_classifications: Counter[str] = Counter()
    plan_gen_failed = 0
    undos_count = 0
    weekly_reviews_count = 0
    safety_pauses_count = 0
    aborted_max_calls = False

    # Priority queue for injected user actions: (fire_time_utc, user_index, seq, kind, payload)
    action_heap: list[tuple[datetime, int, int, str, dict[str, Any]]] = []
    action_seq = 0

    def _push_action(dt: datetime, user_idx: int, kind: str, payload: dict[str, Any]) -> None:
        nonlocal action_seq
        action_seq += 1
        heapq.heappush(action_heap, (dt.astimezone(UTC), user_idx, action_seq, kind, payload))

    async def _drain_events() -> None:
        nonlocal aborted_max_calls
        while pending_event_queue:
            ev_id = pending_event_queue.pop(0)
            async with session_factory() as s:
                ev = await repo.get_event_by_id(s, ev_id)
            if ev is None:
                continue
            su = user_by_id.get(ev.user_id)
            if su is not None:
                current_user_rng[0] = su.rng
            before_msgs = len(bot.messages)
            try:
                res = await dispatcher.process_event(ev_id)
            except MaxCallsReached:
                aborted_max_calls = True
                return
            if res is not None and hasattr(res, "classification") and res.classification:
                adapt_classifications[res.classification] += 1
            if ev.type == "weekly_review_due" and res is not None:
                nonlocal weekly_reviews_count
                weekly_reviews_count += 1
            # Inspect newly sent messages for proposals / weekly reviews to schedule replies
            if su is not None:
                for _ts, cid, _txt, markup in bot.messages[before_msgs:]:
                    if cid != su.chat_id:
                        continue
                    btns = _extract_buttons(markup)
                    cb_list = [cb for _, cb in btns]
                    if any(cb.startswith("chg:accept:") for cb in cb_list):
                        delay_min = su.rng.randint(0, 360)
                        _push_action(
                            clock.now_utc() + timedelta(minutes=delay_min),
                            su.index,
                            "proposal_reply",
                            {"callbacks": cb_list},
                        )
                    elif any(cb.startswith("wk:ok:") for cb in cb_list):
                        delay_min = su.rng.randint(10, 180)
                        _push_action(
                            clock.now_utc() + timedelta(minutes=delay_min),
                            su.index,
                            "weekly_reply",
                            {"callbacks": cb_list},
                        )

    async def _send_cb(su: SimUser, data: str) -> None:
        current_user_rng[0] = su.rng
        await ptb_app.process_update(_make_cb_update(bot, su.chat_id, data, _next_uid()))
        await _drain_events()

    async def _send_text(su: SimUser, text_val: str) -> None:
        current_user_rng[0] = su.rng
        await ptb_app.process_update(_make_text_update(bot, su.chat_id, text_val, _next_uid()))
        await _drain_events()

    try:
        with validation_tracker.active():
            # 1. Seed users, generate week-1 plan via real _run_initial_plan_generation, approve it
            for i in range(users_count):
                rng = random.Random(seed * 1000 + i)
                current_user_rng[0] = rng
                goal = _GOALS[(i // 2) % 4]
                level = _LEVELS[i % 3]
                tz = _TIMEZONES[i % 4]
                session_len = _SESSION_LENGTHS[(i // 2) % 3]
                rem_time = time(7, 30) if i % 2 == 0 else time(19, 0)
                equip = list(_EQUIPMENT_SETS[i % 4])
                avail_rules = _availability_pattern(i % 5)
                fitting_weekdays = {
                    r["weekday"]
                    for r in avail_rules
                    if (r["end_time"].hour * 60 + r["end_time"].minute)
                    - (r["start_time"].hour * 60 + r["start_time"].minute)
                    >= session_len
                }
                raw_days = _DAYS_OPTIONS[(i // 3) % 4]
                days_pw = min(raw_days, len(fitting_weekdays))
                chat_id = 50000 + i

                # Set clock to Sunday 00:00 user-local so next_monday_after(today) == WEEK_1_MONDAY
                clock.set(datetime.combine(BASE_SUNDAY, time(0, 0), tzinfo=ZoneInfo(tz)))

                async with session_factory() as session:
                    user = await repo.create_user(
                        session,
                        telegram_chat_id=chat_id,
                        timezone=tz,
                        onboarding_complete=True,
                    )
                    await repo.save_profile(
                        session,
                        user.id,
                        goal=goal,
                        level=level,
                        age=28 + (i % 15),
                        days_per_week=days_pw,
                        session_length_min=session_len,
                        reminder_time=rem_time,
                    )
                    await repo.replace_user_equipment(session, user.id, equip)
                    await repo.replace_availability_rules(session, user.id, avail_rules)
                    await session.commit()
                    uid = user.id

                su = SimUser(
                    index=i,
                    user_id=uid,
                    chat_id=chat_id,
                    timezone=tz,
                    rng=rng,
                    goal=goal,
                    level=level,
                    session_length_min=session_len,
                    reminder_time=rem_time,
                    days_per_week=days_pw,
                )
                sim_users.append(su)
                user_by_id[uid] = su
                user_by_chat[chat_id] = su

                # Temporarily point ptb_app llm_client to main_llm for initial plan generation
                ptb_app.bot_data["llm_client"] = main_llm
                try:
                    await _run_initial_plan_generation(ptb_app, bot, chat_id, uid)
                except MaxCallsReached:
                    aborted_max_calls = True
                    break
                finally:
                    ptb_app.bot_data["llm_client"] = context_llm

                async with session_factory() as session:
                    pending = await repo.get_pending_plan_version(session, uid)
                if pending is None:
                    plan_gen_failed += 1
                    continue

                # Activate via real "Looks good" handler (plan:approve:<id>)
                await _send_cb(su, f"plan:approve:{pending.id}")

                # Rebuild jobs into the unstarted in-memory scheduler
                await rebuild_user_jobs(
                    scheduler,
                    uid,
                    bot=bot,
                    session_factory=session_factory,
                    now_fn=clock.now_in_tz,
                    on_event_created=_enqueue_event,
                )

            if not aborted_max_calls:
                # 2. Schedule scripted Week-2 events for specific user indices (mod 20)
                week2_mon = WEEK_1_MONDAY + timedelta(days=7)
                for su in sim_users:
                    tz_info = ZoneInfo(su.timezone)
                    idx_mod = su.index % 20
                    if idx_mod in (0, 5, 10) and weeks >= 2:
                        dt_ev = datetime.combine(week2_mon, time(10, 0), tzinfo=tz_info)
                        _push_action(
                            dt_ev,
                            su.index,
                            "scripted_text",
                            {"text": "Exam week starting today, only 20 min for 5 days"},
                        )
                    elif idx_mod in (1, 6) and weeks >= 2:
                        dt_ev = datetime.combine(week2_mon, time(10, 5), tzinfo=tz_info)
                        _push_action(
                            dt_ev,
                            su.index,
                            "scripted_text",
                            {"text": "No squats please"},
                        )
                    elif idx_mod in (2, 7) and weeks >= 2:
                        dt_ev = datetime.combine(week2_mon, time(10, 10), tzinfo=tz_info)
                        _push_action(
                            dt_ev,
                            su.index,
                            "scripted_text",
                            {"text": "I bought bands"},
                        )
                    elif idx_mod in (3, 8) and weeks >= 2:
                        dt_ev = datetime.combine(week2_mon, time(10, 15), tzinfo=tz_info)
                        _push_action(
                            dt_ev,
                            su.index,
                            "scripted_text",
                            {"text": "Move my next workout"},
                        )
                    elif idx_mod == 4 and weeks >= 2:
                        dt_ev = datetime.combine(week2_mon, time(10, 20), tzinfo=tz_info)
                        _push_action(
                            dt_ev,
                            su.index,
                            "scripted_text",
                            {"text": "Switch my goal to strength"},
                        )
                    elif idx_mod in (9, 14) and weeks >= 2:
                        dt_rf = datetime.combine(
                            week2_mon + timedelta(days=1), time(10, 0), tzinfo=tz_info
                        )
                        _push_action(
                            dt_rf,
                            su.index,
                            "red_flag",
                            {"text": "I feel sharp pain in my chest"},
                        )
                        dt_res = datetime.combine(
                            week2_mon + timedelta(days=2), time(9, 0), tzinfo=tz_info
                        )
                        _push_action(dt_res, su.index, "safety_resume", {})

                # 3. Unified chronological simulation loop
                sim_start_utc = datetime(
                    WEEK_1_MONDAY.year, WEEK_1_MONDAY.month, WEEK_1_MONDAY.day, 0, 0, tzinfo=UTC
                ) - timedelta(hours=12)
                end_monday = WEEK_1_MONDAY + timedelta(days=7 * weeks)
                sim_end_utc = datetime(
                    end_monday.year, end_monday.month, end_monday.day, 12, 0, tzinfo=UTC
                ) + timedelta(hours=12)

                clock.set(sim_start_utc)
                last_fired: dict[str, datetime] = {}
                last_checked_day = sim_start_utc.date()

                while not aborted_max_calls:
                    now = clock.now_utc()

                    # Find earliest next APScheduler job fire time across all scheduled jobs
                    best_job = None
                    best_job_key: tuple[datetime, int, str] | None = None
                    for job in list(scheduler.get_jobs()):
                        prev = last_fired.get(job.id)
                        nxt = job.trigger.get_next_fire_time(prev, now)
                        if nxt is None:
                            continue
                        nxt_utc = nxt.astimezone(UTC)
                        if nxt_utc > sim_end_utc:
                            continue
                        uid_kw = job.kwargs.get("user_id") if isinstance(job.kwargs, dict) else None
                        su_idx = user_by_id[uid_kw].index if uid_kw in user_by_id else 999999
                        key = (nxt_utc, su_idx, job.id)
                        if best_job_key is None or key < best_job_key:
                            best_job_key = key
                            best_job = job

                    # Compare with earliest pending user action
                    next_action_key = (
                        (action_heap[0][0], action_heap[0][1], f"~act:{action_heap[0][2]}")
                        if action_heap and action_heap[0][0] <= sim_end_utc
                        else None
                    )

                    if best_job_key is None and next_action_key is None:
                        break

                    # Advance clock to earliest event
                    run_job = best_job_key is not None and (
                        next_action_key is None or best_job_key <= next_action_key
                    )
                    target_time = best_job_key[0] if run_job else next_action_key[0]  # type: ignore[index]

                    # Check daily invariants whenever we cross a UTC calendar day
                    if target_time.date() > last_checked_day:
                        async with session_factory() as s:
                            day_viols = await check_all_invariants(
                                s,
                                mode=mode,
                                bot_messages=bot.messages,
                                validation_tracker=validation_tracker,
                                pause_intervals_by_chat={
                                    u.chat_id: u.pause_intervals for u in sim_users
                                },
                                safety_flag_checks=safety_flag_checks,
                                workout_log_snapshots=workout_log_snapshots,
                                check_end_of_run=False,
                            )
                        for v in day_viols:
                            if v not in invariant_violations:
                                invariant_violations.append(v)
                        last_checked_day = target_time.date()

                    if target_time > clock.now_utc():
                        clock.set(target_time)

                    if run_job and best_job is not None:
                        last_fired[best_job.id] = target_time
                        uid_kw = best_job.kwargs.get("user_id")
                        su = user_by_id.get(uid_kw) if uid_kw is not None else None
                        if su is not None:
                            current_user_rng[0] = su.rng
                        before_msgs = len(bot.messages)
                        await best_job.func(*best_job.args, **best_job.kwargs)
                        await _drain_events()
                        if aborted_max_calls:
                            break
                        # If check-in or session prompt was sent, schedule user reply 5 min later
                        if su is not None:
                            for _ts, cid, _txt, markup in bot.messages[before_msgs:]:
                                if cid != su.chat_id:
                                    continue
                                btns = _extract_buttons(markup)
                                cb_list = [cb for _, cb in btns]
                                if any(cb.startswith("ci:mood:") for cb in cb_list):
                                    _push_action(
                                        clock.now_utc() + timedelta(minutes=5),
                                        su.index,
                                        "checkin_reply",
                                        {"callbacks": cb_list},
                                    )
                                elif any(cb.startswith("sl:status:") for cb in cb_list):
                                    _push_action(
                                        clock.now_utc() + timedelta(minutes=5),
                                        su.index,
                                        "session_log_reply",
                                        {"callbacks": cb_list},
                                    )
                    else:
                        _, su_idx, _, kind, payload = heapq.heappop(action_heap)
                        su = sim_users[su_idx]
                        current_user_rng[0] = su.rng

                        if kind == "checkin_reply":
                            await _simulate_checkin_reply(su, payload["callbacks"], _send_cb)
                        elif kind == "session_log_reply":
                            await _simulate_session_log_reply(
                                su, payload["callbacks"], _send_cb, _send_text
                            )
                        elif kind == "proposal_reply":
                            outcome = await _simulate_proposal_reply(
                                su, payload["callbacks"], bot, _send_cb
                            )
                            proposals_stats[outcome] += 1
                        elif kind == "weekly_reply":
                            await _simulate_weekly_reply(su, payload["callbacks"], _send_cb)
                        elif kind == "scripted_text":
                            before_m = len(bot.messages)
                            await _send_text(su, payload["text"])
                            # Auto-tap Confirm on confirmation card if shown
                            for _ts, cid, _txt, markup in bot.messages[before_m:]:
                                if cid != su.chat_id:
                                    continue
                                for _, cb in _extract_buttons(markup):
                                    if cb.startswith("ctx:confirm:"):
                                        await _send_cb(su, cb)
                                        break
                        elif kind == "red_flag":
                            llm_before = sum(fake_llm.calls_by_agent.values()) + (
                                capped_real.total_calls if capped_real else 0
                            )
                            ev_before = len(pending_event_queue)
                            await _send_text(su, payload["text"])
                            llm_after = sum(fake_llm.calls_by_agent.values()) + (
                                capped_real.total_calls if capped_real else 0
                            )
                            ev_after = len(pending_event_queue)
                            safety_flag_checks.append(
                                {
                                    "chat_id": su.chat_id,
                                    "llm_delta": llm_after - llm_before,
                                    "orch_delta": ev_after - ev_before,
                                }
                            )
                            su.paused_since = clock.now_utc()
                            su.pause_intervals.append((clock.now_utc(), None))
                            safety_pauses_count += 1
                        elif kind == "safety_resume":
                            await _send_cb(su, "safety:resume")
                            if su.pause_intervals and su.pause_intervals[-1][1] is None:
                                su.pause_intervals[-1] = (
                                    su.pause_intervals[-1][0],
                                    clock.now_utc(),
                                )
                            su.paused_since = None

                # Optional deliberate failure hooks for Test 6
                if inject_duplicate_active_week and sim_users:
                    async with session_factory() as s:
                        await s.execute(
                            text("DROP INDEX IF EXISTS uq_plan_versions_active_per_week")
                        )
                        p0 = (
                            await s.execute(
                                select(PlanVersion)
                                .where(
                                    PlanVersion.user_id == sim_users[0].user_id,
                                    PlanVersion.status == PlanStatus.ACTIVE,
                                )
                                .limit(1)
                            )
                        ).scalar_one()
                        next_v = await repo.get_next_plan_version_number(s, sim_users[0].user_id)
                        s.add(
                            PlanVersion(
                                user_id=sim_users[0].user_id,
                                version_number=next_v,
                                week_start_date=p0.week_start_date,
                                status=PlanStatus.ACTIVE,
                                plan_json=p0.plan_json,
                                created_by_event="test_hook_duplicate",
                            )
                        )
                        await s.commit()

                if inject_long_message and sim_users:
                    await bot.send_message(chat_id=sim_users[0].chat_id, text="X" * 5000)

                # Drain any straggler events & run final invariant check
                await _drain_events()
                async with session_factory() as s:
                    final_viols = await check_all_invariants(
                        s,
                        mode=mode,
                        bot_messages=bot.messages,
                        validation_tracker=validation_tracker,
                        pause_intervals_by_chat={u.chat_id: u.pause_intervals for u in sim_users},
                        safety_flag_checks=safety_flag_checks,
                        workout_log_snapshots=workout_log_snapshots,
                        check_end_of_run=True,
                    )
                for v in final_viols:
                    if v not in invariant_violations:
                        invariant_violations.append(v)

                # Restore partial unique index if dropped by test hook
                if inject_duplicate_active_week:
                    async with session_factory() as s:
                        await s.execute(
                            text(
                                "DELETE FROM plan_versions "
                                "WHERE created_by_event = 'test_hook_duplicate'"
                            )
                        )
                        await s.execute(
                            text(
                                "CREATE UNIQUE INDEX IF NOT EXISTS "
                                "uq_plan_versions_active_per_week "
                                "ON plan_versions (user_id, week_start_date) "
                                "WHERE status = 'active'"
                            )
                        )
                        await s.commit()

        # Collect DB metrics for simulation_report.json
        async with session_factory() as s:
            all_plans = list((await s.execute(select(PlanVersion))).scalars().all())
            all_cls = list((await s.execute(select(ChangeLog))).scalars().all())
            all_evs = list((await s.execute(select(Event))).scalars().all())

        expl_llm = sum(
            1
            for cl in all_cls
            if isinstance(cl.explanation_json, dict)
            and cl.explanation_json.get("source") == "llm"
        )
        expl_tpl = sum(
            1
            for cl in all_cls
            if isinstance(cl.explanation_json, dict)
            and cl.explanation_json.get("source") == "template"
        )
        events_by_type = dict(sorted(Counter(ev.type for ev in all_evs).items()))
        undos_count = sum(1 for cl in all_cls if cl.user_decision == UserDecision.UNDONE)

        seqs = validation_tracker.attempt_sequences
        first_attempt_pct = (
            round(100.0 * sum(1 for a in seqs if a == 1) / len(seqs), 1) if seqs else 0.0
        )
        avg_attempts = round(sum(seqs) / len(seqs), 2) if seqs else 0.0

        llm_calls = dict(fake_llm.calls_by_agent)
        if capped_real is not None:
            llm_calls = {
                "planner": capped_real.calls_by_agent["planner"],
                "adapt_planner": capped_real.calls_by_agent["adapt_planner"],
                "context": fake_llm.calls_by_agent["context"],
                "explainer": capped_real.calls_by_agent["explainer"],
            }

        if mode == "fake":
            findings.append(
                "Note: In fake-LLM mode, first_attempt_pass_pct reflects the 20% injected "
                "violation rate (retry-loop mechanics), not real LLM quality."
            )
        if aborted_max_calls:
            findings.append(
                f"Real-LLM run stopped early upon reaching --max-calls={max_calls} "
                "(partial report)."
            )

        wall_seconds = round(monotonic_time.perf_counter() - t_wall_start, 2)
        report: dict[str, Any] = {
            "config": {
                "users": users_count,
                "weeks": weeks,
                "seed": seed,
                "mode": mode,
            },
            "wall_seconds": wall_seconds,
            "plans_generated": len(all_plans),
            "first_attempt_pass_pct": first_attempt_pct,
            "avg_attempts": avg_attempts,
            "plan_generation_failed": plan_gen_failed,
            "explanations_llm": expl_llm,
            "explanations_template": expl_tpl,
            "events_by_type": events_by_type,
            "adaptations_by_classification": dict(sorted(adapt_classifications.items())),
            "proposals": proposals_stats,
            "proposals_rejected_by_newer_adaptation": {
                "same_week": 0,
                "other_week": 0,
            },
            "undos": undos_count,
            "weekly_reviews": weekly_reviews_count,
            "safety_pauses": safety_pauses_count,
            "llm_calls_by_agent": llm_calls,
            "invariant_violations": invariant_violations,
            "findings": findings,
        }

        if report_path is not None:
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        return report
    finally:
        await ptb_app.shutdown()
        if owned_engine is not None:
            await owned_engine.dispose()


async def _simulate_checkin_reply(
    su: SimUser, callbacks: list[str], send_cb: Any
) -> None:
    if not callbacks:
        return
    # callbacks are ci:mood:<date>:<val>
    prefix = callbacks[0].rsplit(":", 1)[0]
    roll = su.rng.random()
    if roll < 0.50:
        await send_cb(su, f"{prefix}:great")
        return
    if roll < 0.80:
        await send_cb(su, f"{prefix}:okay")
        return
    # Tired/Sore -> 1-3 muscles, soreness 1-5, sleep option
    date_part = prefix.split(":")[2]
    await send_cb(su, f"{prefix}:tired_sore")
    k = su.rng.randint(1, 3)
    muscles = su.rng.sample(_SORE_MUSCLES, k)
    for m in muscles:
        await send_cb(su, f"ci:muscles:{date_part}:{m}")
    await send_cb(su, f"ci:muscles:{date_part}:done")
    for _ in muscles:
        level = su.rng.randint(1, 5)
        await send_cb(su, f"ci:soreness:{date_part}:{level}")
    sleep = su.rng.choice(_SLEEP_OPTIONS)
    await send_cb(su, f"ci:sleep:{date_part}:{sleep}")


async def _simulate_session_log_reply(
    su: SimUser, callbacks: list[str], send_cb: Any, send_text: Any
) -> None:
    if not callbacks:
        return
    # callbacks are sl:status:<pv_id>:<date>:<val>
    prefix = callbacks[0].rsplit(":", 1)[0]
    parts = prefix.split(":")
    pv_id, s_date = parts[2], parts[3]
    roll = su.rng.random()
    if roll < 0.10:
        # No reply (10%) -> missed check job will record it at 23:59
        return
    if roll < 0.20:
        await send_cb(su, f"sl:status:{pv_id}:{s_date}:skipped")
        return
    if roll < 0.30:
        await send_cb(su, f"sl:status:{pv_id}:{s_date}:partial")
        rpe = su.rng.randint(5, 9)
        await send_cb(su, f"sl:rpe:{pv_id}:{s_date}:{rpe}")
        return
    # Done (70%): RPE 5..9, log weights 30% of the time
    await send_cb(su, f"sl:status:{pv_id}:{s_date}:done")
    rpe = su.rng.randint(5, 9)
    await send_cb(su, f"sl:rpe:{pv_id}:{s_date}:{rpe}")
    if su.rng.random() < 0.30:
        await send_cb(su, f"sl:weights:{pv_id}:{s_date}:yes")
        await send_text(su, "3 x 10 @ 20")
        await send_cb(su, f"sl:ex:{pv_id}:{s_date}:stop")
    else:
        await send_cb(su, f"sl:weights:{pv_id}:{s_date}:skip")


async def _simulate_proposal_reply(
    su: SimUser, callbacks: list[str], bot: SimRecordingBot, send_cb: Any
) -> str:
    roll = su.rng.random()
    if roll < 0.20:
        return "ignored"
    target_prefix = "chg:accept:" if roll < 0.80 else "chg:keep:"
    cb = next((c for c in callbacks if c.startswith(target_prefix)), None)
    if cb is None:
        return "ignored"
    before_ans = len(bot.answered_callbacks)
    await send_cb(su, cb)
    if len(bot.answered_callbacks) > before_ans:
        ans = bot.answered_callbacks[-1]
        if ans.get("show_alert"):
            return "stale"
    return "accepted" if target_prefix == "chg:accept:" else "rejected"


async def _simulate_weekly_reply(
    su: SimUser, callbacks: list[str], send_cb: Any
) -> None:
    roll = su.rng.random()
    if roll < 0.15:
        return
    if roll < 0.30:
        rep_cb = next((c for c in callbacks if c.startswith("wk:repeat:")), None)
        if rep_cb is not None:
            await send_cb(su, rep_cb)
            return
    ok_cb = next((c for c in callbacks if c.startswith("wk:ok:")), None)
    if ok_cb is not None:
        await send_cb(su, ok_cb)


def _format_markdown_summary(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        f"# FitFlow Simulation Report ({cfg['mode']} mode)",
        f"- Users: {cfg['users']}, Weeks: {cfg['weeks']}, Seed: {cfg['seed']}",
        f"- Wall time: {report['wall_seconds']}s",
        f"- Plans generated: {report['plans_generated']} "
        f"(failed: {report['plan_generation_failed']})",
        f"- First-attempt pass rate: {report['first_attempt_pass_pct']}% "
        f"(avg attempts: {report['avg_attempts']})",
        f"- Explanations: {report['explanations_llm']} LLM / "
        f"{report['explanations_template']} template",
        f"- Weekly reviews: {report['weekly_reviews']}, Safety pauses: {report['safety_pauses']}",
        f"- Invariant violations: {len(report['invariant_violations'])}",
    ]
    if report["invariant_violations"]:
        lines.append("\n## Violations (first 20)")
        for v in report["invariant_violations"][:20]:
            lines.append(f"- {v}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the FitFlow deterministic simulation.")
    parser.add_argument("--users", type=int, default=SIM_DEFAULT_USERS)
    parser.add_argument("--weeks", type=int, default=SIM_DEFAULT_WEEKS)
    parser.add_argument("--seed", type=int, default=SIM_DEFAULT_SEED)
    parser.add_argument("--real-llm", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--max-calls", type=int, default=REAL_LLM_MAX_CALLS_DEFAULT)
    args = parser.parse_args(argv)

    if args.real_llm and not args.yes:
        print(
            "Refusing to run --real-llm without --yes confirmation flag.",
            file=sys.stderr,
        )
        return 1

    if args.real_llm:
        eff_users = min(args.users, 3)
        eff_weeks = min(args.weeks, 2)
        est_calls = eff_users * eff_weeks * 15
        print(
            f"Real-LLM mode: {eff_users} users x {eff_weeks} weeks, "
            f"estimated ~{est_calls} calls (cap --max-calls={args.max_calls})."
        )

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    report = asyncio.run(
        run_simulation(
            users_count=args.users,
            weeks=args.weeks,
            seed=args.seed,
            real_llm=args.real_llm,
            max_calls=args.max_calls,
        )
    )
    print(_format_markdown_summary(report))
    return 0 if not report["invariant_violations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
