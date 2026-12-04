"""Phase 8 simulation tests: small run, determinism, broken-invariant hooks, real-LLM cap, slow."""

from __future__ import annotations

from pathlib import Path

import pytest
from simulation.fakes import DeterministicFakeLLM
from simulation.run import main as sim_cli_main
from simulation.run import run_simulation


@pytest.mark.timeout(900)
@pytest.mark.asyncio
async def test_simulation_small_run_and_determinism(
    migrated_test_db: str,
    tmp_path: Path,
) -> None:
    _ = migrated_test_db
    r1_path = tmp_path / "sim1.json"
    r2_path = tmp_path / "sim2.json"

    rep1 = await run_simulation(
        users_count=5,
        weeks=2,
        seed=42,
        report_path=r1_path,
    )
    assert rep1["invariant_violations"] == []
    assert rep1["config"] == {"users": 5, "weeks": 2, "seed": 42, "mode": "fake"}
    assert rep1["plans_generated"] >= 5
    assert r1_path.exists()

    rep2 = await run_simulation(
        users_count=5,
        weeks=2,
        seed=42,
        report_path=r2_path,
    )
    assert rep2["invariant_violations"] == []

    # Identical report content apart from wall_seconds
    cmp1 = {k: v for k, v in rep1.items() if k != "wall_seconds"}
    cmp2 = {k: v for k, v in rep2.items() if k != "wall_seconds"}
    assert cmp1 == cmp2


@pytest.mark.timeout(600)
@pytest.mark.asyncio
async def test_simulation_broken_hooks_catch_invariant_1_and_7(
    migrated_test_db: str,
) -> None:
    _ = migrated_test_db
    rep_dup = await run_simulation(
        users_count=2,
        weeks=1,
        seed=42,
        report_path=None,
        inject_duplicate_active_week=True,
    )
    assert any("Invariant 1:" in v for v in rep_dup["invariant_violations"])

    rep_long = await run_simulation(
        users_count=2,
        weeks=1,
        seed=42,
        report_path=None,
        inject_long_message=True,
    )
    assert any("Invariant 7:" in v for v in rep_long["invariant_violations"])


@pytest.mark.timeout(300)
@pytest.mark.asyncio
async def test_simulation_real_llm_max_calls_and_yes_guard(
    migrated_test_db: str,
    tmp_path: Path,
) -> None:
    _ = migrated_test_db
    # Refuses to start --real-llm without --yes
    rc = sim_cli_main(["--users", "2", "--weeks", "1", "--real-llm"])
    assert rc == 1

    # With a fake inner client and low --max-calls, stops at cap and writes partial report
    import random

    inner_fake = DeterministicFakeLLM(rng_provider=lambda: random.Random(123))
    out_path = tmp_path / "partial_real.json"
    rep = await run_simulation(
        users_count=3,
        weeks=2,
        seed=42,
        real_llm=True,
        max_calls=3,
        real_llm_client=inner_fake,
        report_path=out_path,
    )
    assert out_path.exists()
    assert rep["config"]["mode"] == "real"
    total_real_calls = (
        rep["llm_calls_by_agent"]["planner"]
        + rep["llm_calls_by_agent"]["adapt_planner"]
        + rep["llm_calls_by_agent"]["explainer"]
    )
    assert total_real_calls <= 3
    assert any("max-calls" in f for f in rep["findings"])


@pytest.mark.slow
@pytest.mark.timeout(3600)
@pytest.mark.asyncio
async def test_simulation_full_default_20_users_4_weeks(
    migrated_test_db: str,
) -> None:
    _ = migrated_test_db
    rep = await run_simulation(
        users_count=20,
        weeks=4,
        seed=42,
        report_path=Path("simulation_report.json"),
    )
    assert rep["invariant_violations"] == []
    assert rep["config"] == {"users": 20, "weeks": 4, "seed": 42, "mode": "fake"}
    assert rep["plans_generated"] >= 20
