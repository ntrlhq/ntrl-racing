"""The estop flag file gates a live run in both directions."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from canopy.runtime.loop import run_loop
from sim.world import SimWorld


def _config(tmp_path: Path) -> dict:
    return {
        "max_speed": 1.5,
        "max_accel": 2.0,
        "wheelbase": 0.25,
        "min_turn_radius": 0.3,
        "rover_radius": 0.15,
        "world": {"size": [10, 10], "obstacles": []},
        "spawn": {"x": 0, "y": 0, "theta": 0},
        "instinct": {"provider": "placeholder", "rate_hz": 10},
        "control": {"lookahead_dot_index": 2, "default_speed": 0.8},
        "log": {"path": str(tmp_path / "run_{timestamp}.jsonl")},
        "runtime": {"control_hz": 50, "duration_sec": 2},
    }


@pytest.mark.asyncio
async def test_estop_flag_holds_rover_still(tmp_path):
    config = _config(tmp_path)
    flag = tmp_path / ".canopy_estop"
    flag.write_text("1")
    result = await run_loop(
        config,
        world=SimWorld.from_config(config),
        duration_sec=1.0,
        realtime=False,
        software_estop_path=flag,
    )
    assert result.final_pose.x == pytest.approx(0.0, abs=1e-6)


@pytest.mark.asyncio
async def test_clearing_flag_releases_a_running_loop(tmp_path):
    config = _config(tmp_path)
    flag = tmp_path / ".canopy_estop"
    flag.write_text("1")

    async def clear_later() -> None:
        await asyncio.sleep(0.3)
        flag.unlink()

    clearer = asyncio.create_task(clear_later())
    result = await run_loop(
        config,
        world=SimWorld.from_config(config),
        duration_sec=1.5,
        realtime=True,
        software_estop_path=flag,
    )
    await clearer
    assert result.final_pose.x > 0.3


@pytest.mark.asyncio
async def test_config_estop_is_not_cleared_by_a_missing_flag(tmp_path):
    config = {**_config(tmp_path), "safety": {"software_estop": True}}
    result = await run_loop(
        config,
        world=SimWorld.from_config(config),
        duration_sec=1.0,
        realtime=False,
        software_estop_path=tmp_path / "absent",
    )
    assert result.final_pose.x == pytest.approx(0.0, abs=1e-6)
