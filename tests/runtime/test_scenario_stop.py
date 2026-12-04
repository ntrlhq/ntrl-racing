"""Headless stop-before-obstacle scenario test."""

from __future__ import annotations

from pathlib import Path

import pytest

from canopy.runtime.loop import run_loop, run_scenario
from sim.world import SimWorld
from tests.support import REPO_ROOT

SCENARIO = REPO_ROOT / "sim" / "scenarios" / "stop_before_obstacle.yaml"


@pytest.mark.asyncio
async def test_scenario_handles_obstacle():
    result, failures = await run_scenario(str(SCENARIO))
    assert not failures, failures
    assert not result.collided
    assert Path(result.log_path).exists()
    # Either cleared past the obstacle or stayed safe / reversed
    assert result.final_pose.x > 0.3 or result.min_obstacle_distance >= 0.5


@pytest.mark.asyncio
async def test_rover_moves_when_path_clear():
    config = {
        "max_speed": 1.5,
        "max_accel": 2.0,
        "wheelbase": 0.25,
        "min_turn_radius": 0.3,
        "rover_radius": 0.15,
        "world": {"size": [10, 10], "obstacles": []},
        "spawn": {"x": 0, "y": 0, "theta": 0},
        "instinct": {"provider": "placeholder", "rate_hz": 10},
        "control": {"lookahead_dot_index": 2, "default_speed": 0.8},
        "log": {"path": "logs/test_clear_{timestamp}.jsonl"},
        "runtime": {"control_hz": 50, "duration_sec": 2},
    }
    world = SimWorld.from_config(config)
    result = await run_loop(config, world=world, duration_sec=2.0, realtime=False)
    assert result.final_pose.x > 0.5
    assert not result.collided
