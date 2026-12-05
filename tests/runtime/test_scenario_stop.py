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


@pytest.mark.asyncio
async def test_stay_on_track_assert_fires_when_off_corridor(tmp_path):
    """A lap corridor placed far from the drive line must trip stay_on_track."""
    import yaml

    scenario = {
        "name": "off_track_probe",
        "world": {"size": [40, 40], "obstacles": []},
        "agent": {"spawn": {"x": 0, "y": 0, "theta": 0}, "embodiment": "configs/rc_rover.yaml"},
        "instinct": {"provider": "placeholder"},
        "mission": {"type": "idle"},
        "duration_sec": 2,
        "lap": {
            "centerline": [[0.0, 50.0], [10.0, 50.0], [10.0, 60.0], [0.0, 60.0]],
            "half_width": 2.0,
        },
        "assert": [{"type": "stay_on_track", "max_off_track_sec": 0.5}],
    }
    path = tmp_path / "off_track.yaml"
    path.write_text(yaml.safe_dump(scenario))
    result, failures = await run_scenario(str(path))
    assert result.off_track_sec is not None and result.off_track_sec > 0.5
    assert any("stay_on_track" in f for f in failures), failures


@pytest.mark.asyncio
async def test_stay_on_track_assert_passes_on_corridor(tmp_path):
    """Driving along the corridor centerline must not trip stay_on_track."""
    import yaml

    scenario = {
        "name": "on_track_probe",
        "world": {"size": [40, 40], "obstacles": []},
        "agent": {"spawn": {"x": 0, "y": 0, "theta": 0}, "embodiment": "configs/rc_rover.yaml"},
        "instinct": {"provider": "placeholder"},
        "mission": {"type": "idle"},
        "duration_sec": 2,
        "lap": {
            "centerline": [[-5.0, 0.0], [10.0, 0.0], [20.0, 0.0]],
            "half_width": 3.0,
        },
        "assert": [{"type": "stay_on_track", "max_off_track_sec": 8.0}],
    }
    path = tmp_path / "on_track.yaml"
    path.write_text(yaml.safe_dump(scenario))
    result, failures = await run_scenario(str(path))
    assert not any("stay_on_track" in f for f in failures), failures
