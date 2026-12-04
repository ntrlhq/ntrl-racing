"""Roam / summon PlaceholderInstinct behavior."""

from __future__ import annotations

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.types import (
    EmbodimentLimits,
    InstinctInput,
    LaneSample,
    Observation,
    Pose,
    RoamMission,
    SummonMission,
)
from tests.support import rover_limits



@pytest.mark.asyncio
async def test_summon_stops_near_goal():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0),
            pose=Pose(0.0, 0.0, 0.0),
            mission=SummonMission(goal=Pose(0.5, 0.0, 0.0), arrive_radius=1.0),
            embodiment_limits=rover_limits(),
        )
    )
    assert out.drive == "stop"


@pytest.mark.asyncio
async def test_roam_action_stop_hold():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0),
            pose=Pose(0.0, 0.0, 0.0),
            mission=RoamMission(action="stop_hold"),
            embodiment_limits=rover_limits(),
        )
    )
    assert out.drive == "stop"


@pytest.mark.asyncio
async def test_roam_uses_lanes():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes([LaneSample(x=i * 0.5, y=0.0, theta=0.0) for i in range(1, 20)])
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0),
            pose=Pose(0.0, 0.0, 0.0),
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert out.drive in ("maintain", "accelerate")
    assert 5 <= len(out.path) <= 15
