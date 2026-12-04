"""Keep-right / wrong-way lane rules for PlaceholderInstinct."""

from __future__ import annotations

import math

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.types import (
    EmbodimentLimits,
    InstinctInput,
    LaneSample,
    Observation,
    Pose,
    RoamMission,
)
from tests.support import dual_carriage, eastbound_lane, rover_limits





@pytest.mark.asyncio
async def test_wrong_way_triggers_correction():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(eastbound_lane())
    # Facing west on an eastbound-only lane → illegal / wrong-way
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0, obstacle_range_left=10.0, obstacle_range_right=10.0),
            pose=Pose(10.0, -1.75, math.pi),
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.on_wrong_way
    assert out.drive == "crawl"
    # Prefer forward U-turn onto legal heading when landing lane exists
    assert brain.wants_uturn or all(d.x < 0 for d in out.path)
    if brain.wants_uturn:
        assert sum(1 for d in out.path if d.x < 0) < len(out.path) / 2
    else:
        assert all(d.x < 0 for d in out.path)
        assert any(abs(d.y) > 0.05 for d in out.path)


@pytest.mark.asyncio
async def test_legal_direction_does_not_flag_wrong_way():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(eastbound_lane())
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0, obstacle_range_left=10.0, obstacle_range_right=10.0),
            pose=Pose(5.0, -1.75, 0.0),
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert not brain.on_wrong_way
    assert out.drive in ("maintain", "accelerate")
    assert out.confidence >= 0.75
    assert all(d.x > 0 for d in out.path)


@pytest.mark.asyncio
async def test_prefers_keep_right_over_oncoming_lane():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(dual_carriage())
    # Eastbound near center — should stick to right (negative y) lane, not oncoming
    out = await brain.infer(
        InstinctInput(
            observation=Observation(timestamp=0.0, obstacle_range_ahead=10.0, obstacle_range_left=10.0, obstacle_range_right=10.0),
            pose=Pose(5.0, 0.0, 0.0),
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert not brain.on_wrong_way
    # Path world-y should trend toward right lane (~-1.75), i.e. ego -y
    assert sum(d.y for d in out.path) / len(out.path) < -0.2


@pytest.mark.asyncio
async def test_intersection_gap_not_wrong_way():
    """No nearby lane samples (painted gap) must not trigger reverse."""
    brain = PlaceholderInstinct()
    await brain.init({})
    # Lanes only far ahead — ego sits in a gap with nothing within radius
    lanes = [LaneSample(x=float(i), y=-1.75, theta=0.0) for i in range(20, 40)]
    brain.set_lanes(lanes)
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=10.0,
                obstacle_range_left=10.0,
                obstacle_range_right=10.0,
            ),
            pose=Pose(5.0, -1.75, 0.4),  # starting to yaw left
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert not brain.on_wrong_way
    assert all(d.x > 0 for d in out.path)


@pytest.mark.asyncio
async def test_summon_mid_turn_not_blocked_by_wrong_way():
    """Summon through a left turn must not reverse when sticky wrong-way was on."""
    from canopy.types import SummonMission

    brain = PlaceholderInstinct()
    await brain.init({})
    east = [LaneSample(x=float(i), y=0.0, theta=0.0) for i in range(0, 12)]
    north = [LaneSample(x=10.0, y=float(i), theta=math.pi / 2) for i in range(0, 12)]
    brain.set_lanes(east + north)
    pose = Pose(9.5, 0.3, math.pi / 3)
    brain._auto_reverse_ticks = 20
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=10.0,
                obstacle_range_left=10.0,
                obstacle_range_right=10.0,
            ),
            pose=pose,
            mission=SummonMission(goal=Pose(10.0, 8.0, math.pi / 2), arrive_radius=1.2),
            embodiment_limits=rover_limits(),
        )
    )
    assert not brain.on_wrong_way
    assert brain._auto_reverse_ticks == 0
    assert sum(1 for d in out.path if d.x < 0) < len(out.path) / 2
