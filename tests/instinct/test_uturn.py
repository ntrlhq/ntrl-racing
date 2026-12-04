"""Forward U-turn skill — placeholder Instinct demos for BC."""

from __future__ import annotations

import math

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.instinct.uturn import can_forward_uturn, goal_needs_uturn, uturn_path
from canopy.types import (
    EmbodimentLimits,
    InstinctInput,
    LaneSample,
    Observation,
    Pose,
    RoamMission,
    SummonMission,
)
from tests.support import dual_carriage, eastbound_lane, rover_limits





def test_can_uturn_requires_opposite_lane():
    pose = Pose(10.0, -1.75, 0.0)
    assert can_forward_uturn(pose, dual_carriage())
    assert not can_forward_uturn(pose, eastbound_lane())


def test_uturn_path_is_forward_arc():
    pose = Pose(10.0, -1.75, 0.0)
    path = uturn_path(pose, dual_carriage())
    assert path is not None
    assert len(path) >= 5
    # Forward U-turn — early dots ahead / lateral, not reverse latch
    assert sum(1 for d in path if d.x < 0) <= len(path) // 3
    assert any(abs(d.y) > 0.5 for d in path)


def test_goal_needs_uturn_behind():
    pose = Pose(10.0, -1.75, 0.0)
    assert goal_needs_uturn(pose, Pose(2.0, -1.75, 0.0))
    assert not goal_needs_uturn(pose, Pose(20.0, -1.75, 0.0))


@pytest.mark.asyncio
async def test_wrong_way_flag_stays_during_uturn_recovery():
    """HUD WRONG-WAY must not vanish the instant U-turn starts."""
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(dual_carriage())
    pose = Pose(10.0, -1.75, math.pi)
    obs = Observation(
        timestamp=0.0,
        obstacle_range_ahead=10.0,
        obstacle_range_left=10.0,
        obstacle_range_right=10.0,
    )
    out1 = await brain.infer(
        InstinctInput(
            observation=obs,
            pose=pose,
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.on_wrong_way and brain.wants_uturn
    assert out1.drive == "crawl"
    # Second tick still mid U-turn, still facing wrong-way
    out2 = await brain.infer(
        InstinctInput(
            observation=obs,
            pose=pose,
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.wants_uturn
    assert brain.on_wrong_way
    assert out2.drive == "crawl"


@pytest.mark.asyncio
async def test_wrong_way_uturn_on_one_way_too():
    """One-way wrong-way still U-turns onto the legal heading (learnable)."""
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(eastbound_lane())
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=10.0,
                obstacle_range_left=10.0,
                obstacle_range_right=10.0,
            ),
            pose=Pose(10.0, -1.75, math.pi),
            mission=RoamMission(),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.on_wrong_way
    assert brain.wants_uturn
    assert out.drive == "crawl"
    assert sum(1 for d in out.path if d.x < 0) < len(out.path) / 2


@pytest.mark.asyncio
async def test_summon_behind_triggers_uturn():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(dual_carriage())
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=10.0,
                obstacle_range_left=10.0,
                obstacle_range_right=10.0,
            ),
            pose=Pose(15.0, -1.75, 0.0),
            mission=SummonMission(goal=Pose(3.0, -1.75, 0.0), arrive_radius=1.2),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.wants_uturn
    assert out.drive == "crawl"
    assert any(abs(d.y) > 0.4 for d in out.path)


@pytest.mark.asyncio
async def test_manual_uturn_uses_lane_planner():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(dual_carriage())
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=10.0,
                obstacle_range_left=10.0,
                obstacle_range_right=10.0,
            ),
            pose=Pose(10.0, -1.75, 0.0),
            mission=RoamMission(action="u_turn"),
            embodiment_limits=rover_limits(),
        )
    )
    assert brain.wants_uturn
    assert out.drive == "crawl"
    assert len(out.path) >= 5
