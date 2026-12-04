"""Summon follows the road network (turns), not a straight cut to the goal."""

from __future__ import annotations

import math

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.instinct.summon_route import summon_route_path
from canopy.types import (
    EmbodimentLimits,
    InstinctInput,
    LaneSample,
    Observation,
    Pose,
    SummonMission,
)
from tests.support import rover_limits



def _l_roads() -> list[LaneSample]:
    """Eastbound then northbound L — like going down a street and turning left."""
    east = [LaneSample(x=float(i), y=-1.75, theta=0.0) for i in range(0, 22)]
    # Northbound right lane (heading +y): lateral right → +x
    north = [LaneSample(x=21.75, y=float(i), theta=math.pi / 2) for i in range(0, 22)]
    return east + north


def test_summon_route_goes_around_l_not_diagonal():
    lanes = _l_roads()
    pose = Pose(2.0, -1.75, 0.0)
    goal = Pose(21.75, 16.0, math.pi / 2)
    path = summon_route_path(pose, goal, lanes, spacing=0.25, n=10)
    assert path is not None
    assert len(path) >= 5
    # Early dots should be mostly forward along the eastbound street (small |y|)
    # A straight cut toward the goal would pull hard left (+y) immediately.
    early = path[:4]
    mean_y = sum(abs(d.y) for d in early) / len(early)
    mean_x = sum(d.x for d in early) / len(early)
    assert mean_x > mean_y
    assert mean_y < 1.2


@pytest.mark.asyncio
async def test_summon_instinct_uses_route_not_chord():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(_l_roads())
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=20.0,
                obstacle_range_left=20.0,
                obstacle_range_right=20.0,
            ),
            pose=Pose(2.0, -1.75, 0.0),
            mission=SummonMission(goal=Pose(21.75, 16.0, 0.0), arrive_radius=1.2),
            embodiment_limits=rover_limits(),
        )
    )
    assert out.drive in ("maintain", "accelerate", "crawl")
    assert all(d.x > -0.2 for d in out.path)  # not reverse recovery
    # Must not look like a pure diagonal to the NE corner
    assert abs(out.path[2].y) < out.path[2].x
