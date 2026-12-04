"""Every PlaceholderInstinct output honours the InstinctOutput contract."""

from __future__ import annotations

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.types import Pose, RoamMission, SummonMission
from tests.support import dual_carriage, instinct_input


def _assert_contract(out) -> None:
    assert 5 <= len(out.path) <= 15
    assert all(dot.t > 0.0 for dot in out.path)
    assert all(b.t > a.t for a, b in zip(out.path, out.path[1:]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ranges",
    [
        (5.0, 10.0, 10.0),
        (1.0, 5.0, 0.5),
        (0.5, 0.4, 0.4),
        (None, None, None),
    ],
)
async def test_free_driving_outputs_hold_contract(ranges):
    ahead, left, right = ranges
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(instinct_input(ahead, left=left, right=right))
    _assert_contract(out)


@pytest.mark.asyncio
async def test_stop_hold_emits_full_path():
    brain = PlaceholderInstinct()
    await brain.init({})
    mission = RoamMission(action="stop_hold")
    out = await brain.infer(instinct_input(10.0, left=10.0, right=10.0, mission=mission))
    assert out.drive == "stop"
    _assert_contract(out)

    # sticky: still stopped on later ticks
    out = await brain.infer(instinct_input(10.0, left=10.0, right=10.0, mission=mission))
    assert out.drive == "stop"
    _assert_contract(out)


@pytest.mark.asyncio
async def test_summon_arrival_stop_emits_full_path():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(
        instinct_input(
            10.0,
            pose=Pose(0.0, 0.0, 0.0),
            mission=SummonMission(goal=Pose(0.2, 0.0, 0.0), arrive_radius=1.0),
        )
    )
    assert out.drive == "stop"
    _assert_contract(out)


@pytest.mark.asyncio
async def test_lane_following_path_timestamps_are_positive():
    brain = PlaceholderInstinct()
    await brain.init({})
    brain.set_lanes(dual_carriage())
    out = await brain.infer(instinct_input(10.0, left=10.0, right=10.0, pose=Pose(5.0, -1.75, 0.0)))
    _assert_contract(out)
