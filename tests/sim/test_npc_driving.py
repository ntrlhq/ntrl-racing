"""NPC sim driving: no reverse cruise; open paths + U-turn/turn replan."""

from __future__ import annotations

import math
import random

from canopy.types import LaneSample, Pose
from sim.scene_loader import (
    NpcState,
    build_forward_lane_path,
    build_uturn_path,
    replan_npc_path,
    step_npcs,
)


def _east_road() -> list[LaneSample]:
    east = [LaneSample(x=float(i), y=-1.75, theta=0.0) for i in range(0, 40)]
    west = [LaneSample(x=float(i), y=1.75, theta=math.pi) for i in range(0, 40)]
    return east + west


def test_forward_path_never_reverses():
    lanes = _east_road()
    pose = Pose(5.0, -1.75, 0.0)
    path = build_forward_lane_path(pose, lanes, count=16)
    assert len(path) >= 2
    heading = pose.theta
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        if math.hypot(dx, dy) < 1e-6:
            continue
        seg = math.atan2(dy, dx)
        assert math.cos(((seg - heading + math.pi) % (2 * math.pi)) - math.pi) > -0.2
        heading = seg
    # Ends further east than start — not back at origin
    assert path[-1][0] > path[0][0] + 2.0


def test_uturn_lands_opposite_direction():
    lanes = _east_road()
    pose = Pose(20.0, -1.75, 0.0)
    path = build_uturn_path(pose, lanes)
    assert len(path) >= 6
    # Late points should trend west (opposite lane) or at least not be a straight reverse line
    mid = path[len(path) // 2]
    end = path[-1]
    # U-turn arc leaves the original heading
    assert abs(end[1] - pose.y) > 0.5 or end[0] < mid[0]


def test_step_does_not_wrap_to_reverse():
    lanes = _east_road()
    rng = random.Random(0)
    npc = NpcState(
        id="n",
        pose=Pose(5.0, -1.75, 0.0),
        parked=False,
        speed=8.0,
        path=[(5.0, -1.75), (8.0, -1.75), (11.0, -1.75)],
        path_index=0,
    )
    # Drive past end of short path many times — should replan, never snap west of start via wrap
    xs = []
    for _ in range(200):
        step_npcs([npc], 0.05, lanes=lanes, rng=rng)
        xs.append(npc.pose.x)
    # No sudden teleport to far behind original path start from modulo wrap
    for i in range(1, len(xs)):
        assert xs[i] - xs[i - 1] > -3.5  # allow U-turn westward, but not instant wrap jump


def test_replan_produces_path():
    lanes = _east_road()
    npc = NpcState(id="n", pose=Pose(10.0, -1.75, 0.0), parked=False, speed=2.0)
    replan_npc_path(npc, lanes, rng=random.Random(1))
    assert len(npc.path) >= 2
    assert npc.path_index == 0
