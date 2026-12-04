"""Sidewalk samples, lane-count width, pedestrian walkways."""

from __future__ import annotations

import math

from canopy.types import Pose, SOFT_OBSTACLE_KINDS
from sim.scene_loader import (
    PedestrianState,
    _road_lane_samples,
    _road_sidewalk_samples,
    parse_scene,
    pedestrian_obstacles,
    step_pedestrians,
)


def _straight(*, lane_count: int = 2, sidewalks: bool = True, crosswalk: bool = False) -> dict:
    return {
        "id": "r1",
        "kind": "straight",
        "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
        "length": 12.0,
        "lane_count": lane_count,
        "lane_width": 3.5,
        "sidewalks": sidewalks,
        "sidewalk_width": 1.5,
        "crosswalk": crosswalk,
    }


def test_sidewalk_samples_on_straight():
    samples = _road_sidewalk_samples(_straight())
    assert len(samples) >= 2
    # Sidewalks sit outside the carriageway (± half_road + sw/2)
    ys = sorted({round(s.y, 3) for s in samples})
    assert min(ys) < -3.5
    assert max(ys) > 3.5


def test_lane_count_rebuild_widens_carriageway():
    """Driveable mesh width and sidewalk offset grow with lane_count."""
    sw1 = _road_sidewalk_samples(_straight(lane_count=1))
    sw4 = _road_sidewalk_samples(_straight(lane_count=4))
    assert len(sw1) >= 2 and len(sw4) >= 2
    span1 = max(abs(s.y) for s in sw1)
    span4 = max(abs(s.y) for s in sw4)
    assert span4 > span1 + 3.0
    # Carriageway lane samples also present for both counts
    assert len(_road_lane_samples(_straight(lane_count=1))) >= 2
    assert len(_road_lane_samples(_straight(lane_count=4))) >= 2


def test_curve_sweep_pi_over_2_turns_about_90_deg():
    road = {
        "id": "c1",
        "kind": "curve",
        "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
        "length": 12.0,
        "lane_count": 2,
        "lane_width": 3.5,
        "sweep": math.pi / 2,
        "sidewalks": True,
    }
    samples = _road_lane_samples(road)
    assert len(samples) >= 4
    dth = (samples[-1].theta - samples[0].theta + math.pi) % (2 * math.pi) - math.pi
    assert abs(abs(dth) - math.pi / 2) < 0.15


def test_pedestrian_path_has_waypoints_on_sidewalk():
    scene = {
        "meta": {"name": "t", "size": [40, 40]},
        "ego_spawn": {"x": 0, "y": 0, "theta": 0},
        "roads": [_straight()],
        "props": [],
        "npcs": [],
        "pedestrians": [
            {"id": "p1", "pose": {"x": 1.0, "y": -4.5, "theta": 0.0}, "speed": 1.2},
        ],
    }
    world = parse_scene(scene)
    assert len(world.walkways) >= 2
    assert len(world.pedestrians) == 1
    assert len(world.pedestrians[0].path) >= 2


def test_step_pedestrians_advances_pose():
    walkways = _road_sidewalk_samples(_straight())
    ped = PedestrianState(
        id="p1",
        pose=Pose(1.0, -4.25, 0.0),
        path=[(1.0, -4.25), (6.0, -4.25), (10.0, -4.25)],
        path_index=0,
        speed=2.0,
    )
    x0 = ped.pose.x
    for _ in range(40):
        step_pedestrians([ped], 0.05, walkways=walkways)
    assert ped.pose.x > x0 + 0.5


def test_pedestrian_obstacle_is_soft_kind():
    ped = PedestrianState(id="p1", pose=Pose(2.0, 0.0, 0.0))
    obs = pedestrian_obstacles([ped])
    assert len(obs) == 1
    assert obs[0].kind == "pedestrian"
    assert "pedestrian" in SOFT_OBSTACLE_KINDS
