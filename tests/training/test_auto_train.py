"""Auto-train scoring + goal sampling."""

from __future__ import annotations

import math
import random

from canopy.train.auto_eval import EpisodeScore, sample_summon_goal
from canopy.types import LaneSample, Pose


def test_episode_success_reward():
    s = EpisodeScore(arrived=True, collided=False, timed_out=False, duration_sec=20.0)
    assert s.success
    assert s.reward > 0.5


def test_episode_collision_fails():
    s = EpisodeScore(arrived=True, collided=True, timed_out=False)
    assert not s.success
    assert s.reward < 0


def test_sample_goal_far_enough():
    lanes = [LaneSample(x=float(i), y=0.0, theta=0.0) for i in range(0, 40)]
    ego = Pose(0.0, 0.0, 0.0)
    rng = random.Random(1)
    goal = sample_summon_goal(lanes, ego, rng=rng, min_dist=8.0, max_dist=35.0)
    d = math.hypot(goal.x - ego.x, goal.y - ego.y)
    assert d >= 8.0 - 1e-6


def test_auto_train_defaults_to_instinct_teacher():
    from canopy.train.auto_eval import AutoTrainState

    assert AutoTrainState().force_source == "instinct"


def test_sample_goal_never_trivial_when_lanes_nearby_only():
    """All samples inside arrival radius must not become an instant 'success' goal."""
    lanes = [LaneSample(x=0.3, y=0.0, theta=0.0), LaneSample(x=0.6, y=0.1, theta=0.0)]
    ego = Pose(0.0, 0.0, 0.0)
    goal = sample_summon_goal(lanes, ego, rng=random.Random(0), min_dist=8.0, max_dist=35.0)
    d = math.hypot(goal.x - ego.x, goal.y - ego.y)
    assert d >= 8.0 - 1e-6


def test_buffer_keeps_stop_label():
    from canopy.train.auto_eval import buffer_sample_from_instinct
    from canopy.types import PathDot

    row = buffer_sample_from_instinct(
        t=0.0,
        pose=Pose(0.0, 0.0, 0.0),
        instinct_path=[PathDot(x=0.2 * (i + 1), y=0.0) for i in range(10)],
        instinct_drive="stop",
        cmd_v=0.0,
        cmd_k=0.0,
        vx=0.0,
        omega=0.0,
        image=None,
        episode=0,
        teacher="instinct",
    )
    assert row["teacher_drive"] == "stop"


def test_open_ground_goal_avoids_hard_rocks():
    from canopy.types import Obstacle

    ego = Pose(0.0, 0.0, 0.0)
    rocks = [
        Obstacle(type="circle", center=(21.5, 0.0), radius=0.8, kind="rock"),
        Obstacle(type="circle", center=(0.0, 20.0), radius=0.8, kind="tree"),
    ]
    for i in range(15):
        goal = sample_summon_goal(
            [],
            ego,
            rng=random.Random(i),
            min_dist=8.0,
            max_dist=35.0,
            obstacles=rocks,
            world_size=(80.0, 80.0),
        )
        d = math.hypot(goal.x - ego.x, goal.y - ego.y)
        assert d >= 8.0 - 1e-6
        for ob in rocks:
            ox, oy = ob.center
            assert math.hypot(goal.x - ox, goal.y - oy) >= ob.radius + 2.4


def test_open_ground_goal_scales_on_small_map():
    from sim.worldgen import goal_distance_bounds

    ego = Pose(0.0, 0.0, 0.0)
    size = (10.0, 10.0)
    lo, hi = goal_distance_bounds(size)
    goal = sample_summon_goal(
        [],
        ego,
        rng=random.Random(0),
        min_dist=8.0,
        max_dist=35.0,
        obstacles=[],
        world_size=size,
    )
    d = math.hypot(goal.x - ego.x, goal.y - ego.y)
    assert lo - 1e-6 <= d <= hi + 1e-6
    assert abs(goal.x) <= 5.0 + 1e-6
    assert abs(goal.y) <= 5.0 + 1e-6
