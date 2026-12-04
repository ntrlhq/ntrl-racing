"""Soft markers (cones) — Instinct bypass, not Canopy hard-stop."""

from __future__ import annotations

import numpy as np
import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from canopy.perceive.heuristic import HeuristicPerception
from canopy.types import (
    ActuatorCommand,
    EmbodimentLimits,
    IdleMission,
    InstinctInput,
    Observation,
    Obstacle,
    Pose,
)
from sim.world import SimWorld


def test_cone_excluded_from_hard_range():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.9, 0.0), radius=0.25, kind="cone")],
    )
    assert world.range_ahead(corridor_half_width=0.45) == pytest.approx(10.0)


def test_cone_in_soft_range():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.9, 0.0), radius=0.25, kind="cone")],
    )
    d = world.range_ahead(corridor_half_width=0.45, soft=True)
    assert d < 1.5


def test_bush_is_soft_rock_is_hard():
    bush_world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.9, 0.0), radius=0.35, kind="bush")],
    )
    assert bush_world.range_ahead(corridor_half_width=0.45) == pytest.approx(10.0)
    assert bush_world.range_ahead(corridor_half_width=0.45, soft=True) < 1.5
    rock_world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(1.2, 0.0), radius=0.4, kind="rock")],
    )
    assert rock_world.range_ahead(corridor_half_width=0.45) < 1.5
    assert rock_world.range_ahead(corridor_half_width=0.45, soft=True) == pytest.approx(10.0)


def test_hard_obstacle_still_in_range():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(1.2, 0.0), radius=0.3, kind="building_box")],
    )
    d = world.range_ahead(corridor_half_width=0.45)
    assert d < 1.5


def test_range_bundle_matches_six_scans():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[
            Obstacle(type="circle", center=(2.0, 0.0), radius=0.4, kind="rock"),
            Obstacle(type="circle", center=(1.5, 1.6), radius=0.35, kind="bush"),
            Obstacle(type="circle", center=(3.0, -1.6), radius=0.7, kind="tree"),
        ],
    )
    hw, flank = 0.75, 1.6
    b = world.range_bundle(corridor_half_width=hw, flank=flank)
    assert b["obstacle_range_ahead"] == pytest.approx(world.range_ahead(corridor_half_width=hw))
    assert b["obstacle_range_left"] == pytest.approx(
        world.range_ahead(corridor_half_width=hw, lateral_offset=flank)
    )
    assert b["obstacle_range_right"] == pytest.approx(
        world.range_ahead(corridor_half_width=hw, lateral_offset=-flank)
    )
    assert b["soft_range_ahead"] == pytest.approx(world.range_ahead(corridor_half_width=hw, soft=True))
    assert b["soft_range_left"] == pytest.approx(
        world.range_ahead(corridor_half_width=hw, lateral_offset=flank, soft=True)
    )
    assert b["soft_range_right"] == pytest.approx(
        world.range_ahead(corridor_half_width=hw, lateral_offset=-flank, soft=True)
    )


def test_cone_still_collides():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.5, 0.0), radius=0.25, kind="cone")],
        rover_radius=0.15,
    )
    before = world.pose.x
    world.step(ActuatorCommand(target_velocity=2.0, target_curvature=0.0), dt=0.05)
    assert world.pose.x < before + 0.4


@pytest.mark.asyncio
async def test_heuristic_cone_is_soft_not_hard():
    h, w = 180, 320
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (30, 35, 32)
    img[110:150, 145:175] = (220, 110, 40)
    p = HeuristicPerception()
    await p.init({"max_range_m": 18.0})
    world = await p.process(Observation(timestamp=0.0, image=img))
    assert world.range_ahead is None or world.range_ahead >= 10.0
    assert world.soft_range_ahead is not None
    assert world.soft_range_ahead < 8.0


@pytest.mark.asyncio
async def test_instinct_bypasses_soft_cone_no_reverse():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=12.0,
                obstacle_range_left=12.0,
                obstacle_range_right=12.0,
                soft_range_ahead=1.2,
                soft_range_left=5.0,
                soft_range_right=0.8,
            ),
            pose=Pose(0.0, 0.0, 0.0),
            mission=IdleMission(),
            embodiment_limits=EmbodimentLimits(
                max_speed=1.5, max_accel=2.0, wheelbase=0.25, min_turn_radius=0.3
            ),
        )
    )
    assert not brain.wants_reverse
    assert out.drive == "crawl"
    assert all(d.x > 0 for d in out.path)
    # Prefer left (clearer soft flank)
    assert any(d.y > 0.2 for d in out.path)


@pytest.mark.asyncio
async def test_soft_bypass_avoids_hard_wall_on_clear_soft_flank():
    """Sim soft ranges are max when empty — must still respect hard left/right."""
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(
        InstinctInput(
            observation=Observation(
                timestamp=0.0,
                obstacle_range_ahead=12.0,
                obstacle_range_left=0.5,  # hard wall on left
                obstacle_range_right=12.0,
                soft_range_ahead=1.0,
                soft_range_left=10.0,  # soft clear (would wrongly look open)
                soft_range_right=10.0,
            ),
            pose=Pose(0.0, 0.0, 0.0),
            mission=IdleMission(),
            embodiment_limits=EmbodimentLimits(
                max_speed=1.5, max_accel=2.0, wheelbase=0.25, min_turn_radius=0.3
            ),
        )
    )
    assert out.drive == "crawl"
    # Must not steer into the hard-left wall
    assert all(d.y <= 0.15 for d in out.path) or any(d.y < -0.15 for d in out.path)
