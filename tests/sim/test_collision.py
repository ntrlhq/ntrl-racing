"""Stage 0: hard collision — ego cannot tunnel through obstacles."""

from __future__ import annotations

from canopy.types import ActuatorCommand, Obstacle, Pose
from sim.world import SimWorld


def test_collision_rejects_pose_no_tunnel():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="box", center=(1.0, 0.0), size=(1.0, 1.0))],
        rover_radius=0.15,
        max_speed=5.0,
    )
    start = Pose(world.pose.x, world.pose.y, world.pose.theta)
    # Drive straight into the building for many ticks
    for _ in range(80):
        world.step(ActuatorCommand(target_velocity=3.0, target_curvature=0.0), dt=0.05)

    assert world.collided
    # Must not end up on the far side of the box (center x=1, half-width 0.5 → face ~0.5)
    assert world.pose.x < 0.55
    assert world.pose.x >= start.x - 0.01  # may stick at contact, never past through
    assert not world.pose_collides()  # resting pose is outside / non-penetrating


def test_circle_obstacle_blocks_forward():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.8, 0.0), radius=0.3)],
        rover_radius=0.15,
        max_speed=4.0,
    )
    for _ in range(40):
        world.step(ActuatorCommand(target_velocity=2.0, target_curvature=0.0), dt=0.05)
    assert world.collided
    assert world.pose.x < 0.55


def test_large_dt_cannot_tunnel_thin_wall():
    """Endpoint-only collision would jump past a thin box; substeps must catch it."""
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="box", center=(0.6, 0.0), size=(0.15, 2.0))],
        rover_radius=0.15,
        max_speed=10.0,
    )
    # One huge step that would land beyond the wall if unchecked
    world.step(ActuatorCommand(target_velocity=8.0, target_curvature=0.0), dt=0.25)
    assert world.collided
    assert world.pose.x < 0.55


def test_set_pose_clears_collision_flag():
    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="box", center=(0.4, 0.0), size=(0.5, 0.5))],
        rover_radius=0.15,
        max_speed=5.0,
    )
    world.step(ActuatorCommand(target_velocity=3.0, target_curvature=0.0), dt=0.05)
    assert world.collided
    world.set_pose(Pose(0.0, 0.0, 0.0))
    assert not world.collided
