"""Forward lidar ranges (camera RGB is Instinct-only)."""

from canopy.sense.lidar import scan_forward
from canopy.types import Obstacle, Pose


def test_lidar_tree_ahead_is_close():
    tree = Obstacle(type="circle", center=(6.0, 0.0), radius=0.7, kind="tree")
    scan = scan_forward(Pose(0.0, 0.0, 0.0), [tree])
    assert scan.hard_ahead < 6.0
    assert scan.hard_ahead > 4.0
    assert scan.soft_ahead is None


def test_lidar_tree_left_is_left_bin():
    tree = Obstacle(type="circle", center=(4.0, 3.0), radius=0.7, kind="tree")
    scan = scan_forward(Pose(0.0, 0.0, 0.0), [tree])
    assert scan.hard_left < scan.hard_ahead
    assert scan.hard_left < 8.0


def test_lidar_bush_is_soft_not_hard():
    bush = Obstacle(type="circle", center=(5.0, 0.0), radius=0.5, kind="bush")
    scan = scan_forward(Pose(0.0, 0.0, 0.0), [bush])
    assert scan.soft_ahead is not None
    assert scan.soft_ahead < 5.5
    assert scan.hard_ahead >= 11.0


def test_lidar_near_rock_occludes_far_rock():
    near = Obstacle(type="circle", center=(3.0, 0.0), radius=0.9, kind="rock")
    far = Obstacle(type="circle", center=(9.0, 0.0), radius=0.9, kind="rock")
    both = scan_forward(Pose(0.0, 0.0, 0.0), [near, far])
    only_far = scan_forward(Pose(0.0, 0.0, 0.0), [far])
    assert both.hard_ahead < 3.5
    assert only_far.hard_ahead > 6.0


def test_lidar_ignores_behind():
    tree = Obstacle(type="circle", center=(-6.0, 0.0), radius=0.7, kind="tree")
    scan = scan_forward(Pose(0.0, 0.0, 0.0), [tree])
    assert scan.hard_ahead >= 11.0
