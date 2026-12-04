"""Controller: path-dot spacing maps to speed."""

from __future__ import annotations

import math

import pytest

from canopy.control.pure_pursuit import (
    SPACING_ACCEL_M,
    SPACING_CRAWL_M,
    SPACING_MAINTAIN_M,
    PurePursuitController,
    mean_dot_spacing,
    speed_from_spacing,
)
from canopy.types import InstinctOutput, PathDot, Pose


def _out(spacing: float, drive: str = "maintain", n: int = 10) -> InstinctOutput:
    path = [PathDot(x=spacing * (i + 1), y=0.0) for i in range(n)]
    return InstinctOutput(path=path, drive=drive, confidence=1.0)  # type: ignore[arg-type]


def test_mean_dot_spacing():
    path = [PathDot(x=0.25 * (i + 1), y=0.0) for i in range(10)]
    assert mean_dot_spacing(path) == pytest.approx(0.25)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("drive", ["stop", "crawl", "maintain", "accelerate"])
def test_stop_intent_never_moves_or_reverses(direction, drive):
    ctrl = PurePursuitController()
    output = _out(direction * 0.25, drive="stop")
    cmd = ctrl.track(Pose(0, 0, 0), output)
    assert cmd.target_velocity == 0.0
    assert not cmd.target_velocity < 0


@pytest.mark.parametrize("output", [None, InstinctOutput(path=[], drive="maintain", confidence=1.0)])
def test_no_path_commands_stop(output):
    cmd = PurePursuitController().track(Pose(0, 0, 0), output)
    assert cmd.target_velocity == 0.0


def test_far_dots_faster_than_close_dots():
    ctrl = PurePursuitController({"max_speed": 1.5})
    pose = Pose(0.0, 0.0, 0.0)
    slow = ctrl.track(pose, _out(SPACING_CRAWL_M, drive="crawl"))
    mid = ctrl.track(pose, _out(SPACING_MAINTAIN_M, drive="maintain"))
    fast = ctrl.track(pose, _out(SPACING_ACCEL_M, drive="accelerate"))
    assert slow.target_velocity < mid.target_velocity < fast.target_velocity


def test_maintain_respects_spacing():
    """Same drive=maintain: tighter dots must be slower than stretched dots."""
    ctrl = PurePursuitController({"max_speed": 1.5})
    pose = Pose(0.0, 0.0, 0.0)
    tight = ctrl.track(pose, _out(SPACING_CRAWL_M, drive="maintain"))
    wide = ctrl.track(pose, _out(SPACING_ACCEL_M, drive="maintain"))
    assert tight.target_velocity < wide.target_velocity


def test_speed_from_spacing_anchors():
    assert speed_from_spacing(SPACING_CRAWL_M, crawl_v=0.2, maintain_v=0.8, accel_v=1.2) == 0.2
    assert speed_from_spacing(SPACING_MAINTAIN_M, crawl_v=0.2, maintain_v=0.8, accel_v=1.2) == 0.8
    assert speed_from_spacing(SPACING_ACCEL_M, crawl_v=0.2, maintain_v=0.8, accel_v=1.2) == 1.2


def test_reverse_dots_give_negative_velocity_and_turn():
    from canopy.control.pure_pursuit import path_is_reverse

    ctrl = PurePursuitController({"max_speed": 1.5})
    pose = Pose(0.0, 0.0, 0.0)
    # Curved reverse path (behind + left)
    path = [PathDot(x=-0.15 * (i + 1), y=0.2 * (i + 1)) for i in range(8)]
    assert path_is_reverse(path)
    out = InstinctOutput(path=path, drive="crawl", confidence=1.0)
    cmd = ctrl.track(pose, out)
    assert cmd.target_velocity < 0
    assert abs(cmd.target_curvature) > 1e-4



