"""Soft-nav: Instinct keeps the actuators, Canopy's orange corridor is a hint."""

from __future__ import annotations

import pytest

from canopy.instinct.learned import LearnedInstinct, apply_soft_nav, should_blend_guide
from canopy.types import (
    EmbodimentLimits,
    IdleMission,
    InstinctInput,
    Observation,
    PathDot,
    Pose,
    SummonMission,
)
from tests.support import rover_limits


def _guide_left(n: int = 10) -> list[PathDot]:
    return [PathDot(x=0.25 * (i + 1), y=1.4 * ((i + 1) / n), t=0.1 * (i + 1)) for i in range(n)]


def test_soft_nav_pulls_laterally_toward_guide():
    straight = [PathDot(x=0.25 * (i + 1), y=0.0, t=0.1 * (i + 1)) for i in range(10)]
    out = apply_soft_nav(straight, _guide_left())
    assert out is not straight
    assert out[-1].y > 0.5
    assert out[-1].y < 1.4
    assert all(d.x > 0 for d in out)


def test_soft_nav_noop_without_guide():
    path = [PathDot(x=0.3, y=-0.4, t=0.1)]
    assert apply_soft_nav(path, []) is path


def test_should_blend_guide_false_near_soft_marker():
    obs = Observation(timestamp=0.0, soft_range_ahead=6.0)
    assert not should_blend_guide(obs)


def test_should_blend_guide_true_when_soft_is_far():
    obs = Observation(timestamp=0.0, soft_range_ahead=12.0)
    assert should_blend_guide(obs)



@pytest.mark.asyncio
async def test_unready_learned_follows_guide():
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    inn = InstinctInput(
        observation=Observation(timestamp=0.0),
        pose=Pose(0.0, 0.0, 0.0),
        mission=SummonMission(goal=Pose(12.0, 4.0, 0.0)),
        embodiment_limits=rover_limits(),
        guide=_guide_left(),
    )
    out = await brain.infer(inn)
    assert any(d.y > 0.4 for d in out.path)
    assert all(d.x > 0 for d in out.path)
    assert out.drive != "stop"


@pytest.mark.asyncio
async def test_hard_tree_still_swerves_with_guide():
    """Soft-nav must not yank the path into a close tree."""
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    inn = InstinctInput(
        observation=Observation(
            timestamp=0.0,
            obstacle_range_ahead=1.0,
            obstacle_range_left=5.0,
            obstacle_range_right=0.4,
        ),
        pose=Pose(0.0, 0.0, 0.0),
        mission=IdleMission(),
        embodiment_limits=rover_limits(),
        guide=[PathDot(x=0.25 * (i + 1), y=-1.5, t=0.1 * (i + 1)) for i in range(10)],
    )
    out = await brain.infer(inn)
    assert any(d.y > 0.3 for d in out.path)
    assert all(d.x > 0 for d in out.path)


def test_blend_gated_by_soft_range():
    straight = [PathDot(x=0.25 * (i + 1), y=0.0, t=0.1 * (i + 1)) for i in range(10)]
    guide = _guide_left()
    far = Observation(timestamp=0.0, soft_range_ahead=12.0)
    near = Observation(timestamp=0.0, soft_range_ahead=5.0)
    blended_far = apply_soft_nav(straight, guide) if should_blend_guide(far) else straight
    blended_near = apply_soft_nav(straight, guide) if should_blend_guide(near) else straight
    assert blended_far[-1].y > 0.5
    assert blended_near[-1].y == pytest.approx(0.0)
