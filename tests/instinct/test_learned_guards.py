"""Learned Instinct — forward swerve only. No reverse."""

from __future__ import annotations

import pytest

from canopy.instinct.learned import LearnedInstinct, forwardize_path
from canopy.types import PathDot
from tests.support import instinct_input as _input


def test_forwardize_keeps_forward_path():
    path = [PathDot(x=0.3 * (i + 1), y=0.1, t=0.1 * (i + 1)) for i in range(10)]
    out = forwardize_path(path)
    assert out is path or all(d.x > 0 for d in out)


def test_forwardize_kills_mixed_half_behind_path():
    path = [
        PathDot(x=-0.5, y=0.0, t=0.1),
        PathDot(x=-0.3, y=0.0, t=0.2),
        PathDot(x=-0.1, y=0.0, t=0.3),
        PathDot(x=0.2, y=0.0, t=0.4),
        PathDot(x=0.4, y=0.0, t=0.5),
        PathDot(x=0.6, y=0.0, t=0.6),
        PathDot(x=0.8, y=0.0, t=0.7),
        PathDot(x=1.0, y=0.0, t=0.8),
        PathDot(x=1.2, y=0.0, t=0.9),
        PathDot(x=1.4, y=0.0, t=1.0),
    ]
    out = forwardize_path(path)
    assert all(d.x > 0 for d in out)


def test_forwardize_kills_committed_reverse():
    path = [PathDot(x=-0.12 * (i + 1), y=0.0, t=0.1 * (i + 1)) for i in range(10)]
    out = forwardize_path(path)
    assert all(d.x > 0 for d in out)



@pytest.mark.asyncio
async def test_learned_swerves_around_tree():
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    out = await brain.infer(_input(1.0, left=5.0, right=0.5))
    assert not brain.wants_reverse
    assert any(d.y > 0.3 for d in out.path)
    assert all(d.x > 0 for d in out.path)


@pytest.mark.asyncio
async def test_learned_swerves_when_boxed_no_reverse():
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    out = await brain.infer(_input(0.5, left=0.4, right=0.4))
    assert not brain.wants_reverse
    assert all(d.x > 0 for d in out.path)
    assert any(abs(d.y) > 0.2 for d in out.path)


@pytest.mark.asyncio
async def test_learned_swerves_around_bush():
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    out = await brain.infer(
        _input(10.0, left=10.0, right=10.0, soft_ahead=1.2, soft_left=5.0, soft_right=0.4)
    )
    assert not brain.wants_reverse
    assert all(d.x > 0 for d in out.path)
    assert any(d.y > 0.3 for d in out.path)


@pytest.mark.asyncio
async def test_learned_swerves_early_for_rock():
    brain = LearnedInstinct()
    await brain.init({"model": "models/this_file_does_not_exist.onnx"})
    out = await brain.infer(_input(2.5, left=6.0, right=0.8))
    assert not brain.wants_reverse
    assert all(d.x > 0 for d in out.path)
    assert any(d.y > 0.3 for d in out.path)
