"""PlaceholderInstinct unit tests."""

from __future__ import annotations

import pytest

from canopy.instinct.placeholder import PlaceholderInstinct
from tests.support import instinct_input as _input


@pytest.mark.asyncio
async def test_clear_path_emits_ten_dots_maintain():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(_input(5.0, left=10.0, right=10.0))
    assert 5 <= len(out.path) <= 15
    assert len(out.path) == 10
    assert out.drive == "maintain"
    assert out.confidence == pytest.approx(0.8)
    assert out.path[0].x == pytest.approx(0.25)
    assert out.path[-1].x == pytest.approx(2.5)
    assert all(d.y == 0.0 for d in out.path)


@pytest.mark.asyncio
async def test_obstacle_with_open_flank_bypasses():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(_input(1.0, left=5.0, right=0.5))
    assert out.drive in ("crawl", "maintain")
    assert not brain.wants_reverse
    # Path should bias left (positive y)
    assert any(d.y > 0.3 for d in out.path)


@pytest.mark.asyncio
async def test_obstacle_blocked_auto_reverses():
    brain = PlaceholderInstinct()
    await brain.init({})
    out = await brain.infer(_input(0.5, left=0.4, right=0.4))
    assert brain.wants_reverse
    assert out.drive == "crawl"
    assert all(d.x < 0 for d in out.path)
    # Prefer a curved reverse when one flank is less bad
    out2 = await brain.infer(_input(0.5, left=3.0, right=0.2))
    # still reverse because ahead is very close
    assert any(d.x < 0 for d in out2.path)