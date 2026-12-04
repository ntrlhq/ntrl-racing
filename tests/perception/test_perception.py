"""Phase β perception — heuristic / stub → WorldModel ranges."""

from __future__ import annotations

import numpy as np
import pytest

from canopy.perceive import (
    HeuristicPerception,
    StubWorldModel,
    apply_world_to_observation,
    create_perception,
)
from canopy.types import Observation, WorldModel


def _red_blob_frame(h: int = 180, w: int = 320) -> np.ndarray:
    """Synthetic ego frame: dark road + red car blob in center corridor."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (30, 35, 32)  # asphalt-ish
    # Red NPC ahead, lower-mid frame (closer)
    img[110:150, 130:190] = (200, 70, 70)
    return img


@pytest.mark.asyncio
async def test_stub_empty():
    p = StubWorldModel()
    await p.init({})
    w = await p.process(Observation(timestamp=0.0, image=_red_blob_frame()))
    assert w.source == "stub"
    assert w.obstacles == []


@pytest.mark.asyncio
async def test_heuristic_sees_red_ahead():
    p = HeuristicPerception()
    await p.init({"max_range_m": 18.0})
    w = await p.process(Observation(timestamp=0.0, image=_red_blob_frame()))
    assert w.source == "heuristic"
    assert w.range_ahead is not None
    assert w.range_ahead < 8.0
    assert any(d.hazard for d in w.detections)


@pytest.mark.asyncio
async def test_heuristic_no_image_keeps_unknown():
    p = HeuristicPerception()
    await p.init({})
    w = await p.process(Observation(timestamp=0.0, image=None))
    assert w.range_ahead is None


def test_fuse_prefers_vision_when_present():
    obs = Observation(
        timestamp=0.0,
        obstacle_range_ahead=12.0,
        obstacle_range_left=12.0,
        obstacle_range_right=12.0,
    )
    world = WorldModel(
        source="heuristic",
        confidence=0.6,
        range_ahead=2.5,
        range_left=10.0,
        range_right=10.0,
    )
    out = apply_world_to_observation(obs, world, prefer_vision=True)
    assert out.obstacle_range_ahead == pytest.approx(2.5)
    assert out.obstacle_range_left == pytest.approx(10.0)


def test_fuse_never_clears_closer_gt():
    """Vision saying 'far' must not hide a near GT obstacle."""
    obs = Observation(timestamp=0.0, obstacle_range_ahead=1.5)
    world = WorldModel(source="heuristic", confidence=0.7, range_ahead=18.0)
    out = apply_world_to_observation(obs, world, prefer_vision=True)
    assert out.obstacle_range_ahead == pytest.approx(1.5)


def test_fuse_ignores_low_confidence():
    obs = Observation(timestamp=0.0, obstacle_range_ahead=3.0)
    world = WorldModel(source="heuristic", confidence=0.1, range_ahead=1.0)
    out = apply_world_to_observation(obs, world, prefer_vision=True)
    assert out.obstacle_range_ahead == pytest.approx(3.0)


def test_fuse_skips_stub():
    obs = Observation(timestamp=0.0, obstacle_range_ahead=3.0)
    world = WorldModel(source="stub", range_ahead=99.0, confidence=1.0)
    out = apply_world_to_observation(obs, world, prefer_vision=True)
    assert out.obstacle_range_ahead == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_factory_auto_is_stub():
    p = create_perception({"provider": "auto"})
    assert isinstance(p, StubWorldModel)
    await p.init({})
    w = await p.process(Observation(timestamp=0.0, image=_red_blob_frame()))
    assert w.source == "stub"
    assert w.range_ahead is None
