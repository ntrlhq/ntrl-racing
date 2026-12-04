"""Untrusted-input hardening — edit_scene/WS payloads must not wedge or
poison the sim, and one bad tick must not kill the broadcast loop."""

from __future__ import annotations

import asyncio
import json
import math
import time

import pytest

from canopy.bridge.server import (
    _broadcast_loop,
    _reject_constant,
    _strict_dumps,
)
from canopy.bridge.session import LiveSession
from sim.scene_loader import (
    MAX_PROPS,
    MAX_ROAD_LENGTH_M,
    MAX_SCENE_DIM_M,
    MAX_TOTAL_ROAD_LENGTH_M,
    parse_scene,
)


def test_ws_json_rejects_nonstandard_constants() -> None:
    for literal in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError):
            json.loads(f'{{"x": {literal}}}', parse_constant=_reject_constant)


def test_strict_dumps_refuses_nonfinite() -> None:
    with pytest.raises(ValueError):
        _strict_dumps({"v": float("nan")})
    with pytest.raises(ValueError):
        _strict_dumps({"v": float("inf")})
    # Finite payloads still serialize.
    assert json.loads(_strict_dumps({"v": 1.5})) == {"v": 1.5}


def test_parse_scene_rejects_nonfinite_numbers() -> None:
    base = {"meta": {"size": [40, 40]}, "ego_spawn": {"x": 0, "y": 0}}
    with pytest.raises(ValueError):
        parse_scene({**base, "ego_spawn": {"x": float("nan"), "y": 0}})
    with pytest.raises(ValueError):
        parse_scene({**base, "meta": {"size": [float("inf"), 40]}})
    with pytest.raises(ValueError):
        parse_scene(
            {
                **base,
                "props": [{"kind": "tree", "pose": {"x": float("nan"), "y": 1}}],
            }
        )
    with pytest.raises(ValueError):
        parse_scene(
            {
                **base,
                "npcs": [
                    {"id": "n", "pose": {"x": float("inf"), "y": 0}}
                ],
            }
        )


def test_parse_scene_clamps_huge_size() -> None:
    scene = parse_scene(
        {"meta": {"size": [1e9, 1e9]}, "ego_spawn": {"x": 0, "y": 0}}
    )
    assert scene.size == (MAX_SCENE_DIM_M, MAX_SCENE_DIM_M)


def test_parse_scene_caps_collections() -> None:
    props = [
        {"kind": "tree", "pose": {"x": float(i), "y": 0.0}}
        for i in range(MAX_PROPS + 50)
    ]
    scene = parse_scene(
        {"meta": {"size": [40, 40]}, "ego_spawn": {"x": 0, "y": 0}, "props": props}
    )
    assert len(scene.obstacles) == MAX_PROPS


def test_parse_scene_drops_inconsistent_heightmap() -> None:
    base = {"meta": {"size": [40, 40]}, "ego_spawn": {"x": 0, "y": 0}}
    # Oversized sample array — used to hit np.reshape → ValueError mid-tick.
    scene = parse_scene(
        {
            **base,
            "heightmap": {
                "nx": 2,
                "ny": 2,
                "cell_size": 1.0,
                "samples": [0.0] * 5,
            },
        }
    )
    assert scene.heightmap is None
    # Non-finite samples are dropped too.
    scene = parse_scene(
        {
            **base,
            "heightmap": {
                "nx": 2,
                "ny": 2,
                "cell_size": 1.0,
                "samples": [0.0, float("nan"), 0.0, 0.0],
            },
        }
    )
    assert scene.heightmap is None
    # A consistent one survives.
    scene = parse_scene(
        {
            **base,
            "heightmap": {
                "nx": 2,
                "ny": 2,
                "cell_size": 1.0,
                "samples": [0.0, 1.0, 0.5, 0.25],
            },
        }
    )
    assert scene.heightmap is not None
    assert len(scene.heightmap["samples"]) == 4


def test_parse_scene_bounds_road_length() -> None:
    scene = parse_scene(
        {
            "meta": {"size": [40, 40]},
            "ego_spawn": {"x": 0, "y": 0},
            "roads": [
                {
                    "kind": "straight",
                    "pose": {"x": 0, "y": 0, "theta": 0},
                    "length": 1e9,
                }
            ],
        }
    )
    # Road length is clamped → bounded lane samples (was a ~1e9-sample wedge).
    assert 0 < len(scene.lanes) < 100_000


def _road_scene(n_roads: int, length: float, moving_npcs: int = 0) -> dict:
    return {
        "meta": {"size": [2000, 2000]},
        "ego_spawn": {"x": 0, "y": 0},
        "roads": [
            {"kind": "straight", "pose": {"x": 0, "y": 10.0 * i, "theta": 0}, "length": length}
            for i in range(n_roads)
        ],
        "npcs": [
            {"pose": {"x": float(j % 100), "y": 0.0, "theta": 0}, "parked": False}
            for j in range(moving_npcs)
        ],
    }


def test_parse_scene_rejects_excess_total_road_length() -> None:
    # Per-road caps multiplied to ~10M lane/sidewalk samples plus full lane
    # scans per moving NPC, all under the sim lock.
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="total road length"):
        parse_scene(_road_scene(500, 5000.0, moving_npcs=500))
    assert time.perf_counter() - t0 < 1.0


def test_parse_scene_accepts_road_length_at_budget() -> None:
    n = int(MAX_TOTAL_ROAD_LENGTH_M // MAX_ROAD_LENGTH_M)
    scene = parse_scene(_road_scene(n, MAX_ROAD_LENGTH_M))
    assert 0 < len(scene.lanes) < 100_000


def test_parse_scene_rejects_dense_npc_pathing() -> None:
    # Within the road budget, but every moving NPC scans every lane sample.
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="too dense"):
        parse_scene(_road_scene(1, MAX_ROAD_LENGTH_M, moving_npcs=500))
    assert time.perf_counter() - t0 < 1.0


def test_raw_scene_echo_is_strict_json() -> None:
    """NaN in the payload must not leak into `raw` and re-serialize as
    non-standard JSON the browser drops."""
    scene = parse_scene(
        {
            "meta": {"size": [40, 40], "name": "x"},
            "ego_spawn": {"x": 0, "y": 0},
            "environment": {"haze": float("nan")},
        }
    )
    json.dumps(scene.raw, allow_nan=False)
    json.dumps(scene.environment, allow_nan=False)


def test_nav_grid_rejects_absurd_size() -> None:
    """size [1e9, 1e9] used to allocate a ~4e18-cell bytearray (OOM)."""
    from sim.worldgen import flood_reachable, path_exists, shortest_path

    big = (1e9, 1e9)
    assert shortest_path((0.0, 0.0), (1.0, 1.0), [], big) is None
    assert flood_reachable((0.0, 0.0), [], big) is None
    assert not path_exists((0.0, 0.0), (1.0, 1.0), [], big)
    nan_size = (float("nan"), 40.0)
    assert shortest_path((0.0, 0.0), (1.0, 1.0), [], nan_size) is None


def test_lidar_heightmap_rejects_oversized_samples() -> None:
    from canopy.sense.lidar import _prep_heightmap

    assert (
        _prep_heightmap(
            {"nx": 2, "ny": 2, "cell_size": 1.0, "samples": [0.0] * 5}
        )
        is None
    )
    assert (
        _prep_heightmap(
            {"nx": 2, "ny": 2, "cell_size": 1.0, "samples": [0.0] * 4}
        )
        is not None
    )


def test_fusion_preserves_unrelated_fields() -> None:
    from canopy.perceive.fuse import apply_world_to_observation
    from canopy.types import Observation, WorldModel

    obs = Observation(timestamp=1.0, obstacle_range_ahead=9.0)
    world = WorldModel(range_ahead=3.0, source="heuristic", confidence=0.9)
    fused = apply_world_to_observation(obs, world)
    assert fused.timestamp == pytest.approx(1.0)
    assert fused.obstacle_range_ahead == pytest.approx(3.0)


def test_collision_latches_for_episode() -> None:
    """A mid-run hit followed by clean ticks still reports ever_collided."""
    from canopy.types import ActuatorCommand, Obstacle, Pose
    from sim.world import SimWorld

    world = SimWorld(
        pose=Pose(0.0, 0.0, 0.0),
        obstacles=[Obstacle(type="circle", center=(0.8, 0.0), radius=0.3)],
        rover_radius=0.15,
        max_speed=4.0,
    )
    for _ in range(40):
        world.step(ActuatorCommand(target_velocity=2.0), dt=0.05)
    assert world.collided and world.ever_collided
    # Reverse away — per-tick flag clears, episode flag must not.
    for _ in range(40):
        world.step(ActuatorCommand(target_velocity=-2.0), dt=0.05)
        if not world.collided:
            break
    assert not world.collided
    assert world.ever_collided
    world.set_pose(Pose(0.0, 0.0, 0.0))
    assert not world.collided and not world.ever_collided


@pytest.mark.asyncio
async def test_broadcast_loop_survives_tick_exception() -> None:
    """One bad tick (malformed scene, lidar blowup) must not kill the task
    that advances and broadcasts the world."""
    session = LiveSession()
    app = {"session": session, "clients": set()}
    calls = 0
    real_dt = session.dt

    async def flaky_tick() -> dict:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("boom")
        return {}

    session.tick = flaky_tick  # type: ignore[assignment]
    session.dt = 0.01
    try:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(_broadcast_loop(app), timeout=0.5)
    finally:
        session.dt = real_dt
    assert calls >= 2  # loop kept ticking after the failure


@pytest.mark.asyncio
async def test_teleop_grabs_control_from_summon() -> None:
    """A stray WASD while summoning must hand control to the pilot."""
    session = LiveSession()
    await session.start()
    session.set_mode("summon")
    session.set_teleop(0.5, 0.0)
    assert session.mode == "pilot"


@pytest.mark.asyncio
async def test_ego_frame_decode_off_lock() -> None:
    """set_ego_frame is awaitable outside the session lock."""
    import base64
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, "JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    session = LiveSession()
    await session.start()
    await session.set_ego_frame(b64)
    assert session.has_ego_frame
    # Garbage frame is a miss, not a crash.
    await session.set_ego_frame("not-a-jpeg")
    assert not session.has_ego_frame


@pytest.mark.asyncio
async def test_ego_frame_dropped_while_decodes_in_flight() -> None:
    """A frame flood is dropped, not queued — the last good frame stands."""
    import base64
    from io import BytesIO

    from PIL import Image

    from canopy.perceive import frames

    buf = BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, "JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    session = LiveSession()
    await session.start()
    await session.set_ego_frame(b64)
    first, first_t = session.last_ego_image, session.last_ego_frame_t
    held = 0
    try:
        while frames._decode_slots.acquire(blocking=False):
            held += 1
        session.sim_t += 1.0
        await session.set_ego_frame("not-a-jpeg")
    finally:
        for _ in range(held):
            frames._decode_slots.release()
    assert session.has_ego_frame
    assert session.last_ego_image is first
    assert session.last_ego_frame_t == first_t
