"""LiveSession procedural worlds — install without cancelling auto-train."""

from __future__ import annotations

import json

import pytest

from canopy.bridge.session import LiveSession
from sim.scene_loader import parse_scene
from sim.worldgen import generate_world


@pytest.mark.asyncio
async def test_start_defaults_to_generated_wilds():
    session = LiveSession()
    await session.start()
    assert session.scene is not None
    assert session.scene.name.startswith("wilds_")
    assert session.scene.heightmap is not None
    assert session.last_scene_sync is not None


@pytest.mark.asyncio
async def test_named_scene_still_generates_wilds():
    session = LiveSession()
    await session.start("this_scene_does_not_exist")
    assert session.scene is not None
    assert session.scene.name.startswith("wilds_")


@pytest.mark.asyncio
async def test_generate_and_install_sets_heightmap_and_cover():
    session = LiveSession()
    await session.start()
    payload = session.generate_and_install(42)
    assert payload["type"] == "scene_sync"
    assert payload["seed"] == 42
    assert session.scene is not None
    assert session.scene.name.startswith("wilds_")
    assert session.scene.heightmap is not None
    assert session.scene.environment is not None
    kinds = {ob.kind for ob in session.scene.obstacles}
    assert {"tree", "bush", "rock"} <= kinds
    assert session.pending_scene_sync is not None
    popped = session.pop_scene_sync()
    assert popped is not None
    assert session.pop_scene_sync() is None


@pytest.mark.asyncio
async def test_generate_does_not_cancel_auto_train():
    session = LiveSession()
    await session.start()
    session.start_auto_train(episodes=3, procedural=True, save_successes=False)
    assert session.auto_train.active
    seed0 = session.auto_train.last_seed
    session.generate_and_install(99)
    assert session.auto_train.active
    assert session.scene is not None
    assert session.scene.worldgen_seed == 99
    # episode still running on the new map
    assert session.mode == "summon"
    assert seed0 is not None


@pytest.mark.asyncio
async def test_auto_train_episode_gets_new_world():
    session = LiveSession()
    await session.start()
    session.start_auto_train(episodes=2, procedural=True, save_successes=False)
    assert session.scene is not None
    assert session.scene.name.startswith("wilds_")
    seed1 = session.auto_train.last_seed
    session.auto_train.episode_collided = True
    session._finish_auto_episode(timed_out=False)
    assert session.auto_train.active
    assert session.auto_train.last_seed != seed1
    assert session.scene.name.startswith("wilds_")


@pytest.mark.asyncio
async def test_apply_scene_still_stops_auto_train():
    session = LiveSession()
    await session.start()
    session.start_auto_train(episodes=2, procedural=True, save_successes=False)
    assert session.auto_train.active
    other = parse_scene(generate_world(1).scene)
    session.apply_scene(other)
    assert not session.auto_train.active
    assert session.scene is not None
    assert session.scene.heightmap is not None


@pytest.mark.asyncio
async def test_edit_scene_keeps_generated_terrain_and_seed():
    session = LiveSession()
    await session.start()
    session.generate_and_install(42)
    hm = dict(session.scene.heightmap)
    env = dict(session.scene.environment)
    seed = session.scene.worldgen_seed
    n_props = len(session.scene.raw["props"])
    edited = json.loads(json.dumps(session.scene.raw))
    edited["props"].append(
        {
            "id": "prop_extra",
            "kind": "cone",
            "pose": {"x": 1.0, "y": 1.0, "theta": 0.0},
            "scale": 1.0,
        }
    )
    session.apply_scene_dict(edited)
    assert session.scene.heightmap == hm
    assert session.scene.environment == env
    assert session.scene.worldgen_seed == seed
    assert len(session.scene.raw["props"]) == n_props + 1
    assert session.last_scene_sync is not None
    assert session.last_scene_sync["heightmap"]["samples"] == hm["samples"]
    assert session.last_scene_sync["seed"] == 42
    assert session.last_scene_sync["scene"]["heightmap"]["nx"] == hm["nx"]
    assert session.last_scene_sync["scene"]["worldgen_seed"] == 42
    assert any(p["id"] == "prop_extra" for p in session.last_scene_sync["scene"]["props"])
    # Local edits must not enqueue a second scene_sync (would wipe UI selection).
    assert session.pop_scene_sync() is None


@pytest.mark.asyncio
async def test_stripped_edit_scene_restores_terrain_from_previous():
    session = LiveSession()
    await session.start()
    payload = session.generate_and_install(7)
    assert payload["heightmap"] is not None
    stripped = {
        k: v
        for k, v in session.scene.raw.items()
        if k not in ("heightmap", "environment", "worldgen_seed")
    }
    meta = dict(stripped.get("meta") or {})
    meta.pop("seed", None)
    stripped["meta"] = meta
    stripped["props"] = list(stripped["props"]) + [
        {
            "id": "prop_stripped",
            "kind": "bush",
            "pose": {"x": 2.0, "y": -1.0, "theta": 0.0},
            "scale": 1.0,
        }
    ]
    session.apply_scene_dict(stripped)
    assert session.scene.heightmap is not None
    assert session.scene.environment is not None
    assert session.scene.worldgen_seed == 7
    assert session.scene.raw["heightmap"]["nx"] == session.scene.heightmap["nx"]
    assert session.scene.raw["worldgen_seed"] == 7
    assert any(p["id"] == "prop_stripped" for p in session.scene.raw["props"])
    assert session.last_scene_sync is not None
    assert session.last_scene_sync["seed"] == 7


@pytest.mark.asyncio
async def test_generated_world_round_trip_through_session():
    session = LiveSession()
    await session.start()
    session.generate_and_install(21)
    saved = json.loads(json.dumps(session.scene.raw))
    spawn = dict(saved["ego_spawn"])
    goal = dict(saved["summon_goal"])
    n_props = len(saved["props"])
    session.apply_scene_dict(saved)
    assert session.scene.heightmap is not None
    assert session.scene.environment is not None
    assert session.scene.worldgen_seed == 21
    assert session.scene.raw["ego_spawn"] == spawn
    assert session.scene.raw["summon_goal"] == goal
    assert len(session.scene.raw["props"]) == n_props
    assert session.summon_goal is not None
    assert session.summon_goal.x == pytest.approx(goal["x"])
    old_seed = session.scene.worldgen_seed
    await session.load_scene_name("whatever")
    assert session.scene.heightmap is not None
    assert session.scene.name.startswith("wilds_")
    assert session.scene.worldgen_seed != old_seed


@pytest.mark.asyncio
async def test_generate_world_direct_request_does_not_queue_duplicate_sync():
    session = LiveSession()
    await session.start()
    payload = session.generate_and_install(3, pending=False)
    assert payload["type"] == "scene_sync"
    assert session.last_scene_sync is not None
    assert session.pop_scene_sync() is None

