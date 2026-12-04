"""Seeded off-road worldgen — heightmap, cover, clearance, lighting."""

from __future__ import annotations

import json
import math

from canopy.types import Obstacle
from sim.scene_loader import parse_scene
from sim.world import SimWorld
from sim.worldgen import (
    GOAL_DIST_MAX_M,
    GOAL_DIST_MIN_M,
    HEIGHTMAP_N,
    WORLD_SIZE_MAX_M,
    WORLD_SIZE_MIN_M,
    clamp_world_size,
    generate_world,
    goal_distance_bounds,
    path_exists,
    point_clear_of_hard,
    shortest_path,
)
from tests.support import REPO_ROOT


def test_same_seed_is_deterministic():
    a = generate_world(42)
    b = generate_world(42)
    assert a.seed == b.seed == 42
    assert a.heightmap.samples == b.heightmap.samples
    assert a.scene["props"] == b.scene["props"]
    assert a.scene["ego_spawn"] == b.scene["ego_spawn"]
    assert a.environment.to_dict() == b.environment.to_dict()


def test_different_seeds_diverge():
    a = generate_world(1)
    b = generate_world(2)
    assert a.heightmap.samples != b.heightmap.samples
    assert a.scene["ego_spawn"] != b.scene["ego_spawn"] or a.scene["props"] != b.scene["props"]


def test_heightmap_samples_in_range():
    gw = generate_world(7)
    hm = gw.heightmap
    assert hm.nx == hm.ny == 64
    assert len(hm.samples) == hm.nx * hm.ny
    assert min(hm.samples) >= -1e-6
    assert max(hm.samples) <= hm.max_height + 1e-6
    # Bilinear sample anywhere on the map stays in range
    for x, y in ((0.0, 0.0), (-30.0, 12.0), (35.0, -35.0), (39.0, 39.0)):
        h = hm.height_at(x, y)
        assert 0.0 - 1e-6 <= h <= hm.max_height + 1e-6


def test_spawn_and_goal_clear_of_hard_props():
    gw = generate_world(99)
    scene = parse_scene(gw.scene)
    spawn = scene.ego_spawn
    assert point_clear_of_hard(spawn.x, spawn.y, scene.obstacles, radius=2.5)
    goal = gw.scene.get("summon_goal")
    if goal:
        assert point_clear_of_hard(float(goal["x"]), float(goal["y"]), scene.obstacles, radius=2.5)
        d = math.hypot(float(goal["x"]) - spawn.x, float(goal["y"]) - spawn.y)
        assert d >= 3.0


def test_bush_is_soft_rock_and_tree_are_hard():
    bush = Obstacle(type="circle", center=(1.0, 0.0), radius=0.35, kind="bush")
    rock = Obstacle(type="circle", center=(2.0, 0.0), radius=0.4, kind="rock")
    tree = Obstacle(type="circle", center=(3.0, 0.0), radius=0.7, kind="tree")
    assert bush.is_soft
    assert not bush.blocks_instinct
    assert not rock.is_soft
    assert rock.blocks_instinct
    assert not tree.is_soft
    assert tree.blocks_instinct


def test_parse_scene_maps_bush_and_rock():
    gw = generate_world(3)
    scene = parse_scene(gw.scene)
    kinds = {ob.kind for ob in scene.obstacles}
    assert "tree" in kinds
    assert "bush" in kinds
    assert "rock" in kinds
    bushes = [ob for ob in scene.obstacles if ob.kind == "bush"]
    rocks = [ob for ob in scene.obstacles if ob.kind == "rock"]
    assert bushes and all(b.is_soft for b in bushes)
    assert rocks and all(not r.is_soft for r in rocks)
    assert scene.lanes == []
    assert scene.npcs == []


def test_environment_is_known_preset():
    gw = generate_world(11)
    assert gw.environment.time_of_day in {
        "dawn",
        "morning",
        "noon",
        "dusk",
        "overcast",
        "night",
    }
    assert gw.environment.fog_far > gw.environment.fog_near
    sync = gw.to_sync_dict()
    assert sync["type"] == "scene_sync"
    assert sync["seed"] == 11
    assert sync["heightmap"]["nx"] == 64
    assert "time_of_day" in sync["environment"]


def test_no_roads_or_npcs_in_generated_scene():
    gw = generate_world(5)
    assert gw.scene["roads"] == []
    assert gw.scene["npcs"] == []
    assert any(p["kind"] == "tree" for p in gw.scene["props"])
    assert any(p["kind"] == "bush" for p in gw.scene["props"])
    assert any(p["kind"] == "rock" for p in gw.scene["props"])


def test_generated_scene_embeds_terrain_for_round_trip():
    gw = generate_world(21)
    raw = json.loads(json.dumps(gw.scene))
    assert "heightmap" in raw
    assert "environment" in raw
    assert raw["worldgen_seed"] == 21
    assert raw["meta"].get("seed") == 21
    assert "summon_goal" in raw
    parsed = parse_scene(raw)
    assert parsed.heightmap is not None
    assert parsed.heightmap["samples"] == gw.heightmap.to_dict()["samples"]
    assert parsed.environment is not None
    assert parsed.environment["time_of_day"] == gw.environment.time_of_day
    assert parsed.worldgen_seed == 21
    assert parsed.raw["summon_goal"]["x"] == gw.scene["summon_goal"]["x"]
    assert len(parsed.obstacles) == len(gw.scene["props"])
    # Save → reload must keep cover and spawn
    again = parse_scene(json.loads(json.dumps(parsed.raw)))
    assert again.heightmap == parsed.heightmap
    assert again.environment == parsed.environment
    assert again.worldgen_seed == 21
    assert again.ego_spawn.x == parsed.ego_spawn.x
    assert again.raw["summon_goal"] == parsed.raw["summon_goal"]
    assert len(again.obstacles) == len(parsed.obstacles)


def test_scene_sync_metadata_survives_stripped_client_merge():
    """Even if scene_sync siblings were not copied, merge restores them."""
    gw = generate_world(42)
    sync = gw.to_sync_dict()
    stripped = {
        k: v
        for k, v in sync["scene"].items()
        if k not in ("heightmap", "environment", "worldgen_seed")
    }
    merged = dict(stripped)
    merged["heightmap"] = sync["heightmap"]
    merged["environment"] = sync["environment"]
    merged["worldgen_seed"] = sync["seed"]
    parsed = parse_scene(merged)
    assert parsed.heightmap is not None
    assert parsed.environment is not None
    assert parsed.worldgen_seed == 42


def test_local_edit_clone_keeps_terrain():
    gw = generate_world(8)
    edited = json.loads(json.dumps(gw.scene))
    edited["props"].append(
        {
            "id": "prop_extra",
            "kind": "bush",
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "scale": 1.0,
        }
    )
    parsed = parse_scene(edited)
    assert parsed.heightmap is not None
    assert parsed.environment is not None
    assert parsed.worldgen_seed == 8
    assert any(p["id"] == "prop_extra" for p in edited["props"])


def test_goal_distance_strict_bounds_default_map():
    lo, hi = goal_distance_bounds((80.0, 80.0))
    assert lo == GOAL_DIST_MIN_M
    assert hi == GOAL_DIST_MAX_M
    for seed in (3, 11, 42, 99, 1234):
        gw = generate_world(seed)
        goal = gw.scene.get("summon_goal")
        assert goal is not None
        spawn = gw.scene["ego_spawn"]
        d = math.hypot(float(goal["x"]) - spawn["x"], float(goal["y"]) - spawn["y"])
        assert lo - 1e-6 <= d <= hi + 1e-6


def test_small_map_goal_distance_scales():
    size = (10.0, 10.0)
    lo, hi = goal_distance_bounds(size)
    assert hi < GOAL_DIST_MIN_M or lo < GOAL_DIST_MIN_M
    assert lo < hi
    gw = generate_world(5, size=size, heightmap_n=32)
    goal = gw.scene["summon_goal"]
    spawn = gw.scene["ego_spawn"]
    d = math.hypot(float(goal["x"]) - spawn["x"], float(goal["y"]) - spawn["y"])
    assert lo - 1e-6 <= d <= hi + 1e-6


def test_hard_obstacles_block_paths_bushes_do_not():
    size = (40.0, 40.0)
    ys = [i * 0.7 for i in range(-28, 29)]
    rocks = [
        Obstacle(type="circle", center=(0.0, y), radius=0.55, kind="rock") for y in ys
    ]
    assert not path_exists((-12.0, 0.0), (12.0, 0.0), rocks, size)
    trees = [
        Obstacle(type="circle", center=(0.0, y), radius=0.7, kind="tree") for y in ys
    ]
    assert not path_exists((-12.0, 0.0), (12.0, 0.0), trees, size)
    bushes = [
        Obstacle(type="circle", center=(0.0, y), radius=0.55, kind="bush") for y in ys
    ]
    assert path_exists((-12.0, 0.0), (12.0, 0.0), bushes, size)
    # Open map: path exists
    assert path_exists((-12.0, 0.0), (12.0, 0.0), [], size)


def test_shortest_path_goes_around_a_rock():
    size = (40.0, 40.0)
    rock = Obstacle(type="circle", center=(0.0, 0.0), radius=1.4, kind="rock")
    path = shortest_path((-8.0, 0.0), (8.0, 0.0), [rock], size)
    assert path is not None
    assert path[0] == (-8.0, 0.0)
    assert path[-1] == (8.0, 0.0)
    assert any(abs(y) > 1.0 for _, y in path)
    for x, y in path:
        assert math.hypot(x, y) > 0.9


def test_generated_worlds_are_reachable_and_deterministic():
    seeds = (1, 2, 7, 21, 42, 99, 256, 1024)
    for seed in seeds:
        a = generate_world(seed)
        b = generate_world(seed)
        assert a.scene["ego_spawn"] == b.scene["ego_spawn"]
        assert a.scene["summon_goal"] == b.scene["summon_goal"]
        parsed = parse_scene(a.scene)
        spawn = (parsed.ego_spawn.x, parsed.ego_spawn.y)
        goal = a.scene["summon_goal"]
        goal_xy = (float(goal["x"]), float(goal["y"]))
        assert path_exists(spawn, goal_xy, parsed.obstacles, parsed.size)


def test_world_size_clamps_to_bounds():
    assert clamp_world_size((1.0, 10_000.0)) == (WORLD_SIZE_MIN_M, WORLD_SIZE_MAX_M)
    assert clamp_world_size((80.0, 120.0)) == (80.0, 120.0)
    gw = generate_world(7, size=(5.0, 5.0))
    assert gw.scene["meta"]["size"] == [WORLD_SIZE_MIN_M, WORLD_SIZE_MIN_M]


def test_large_world_scales_up():
    gw = generate_world(11, size=(240.0, 240.0))
    assert gw.scene["meta"]["size"] == [240.0, 240.0]
    # Higher-res heightmap and taller hills than the 80m default
    assert gw.heightmap.nx > HEIGHTMAP_N
    assert gw.heightmap.max_height > 5.0
    # Lakes are carved into the map and exported as props
    lakes = [p for p in gw.scene["props"] if p["kind"] == "lake"]
    assert lakes
    for lake in lakes:
        assert "z" in lake["pose"]
        assert lake["scale"] >= 3.5
    # Goal legs stretch beyond the 80m cap
    lo, hi = goal_distance_bounds((240.0, 240.0))
    assert lo == GOAL_DIST_MIN_M
    assert hi > GOAL_DIST_MAX_M


def test_large_world_lakes_are_hard_and_world_is_reachable():
    for seed in (3, 11, 42):
        gw = generate_world(seed, size=(160.0, 160.0))
        parsed = parse_scene(gw.scene)
        lakes = [ob for ob in parsed.obstacles if ob.kind == "lake"]
        assert lakes
        assert all(not ob.is_soft for ob in lakes)
        spawn = (parsed.ego_spawn.x, parsed.ego_spawn.y)
        goal = gw.scene["summon_goal"]
        assert goal is not None
        goal_xy = (float(goal["x"]), float(goal["y"]))
        assert path_exists(spawn, goal_xy, parsed.obstacles, parsed.size)


def test_large_world_generation_is_deterministic():
    a = generate_world(17, size=(200.0, 200.0))
    b = generate_world(17, size=(200.0, 200.0))
    assert a.scene["props"] == b.scene["props"]
    assert a.heightmap.samples == b.heightmap.samples


def test_yaml_headless_scenario_unchanged():
    from canopy.runtime.config import load_yaml

    path = REPO_ROOT / "sim" / "scenarios" / "stop_before_obstacle.yaml"
    data = load_yaml(path)
    assert "heightmap" not in data
    assert "environment" not in data
    world = SimWorld.from_scenario(data)
    assert world.size == (10.0, 10.0)
    assert len(world.obstacles) == 1
    assert world.obstacles[0].center == (3.0, 0.0)
    assert not hasattr(world, "heightmap") or getattr(world, "heightmap", None) is None


def test_path_exists_rejects_start_just_outside_negative_edge():
    size = (40.0, 40.0)
    assert path_exists((-12.0, 0.0), (12.0, 0.0), [], size)
    # Just west of x = -20: truncation-toward-zero used to map this into cell 0
    assert not path_exists((-20.1, 0.0), (0.0, 0.0), [], size)
    assert not path_exists((0.0, 0.0), (-20.1, 0.0), [], size)
