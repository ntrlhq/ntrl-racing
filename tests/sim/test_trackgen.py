"""Track generator: seeded circuits parse into valid scenes and scenarios."""

from __future__ import annotations

import math

import pytest

from sim.scene_loader import parse_scene
from sim.trackgen import (
    TRACK_KINDS,
    generate_track_doc,
    generate_track_scenario,
    load_benchmark,
)
from tests.support import REPO_ROOT


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_track_doc_parses_and_is_closed(kind: str) -> None:
    doc = generate_track_doc(42, kind)
    scene = parse_scene(doc)
    assert scene.name == f"track_{kind}_42"
    # Gates (soft cones) and curbs (hard barriers) exist
    kinds = {o.kind for o in scene.obstacles}
    assert "cone" in kinds
    assert "barrier" in kinds
    # Lanes follow the loop
    assert len(scene.lanes) > 20
    # Spawn is off the goal line (goal must not be trivially reached at t=0)
    goal = doc["summon_goal"]
    spawn = doc["ego_spawn"]
    assert math.hypot(goal["x"] - spawn["x"], goal["y"] - spawn["y"]) > 2.0


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_track_is_deterministic(kind: str) -> None:
    a = generate_track_doc(7, kind)
    b = generate_track_doc(7, kind)
    assert a == b
    c = generate_track_doc(8, kind)
    assert c != a


def test_scenario_runs_and_reports_arrival_fields() -> None:
    import asyncio

    scenario = generate_track_scenario(11, "oval", duration_sec=5.0, provider="placeholder")
    assert scenario["mission"]["type"] == "summon"
    assert any(a["type"] == "arrive_within" for a in scenario["assert"])
    # World obstacles match the scene props
    scene = parse_scene(generate_track_doc(11, "oval"))
    assert len(scenario["world"]["obstacles"]) == len(scene.obstacles)


def test_benchmark_manifest_loads() -> None:
    tracks = load_benchmark(REPO_ROOT / "benchmarks" / "tracks.yaml")
    assert len(tracks) == 8
    assert {t["kind"] for t in tracks} == set(TRACK_KINDS) - {"random"}
    assert len({(t["kind"], t["seed"]) for t in tracks}) == len(tracks)


def test_random_kind_is_unseen_and_deterministic() -> None:
    from sim.trackgen import generate_track_doc

    a = generate_track_doc(5, "random")
    b = generate_track_doc(5, "random")
    c = generate_track_doc(6, "random")
    assert a == b  # same seed → same track (stable across processes)
    assert a != c  # different seed → never-seen layout
    assert 0 < a["lap"]["carrot_m"] <= 40  # far direction hint only, model drives
    scene = parse_scene(a)
    assert scene.obstacles and len(scene.lanes) > 20


def test_worksites_manifest_and_scenario() -> None:
    from sim.trackgen import generate_wild_scenario, load_benchmark

    sites = load_benchmark(REPO_ROOT / "benchmarks" / "worksites.yaml")
    assert len(sites) == 4 and all(s["type"] == "work" for s in sites)
    sc = generate_wild_scenario(sites[0]["seed"], duration_sec=5.0)
    assert sc["mission"]["type"] == "summon"
    assert "lap" not in sc
    assert sc["world"]["obstacles"]
