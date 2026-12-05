"""Lap scoring: a lap needs real progress around the loop, tracks are reproducible."""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest

from sim.lap import LapTracker
from sim.trackgen import TRACK_KINDS, generate_track_doc, generate_track_scenario
from tests.support import REPO_ROOT


def _drive(tracker: LapTracker, pts: list[tuple[float, float]], dt: float = 0.5) -> float:
    t = 0.0
    for x, y in pts:
        t += dt
        tracker.update(x, y, t)
    return t


def _spawn_then_loop(doc: dict) -> list[tuple[float, float]]:
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    # spawn is a few samples behind the line; drive round and back onto the line
    return c[-3:] + c + [c[0]]


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_driving_the_loop_completes_a_lap(kind: str) -> None:
    doc = generate_track_doc(7, kind)
    tracker = LapTracker.from_dict(doc["lap"])
    _drive(tracker, _spawn_then_loop(doc))
    assert tracker.lap_t is not None
    assert tracker.progress == pytest.approx(1.0)
    # The lap is timed from the first line crossing: one full perimeter of driving
    assert tracker.lap_t == pytest.approx(0.5 * (len(doc["lap"]["centerline"]) + 1), abs=1.0)


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_driving_to_the_start_line_is_not_a_lap(kind: str) -> None:
    """The old benchmark counted the 4-8 m drive from spawn to the line as a lap."""
    doc = generate_track_doc(7, kind)
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    tracker = LapTracker.from_dict(doc["lap"])
    _drive(tracker, c[-3:] + c[:4])
    assert tracker.lap_t is None
    assert tracker.progress < 0.2


def test_reversing_lowers_progress() -> None:
    doc = generate_track_doc(11, "oval")
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    tracker = LapTracker.from_dict(doc["lap"])
    _drive(tracker, c[:15])
    ahead = tracker.s
    _drive(tracker, list(reversed(c[5:15])))
    assert tracker.s < ahead
    assert tracker.lap_t is None


def test_off_track_time_and_lateral_are_recorded() -> None:
    doc = generate_track_doc(11, "oval")
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    tracker = LapTracker.from_dict(doc["lap"])
    tracker.update(*c[2], 0.0)
    tracker.update(c[3][0] + 5.0, c[3][1], 1.0)  # well outside the 3 m half width
    tracker.update(c[3][0] + 5.0, c[3][1], 2.0)
    assert tracker.max_lateral > 3.0
    assert tracker.off_track_sec > 0.5


def test_carrot_stays_ahead_and_wraps_past_the_line() -> None:
    doc = generate_track_doc(11, "oval")
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    tracker = LapTracker.from_dict(doc["lap"])
    tracker.update(*c[-1], 0.0)  # just behind the line
    x, y, _ = tracker.carrot(6.0)
    assert math.dist((x, y), c[-1]) == pytest.approx(6.0, abs=1.0)
    # carrot beyond the end of the lap wraps to the start of the loop, not past the finish
    assert math.dist((x, y), c[2]) < 4.0


def test_scenario_carries_lap_block() -> None:
    sc = generate_track_scenario(11, "oval")
    assert len(sc["lap"]["centerline"]) > 20
    # far-ahead direction hint only — not a close summon point
    assert 0 < sc["lap"]["carrot_m"] <= 40


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_centerline_is_one_smooth_loop(kind: str) -> None:
    """No long chords: the kidney used to jump 33 m across the infield."""
    c = generate_track_doc(7, kind)["lap"]["centerline"]
    gaps = [math.dist(a, b) for a, b in zip(c, c[1:] + c[:1])]
    assert max(gaps) < 3.0


@pytest.mark.parametrize("kind", TRACK_KINDS)
def test_cone_gates_do_not_sit_on_the_racing_line(kind: str) -> None:
    doc = generate_track_doc(7, kind)
    c = [tuple(p) for p in doc["lap"]["centerline"]]
    cones = [p for p in doc["props"] if p["kind"] == "cone"]
    assert cones
    for p in cones:
        d = min(math.dist((p["pose"]["x"], p["pose"]["y"]), q) for q in c)
        assert d > 1.0


def test_tracks_are_identical_across_processes() -> None:
    """tuple hash() is randomized per process; seeded tracks must not depend on it."""
    code = (
        "from sim.trackgen import generate_track_doc;"
        "import hashlib, json;"
        "d = generate_track_doc(11, 'oval');"
        "print(hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest())"
    )
    digests = set()
    for hashseed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hashseed, "PYTHONPATH": str(REPO_ROOT)}
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env, cwd=REPO_ROOT
        )
        digests.add(out.stdout.strip().splitlines()[-1])
    assert len(digests) == 1


def test_lab_ranking_handles_runs_with_no_finished_laps() -> None:
    pytest.importorskip("torch")
    from scripts.checkpoint_lab import metrics_better

    none_done = {"finished": 0, "collisions": 0, "mean_lap": None, "mean_progress": 0.2}
    further = {"finished": 0, "collisions": 0, "mean_lap": None, "mean_progress": 0.5}
    legacy = {"finished": 0, "collisions": 0, "mean_lap": None}  # entry written before progress existed
    assert metrics_better(further, none_done)
    assert not metrics_better(none_done, further)
    assert not metrics_better(none_done, legacy) or none_done["mean_progress"] > 0
    assert metrics_better({"finished": 1, "collisions": 0, "mean_lap": 50.0, "mean_progress": 0.3}, further)
