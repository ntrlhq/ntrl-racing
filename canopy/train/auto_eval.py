"""Auto-train / auto-eval — Canopy scores Summon episodes for Instinct BC."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from canopy.types import LaneSample, PathDot, Pose

_SCENES_DIR = Path(__file__).resolve().parents[2] / "scenes"


def load_scene_goals(scene_name: str) -> tuple[Pose, ...]:
    """Optional curated Summon goals next to a scene JSON (`{name}_goals.json`)."""
    path = _SCENES_DIR / f"{scene_name}_goals.json"
    if not path.exists():
        return ()
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return ()
    out: list[Pose] = []
    for g in data.get("goals", []):
        try:
            out.append(
                Pose(
                    x=float(g["x"]),
                    y=float(g["y"]),
                    theta=float(g.get("theta", 0.0)),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(out)


@dataclass
class EpisodeScore:
    arrived: bool = False
    collided: bool = False
    timed_out: bool = False
    duration_sec: float = 0.0
    path_len_m: float = 0.0
    soft_near_hits: int = 0
    samples_buffered: int = 0

    @property
    def success(self) -> bool:
        return self.arrived and not self.collided and not self.timed_out

    @property
    def reward(self) -> float:
        if self.collided:
            return -1.0
        if self.timed_out:
            return -0.3
        if not self.arrived:
            return 0.0
        # Prefer quicker arrivals; soft bumps are mild penalty
        time_term = max(0.0, 1.0 - self.duration_sec / 60.0)
        soft_pen = min(0.25, 0.02 * self.soft_near_hits)
        return max(0.0, 0.55 + 0.45 * time_term - soft_pen)


@dataclass
class PilotCurriculumState:
    """Human Pilot drives auto-train-style Summon goals for BC demos."""

    active: bool = False
    episodes_total: int = 10
    episode_index: int = 0
    max_episode_sec: float = 40.0
    arrive_radius: float = 1.2
    episode_t0: float = 0.0
    successes: int = 0
    failures: int = 0
    status: str = "idle"
    samples_episode: int = 0
    procedural: bool = True
    last_seed: int | None = None


@dataclass
class AutoTrainState:
    active: bool = False
    episodes_total: int = 10
    episode_index: int = 0  # 0-based current
    max_episode_sec: float = 40.0
    save_successes: bool = True
    retrain_after: bool = False
    force_source: str = "instinct"  # on-policy Instinct labels
    episode_t0: float = 0.0
    episode_collided: bool = False
    soft_near_hits: int = 0
    last_pose: Pose | None = None
    path_len_m: float = 0.0
    successes: int = 0
    failures: int = 0
    status: str = "idle"
    last_score: EpisodeScore | None = None
    # Buffered demo rows for current episode (flushed only on success)
    buffer: list[dict[str, Any]] = field(default_factory=list)
    saved_samples: int = 0
    retrain_message: str = ""
    procedural: bool = True
    last_seed: int | None = None


def _fit_goal_range(
    world_size: tuple[float, float] | None,
    min_dist: float,
    max_dist: float,
) -> tuple[float, float, float, float, float, float]:
    """Shrink 8–35 m defaults to the map's usable span; return hx/hy extents."""
    from sim.worldgen import goal_distance_bounds

    sx, sy = world_size or (80.0, 80.0)
    lo, hi = goal_distance_bounds((sx, sy))
    mn = max(min_dist, lo)
    mx = min(max_dist, hi)
    if mn > mx:
        mn, mx = lo, hi
    margin = min(12.0, max(1.0, min(sx, sy) * 0.15))
    hx = max(0.0, sx / 2.0 - margin)
    hy = max(0.0, sy / 2.0 - margin)
    return sx, sy, mn, mx, hx, hy


def _sample_open_goal(
    ego: Pose,
    obstacles: Sequence[Any],
    rng: random.Random,
    min_dist: float,
    max_dist: float,
    world_size: tuple[float, float] | None,
) -> Pose | None:
    from sim.worldgen import point_clear_of_hard

    _sx, _sy, min_dist, max_dist, hx, hy = _fit_goal_range(world_size, min_dist, max_dist)
    for _ in range(80):
        ang = rng.uniform(-math.pi, math.pi)
        dist = rng.uniform(min_dist, max_dist)
        x = ego.x + math.cos(ang) * dist
        y = ego.y + math.sin(ang) * dist
        if abs(x) > hx or abs(y) > hy:
            continue
        if point_clear_of_hard(x, y, obstacles, radius=2.5):
            return Pose(x=x, y=y, theta=ang)
    return None


def sample_summon_goal(
    lanes: Sequence[LaneSample],
    ego: Pose,
    *,
    rng: random.Random | None = None,
    min_dist: float = 8.0,
    max_dist: float = 35.0,
    presets: Sequence[Pose] | None = None,
    scene_name: str | None = None,
    obstacles: Sequence[Any] | None = None,
    world_size: tuple[float, float] | None = None,
) -> Pose:
    """Pick a Summon goal — curated scene presets when available, else lane samples."""
    r = rng or random.Random()
    preset_list: Sequence[Pose]
    if presets is not None:
        preset_list = presets
    elif scene_name and not str(scene_name).startswith("wilds_"):
        preset_list = load_scene_goals(scene_name)
    else:
        preset_list = ()

    if preset_list:
        # Test-ground loop spans ~50m — allow farther curated markers
        hi = max(max_dist, 60.0)
        candidates = [
            p
            for p in preset_list
            if min_dist <= math.hypot(p.x - ego.x, p.y - ego.y) <= hi
        ]
        if not candidates:
            candidates = [
                p
                for p in preset_list
                if math.hypot(p.x - ego.x, p.y - ego.y) >= min_dist
            ]
        if candidates:
            return r.choice(list(candidates))

    if not lanes:
        _sx, _sy, min_dist, max_dist, hx, hy = _fit_goal_range(
            world_size, min_dist, max_dist
        )
        if obstacles is not None:
            picked = _sample_open_goal(
                ego, obstacles, r, min_dist, max_dist, world_size
            )
            if picked is not None:
                return picked
        # Fallback: point ahead of ego, clamped to the usable interior
        c, s = math.cos(ego.theta), math.sin(ego.theta)
        d = 0.5 * (min_dist + max_dist)
        fx = max(-hx, min(hx, ego.x + c * d))
        fy = max(-hy, min(hy, ego.y + s * d))
        if obstacles is not None:
            from sim.worldgen import point_clear_of_hard

            if not point_clear_of_hard(fx, fy, obstacles, radius=2.5):
                picked = _sample_open_goal(
                    ego, obstacles, r, min_dist, max_dist, world_size
                )
                if picked is not None:
                    return picked
        return Pose(x=fx, y=fy, theta=ego.theta)

    candidates = [
        sm
        for sm in lanes
        if min_dist <= math.hypot(sm.x - ego.x, sm.y - ego.y) <= max_dist
    ]
    if not candidates:
        # Prefer anything beyond min_dist (even past max_dist) over a trivial nearby goal
        candidates = [
            sm
            for sm in lanes
            if math.hypot(sm.x - ego.x, sm.y - ego.y) >= min_dist
        ]
    if not candidates:
        # All lane samples too close — place a synthetic goal ahead so arrival isn't instant
        c, s = math.cos(ego.theta), math.sin(ego.theta)
        return Pose(
            x=ego.x + c * min_dist,
            y=ego.y + s * min_dist,
            theta=ego.theta,
        )
    sm = r.choice(candidates)
    return Pose(x=sm.x, y=sm.y, theta=sm.theta)


def buffer_sample_from_instinct(
    *,
    t: float,
    pose: Pose,
    instinct_path: list[PathDot],
    instinct_drive: str,
    cmd_v: float,
    cmd_k: float,
    vx: float,
    omega: float,
    image: Any,
    episode: int,
    teacher: str = "instinct",
    summon_goal: Pose | None = None,
    ranges: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One BC row: ego cam + on-policy Instinct path."""
    from canopy.log.demo import InstinctDemoLogger

    drive = str(instinct_drive)
    # Keep stop labels as stop — training drops them. Do not rewrite to crawl
    # with a zero cmd/path (that taught contradictory forward motion).
    return {
        "t": t,
        "pose": {
            "x": pose.x,
            "y": pose.y,
            "theta": pose.theta,
            "frame": pose.frame,
        },
        "odometry": {"vx": vx, "omega": omega},
        "ranges": ranges or {},
        "teleop": {"throttle": 0.0, "steer": 0.0},
        "cmd": {"target_velocity": cmd_v, "target_curvature": cmd_k},
        "teacher_path": [{"x": d.x, "y": d.y, "t": d.t} for d in instinct_path],
        "teacher_drive": drive,
        "jpeg_b64": InstinctDemoLogger.encode_image_jpeg(image),
        "image_hw": list(image.shape[:2]) if image is not None and hasattr(image, "shape") else None,
        "source": "auto_train",
        "episode": episode,
        "teacher": teacher,
        "summon_goal": (
            None
            if summon_goal is None
            else {
                "x": summon_goal.x,
                "y": summon_goal.y,
                "theta": summon_goal.theta,
            }
        ),
    }
