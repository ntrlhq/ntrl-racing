"""Load scene JSON into SimWorld obstacles, lanes, and NPCs."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

from canopy.types import LaneSample, Obstacle, Pose

_NPC_RNG = random.Random()

# Untrusted-input bounds — `edit_scene` ships arbitrary JSON from any WS
# client, so collection sizes and numeric ranges need hard caps or a single
# message can wedge the sim (huge grids, NaN physics, unbounded loops).
MAX_PROPS = 5000
MAX_ROADS = 500
MAX_NPCS = 500
MAX_PEDESTRIANS = 500
MAX_PATH_POINTS = 1000
MIN_SCENE_DIM_M = 2.0
MAX_SCENE_DIM_M = 2000.0
MAX_HEIGHTMAP_CELLS = 4_000_000
MAX_ROAD_LENGTH_M = 5000.0
# Per-item caps multiply: lane/sidewalk samples scale with total road length,
# and every moving NPC / pedestrian path build scans all of them.
MAX_TOTAL_ROAD_LENGTH_M = 20_000.0
MAX_PATHING_WORK = 500_000


def _fnum(v: Any, what: str) -> float:
    """Coerce to float and reject non-finite values.

    Python's ``json.loads`` accepts ``NaN``/``Infinity`` literals; letting
    them into poses/sizes corrupts physics silently and then serializes as
    non-standard JSON the browser's strict ``JSON.parse`` drops.
    """
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"non-finite {what}: {v!r}")
    return f


def _clamped(v: Any, lo: float, hi: float, what: str) -> float:
    return max(lo, min(hi, _fnum(v, what)))


def _path_pts(seq: Any, *, cap: int = MAX_PATH_POINTS) -> list[tuple[float, float]]:
    """Validate a waypoint list: capped length, finite coordinates."""
    if not isinstance(seq, Iterable) or isinstance(seq, (str, bytes, dict)):
        return []
    pts: list[tuple[float, float]] = []
    for i, pt in enumerate(islice(seq, cap)):
        try:
            x, y = _pt_xy(pt)
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise ValueError(f"bad path point #{i}: {pt!r}") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"non-finite path point #{i}: {pt!r}")
        pts.append((x, y))
    return pts


def _json_sane(v: Any) -> Any:
    """Replace non-finite floats in a JSON tree with None so ``raw`` scene
    echoes and ``scene_sync`` payloads stay valid strict JSON."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_sane(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_sane(x) for x in v]
    return v


def _clean_heightmap(hm: Any) -> dict[str, Any] | None:
    """Validate a heightmap block; an inconsistent one is dropped, not fatal."""
    if not isinstance(hm, dict):
        return None
    try:
        nx = int(hm["nx"])
        ny = int(hm["ny"])
        cell = float(hm["cell_size"])
        samples = hm["samples"]
        origin = hm.get("origin", (0.0, 0.0))
        ox, oy = float(origin[0]), float(origin[1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if nx < 2 or ny < 2 or nx * ny > MAX_HEIGHTMAP_CELLS:
        return None
    if not math.isfinite(cell) or cell <= 0.0:
        return None
    if not (math.isfinite(ox) and math.isfinite(oy)):
        return None
    if not isinstance(samples, (list, tuple)) or len(samples) != nx * ny:
        return None
    out: list[float] = []
    for s in samples:
        if not isinstance(s, (int, float)) or isinstance(s, bool) or not math.isfinite(s):
            return None
        out.append(float(s))
    return {"nx": nx, "ny": ny, "cell_size": cell, "origin": [ox, oy], "samples": out}


def seed_npc_rng(seed: int | None) -> None:
    """Re-seed the shared NPC replan RNG — a seeded world should get
    deterministic NPC behavior, not a random stream per process."""
    if seed is not None:
        _NPC_RNG.seed(seed)


def _rotated_aabb(w: float, h: float, theta: float) -> tuple[float, float]:
    """Axis-aligned box tightly containing a w×h box rotated by theta."""
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    return w * c + h * s, w * s + h * c


def _pt_xy(pt: Any) -> tuple[float, float]:
    """Waypoint as (x, y) — tolerates [x, y] lists and {"x","y"} dicts."""
    if isinstance(pt, dict):
        return float(pt["x"]), float(pt["y"])
    return float(pt[0]), float(pt[1])


@dataclass
class NpcState:
    id: str
    pose: Pose
    parked: bool = True
    path: list[tuple[float, float]] = field(default_factory=list)
    speed: float = 2.0
    path_index: int = 0


@dataclass
class PedestrianState:
    id: str
    pose: Pose
    path: list[tuple[float, float]] = field(default_factory=list)
    speed: float = 1.2
    path_index: int = 0


@dataclass
class SceneWorld:
    name: str
    size: tuple[float, float]
    ego_spawn: Pose
    obstacles: list[Obstacle]
    lanes: list[LaneSample]
    npcs: list[NpcState]
    pedestrians: list[PedestrianState] = field(default_factory=list)
    walkways: list[LaneSample] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    heightmap: dict[str, Any] | None = None
    environment: dict[str, Any] | None = None
    worldgen_seed: int | None = None


def _prop_obstacle(kind: str, x: float, y: float, scale: float, theta: float = 0.0) -> Obstacle:
    if kind == "cone":
        return Obstacle(type="circle", center=(x, y), radius=0.25 * scale, kind="cone")
    if kind == "barrel":
        return Obstacle(type="circle", center=(x, y), radius=0.35 * scale, kind="barrel")
    if kind == "barrier":
        w, h = _rotated_aabb(1.6 * scale, 0.4 * scale, theta)
        return Obstacle(type="box", center=(x, y), size=(w, h), kind="barrier")
    if kind == "building_box":
        w, h = _rotated_aabb(4.0 * scale, 4.0 * scale, theta)
        return Obstacle(
            type="box", center=(x, y), size=(w, h), kind="building_box"
        )
    if kind == "tree":
        return Obstacle(type="circle", center=(x, y), radius=0.7 * scale, kind="tree")
    if kind == "bush":
        return Obstacle(type="circle", center=(x, y), radius=0.35 * scale, kind="bush")
    if kind == "rock":
        return Obstacle(type="circle", center=(x, y), radius=0.4 * scale, kind="rock")
    if kind == "lake":
        # scale is the water radius in meters; a hard edge — rovers can't swim
        return Obstacle(type="circle", center=(x, y), radius=scale, kind="lake")
    return Obstacle(type="circle", center=(x, y), radius=0.3, kind=kind or "prop")


def _road_lane_samples(road: dict) -> list[LaneSample]:
    pose = road["pose"]
    x0, y0, th = float(pose["x"]), float(pose["y"]), float(pose["theta"])
    length = float(road.get("length", 10))
    kind = road.get("kind", "straight")
    samples: list[LaneSample] = []
    if kind == "intersection":
        # Cross of centerlines, rotated by the road's own heading
        cr, sr = math.cos(th), math.sin(th)
        for s in (-length / 2, 0.0, length / 2):
            for lx, ly, lth in ((s, 0.0, 0.0), (0.0, s, math.pi / 2)):
                samples.append(
                    LaneSample(
                        x=x0 + cr * lx - sr * ly,
                        y=y0 + sr * lx + cr * ly,
                        theta=th + lth,
                    )
                )
        return samples
    if kind == "curve":
        sweep = float(road.get("sweep", math.pi / 2))
        lane_w = float(road.get("lane_width", 3.5))
        lane_n = int(road.get("lane_count", 2))
        # Match WorldView: gentle vs carriageway so corners aren't hook-tight
        radius = max(length / max(sweep, 1e-3), lane_n * lane_w + 5.0)
        steps = 16
        for i in range(steps + 1):
            a = th + (sweep * i) / steps
            # Arc centered such that start is at pose
            cx = x0 - radius * math.sin(th)
            cy = y0 + radius * math.cos(th)
            px = cx + radius * math.sin(a)
            py = cy - radius * math.cos(a)
            samples.append(LaneSample(x=px, y=py, theta=a))
        return samples
    # straight — right-hand drive: legal lane + optional oncoming left
    lane_width = float(road.get("lane_width", 3.5))
    lane_count = int(road.get("lane_count", 2))
    lateral = lane_width * 0.5 if lane_count >= 2 else 0.0
    c, s = math.cos(th), math.sin(th)
    steps = max(4, int(length))
    for i in range(steps + 1):
        d = (length * i) / steps
        # Right / legal lane for road heading
        lx = -lateral
        samples.append(
            LaneSample(
                x=x0 + c * d - s * lx,
                y=y0 + s * d + c * lx,
                theta=th,
            )
        )
        if lane_count >= 2:
            # Left lane = oncoming traffic (opposite heading)
            lx_on = lateral
            samples.append(
                LaneSample(
                    x=x0 + c * d - s * lx_on,
                    y=y0 + s * d + c * lx_on,
                    theta=th + math.pi,
                )
            )
    return samples


def _clean_road(road: dict) -> dict:
    """Bounded copy of a road spec — `length` drives sample counts, so an
    unbounded value is a CPU/memory wedge."""
    r = dict(road)
    pose = r["pose"]
    r["pose"] = {
        "x": _fnum(pose["x"], "road pose x"),
        "y": _fnum(pose["y"], "road pose y"),
        "theta": _fnum(pose.get("theta", 0.0), "road pose theta"),
    }
    r["length"] = _clamped(r.get("length", 10), 0.0, MAX_ROAD_LENGTH_M, "road length")
    r["sweep"] = _clamped(r.get("sweep", math.pi / 2), -8.0 * math.pi, 8.0 * math.pi, "road sweep")
    r["lane_width"] = _clamped(r.get("lane_width", 3.5), 0.1, 50.0, "road lane_width")
    r["lane_count"] = int(_clamped(r.get("lane_count", 2), 1.0, 8.0, "road lane_count"))
    r["sidewalk_width"] = _clamped(r.get("sidewalk_width", 1.5), 0.0, 20.0, "road sidewalk_width")
    return r


def _road_has_sidewalks(road: dict) -> bool:
    if "sidewalks" in road:
        return bool(road["sidewalks"])
    return str(road.get("kind", "straight")) != "intersection"


def _road_has_crosswalk(road: dict) -> bool:
    if "crosswalk" in road:
        return bool(road["crosswalk"])
    return str(road.get("kind", "straight")) == "intersection"


def _road_sidewalk_samples(road: dict) -> list[LaneSample]:
    """Sidewalk centerlines + crosswalk links for pedestrian routing."""
    if not _road_has_sidewalks(road) and not _road_has_crosswalk(road):
        return []
    pose = road["pose"]
    x0, y0, th = float(pose["x"]), float(pose["y"]), float(pose["theta"])
    length = float(road.get("length", 10))
    kind = road.get("kind", "straight")
    lane_width = float(road.get("lane_width", 3.5))
    lane_count = int(road.get("lane_count", 2))
    sw = float(road.get("sidewalk_width", 1.5))
    half_road = (lane_count * lane_width) / 2.0
    offset = half_road + sw / 2.0
    samples: list[LaneSample] = []
    c, s = math.cos(th), math.sin(th)

    if kind == "intersection":
        half = length / 2.0
        for corner in ((half, half), (half, -half), (-half, half), (-half, -half)):
            samples.append(
                LaneSample(
                    x=x0 + c * corner[0] - s * corner[1],
                    y=y0 + s * corner[0] + c * corner[1],
                    theta=th,
                )
            )
        if _road_has_crosswalk(road):
            for arm_th, along in (
                (0.0, half * 0.85),
                (math.pi / 2, half * 0.85),
                (math.pi, half * 0.85),
                (-math.pi / 2, half * 0.85),
            ):
                ac, asn = math.cos(arm_th), math.sin(arm_th)
                for lat in (-offset * 0.6, 0.0, offset * 0.6):
                    lx = ac * along - asn * lat
                    ly = asn * along + ac * lat
                    samples.append(
                        LaneSample(
                            x=x0 + c * lx - s * ly,
                            y=y0 + s * lx + c * ly,
                            theta=th + arm_th + math.pi / 2,
                        )
                    )
        return samples

    if kind == "curve":
        if not _road_has_sidewalks(road):
            return samples
        sweep = float(road.get("sweep", math.pi / 2))
        radius = max(length / max(sweep, 1e-3), lane_count * lane_width + 5.0)
        steps = 12
        for side in (-1.0, 1.0):
            r = radius + side * offset
            for i in range(steps + 1):
                a = th + (sweep * i) / steps
                cx = x0 - radius * math.sin(th)
                cy = y0 + radius * math.cos(th)
                px = cx + r * math.sin(a)
                py = cy - r * math.cos(a)
                samples.append(LaneSample(x=px, y=py, theta=a))
        return samples

    # straight sidewalks
    if _road_has_sidewalks(road):
        steps = max(4, int(length))
        for side in (-1.0, 1.0):
            lat = side * offset
            for i in range(steps + 1):
                d = (length * i) / steps
                samples.append(
                    LaneSample(
                        x=x0 + c * d - s * lat,
                        y=y0 + s * d + c * lat,
                        theta=th,
                    )
                )
    if _road_has_crosswalk(road):
        for d in (0.6, length - 0.6):
            for lat in (-half_road * 0.8, 0.0, half_road * 0.8):
                samples.append(
                    LaneSample(
                        x=x0 + c * d - s * lat,
                        y=y0 + s * d + c * lat,
                        theta=th + math.pi / 2,
                    )
                )
    return samples


def parse_scene(data: dict[str, Any]) -> SceneWorld:
    meta = data.get("meta", {})
    size = meta.get("size", [40, 40])
    if not isinstance(size, (list, tuple)) or len(size) < 2:
        size = [40, 40]
    sx = _clamped(size[0], MIN_SCENE_DIM_M, MAX_SCENE_DIM_M, "meta.size[0]")
    sy = _clamped(size[1], MIN_SCENE_DIM_M, MAX_SCENE_DIM_M, "meta.size[1]")
    spawn = data.get("ego_spawn", {"x": 0, "y": 0, "theta": 0})
    ego_spawn = Pose(
        x=_fnum(spawn["x"], "ego_spawn.x"),
        y=_fnum(spawn["y"], "ego_spawn.y"),
        theta=_fnum(spawn.get("theta", 0.0), "ego_spawn.theta"),
    )
    obstacles: list[Obstacle] = []
    for prop in islice(data.get("props", []) or [], MAX_PROPS):
        if not isinstance(prop, dict) or not isinstance(prop.get("pose"), dict):
            continue
        p = prop["pose"]
        obstacles.append(
            _prop_obstacle(
                str(prop.get("kind", "prop")),
                _fnum(p["x"], "prop pose x"),
                _fnum(p["y"], "prop pose y"),
                _clamped(prop.get("scale", 1.0), 0.01, 1000.0, "prop scale"),
                theta=_fnum(p.get("theta", 0.0), "prop pose theta"),
            )
        )

    lanes: list[LaneSample] = []
    walkways: list[LaneSample] = []
    total_road_m = 0.0
    for road in islice(data.get("roads", []) or [], MAX_ROADS):
        if not isinstance(road, dict) or not isinstance(road.get("pose"), dict):
            continue
        road = _clean_road(road)
        total_road_m += road["length"]
        if total_road_m > MAX_TOTAL_ROAD_LENGTH_M:
            raise ValueError(
                f"total road length exceeds {MAX_TOTAL_ROAD_LENGTH_M:.0f} m"
            )
        lanes.extend(_road_lane_samples(road))
        walkways.extend(_road_sidewalk_samples(road))

    npcs: list[NpcState] = []
    for npc in islice(data.get("npcs", []) or [], MAX_NPCS):
        if not isinstance(npc, dict) or not isinstance(npc.get("pose"), dict):
            continue
        p = npc["pose"]
        npcs.append(
            NpcState(
                id=str(npc.get("id", f"npc_{len(npcs)}")),
                pose=Pose(
                    x=_fnum(p["x"], "npc pose x"),
                    y=_fnum(p["y"], "npc pose y"),
                    theta=_fnum(p.get("theta", 0.0), "npc pose theta"),
                ),
                parked=bool(npc.get("parked", True)),
                path=_path_pts(npc.get("path", [])),
                speed=_clamped(npc.get("speed", 2.0), 0.0, 100.0, "npc speed"),
            )
        )

    pedestrians: list[PedestrianState] = []
    for ped in islice(data.get("pedestrians", []) or [], MAX_PEDESTRIANS):
        if not isinstance(ped, dict) or not isinstance(ped.get("pose"), dict):
            continue
        p = ped["pose"]
        pedestrians.append(
            PedestrianState(
                id=str(ped.get("id", f"ped_{len(pedestrians)}")),
                pose=Pose(
                    x=_fnum(p["x"], "ped pose x"),
                    y=_fnum(p["y"], "ped pose y"),
                    theta=_fnum(p.get("theta", 0.0), "ped pose theta"),
                ),
                path=_path_pts(ped.get("path", [])),
                speed=_clamped(ped.get("speed", 1.2), 0.0, 100.0, "ped speed"),
            )
        )
    moving = sum(1 for n in npcs if not n.parked)
    work = moving * len(lanes) + len(pedestrians) * len(walkways)
    if work > MAX_PATHING_WORK:
        raise ValueError(
            f"scene too dense for path planning: {moving} moving npcs x "
            f"{len(lanes)} lane samples + {len(pedestrians)} pedestrians x "
            f"{len(walkways)} walkway samples > {MAX_PATHING_WORK}"
        )
    ensure_moving_npc_paths(npcs, lanes)
    ensure_pedestrian_paths(pedestrians, walkways)

    environment = data.get("environment")
    seed_raw = data.get("worldgen_seed", meta.get("seed"))
    try:
        worldgen_seed = int(seed_raw) if seed_raw is not None else None
    except (TypeError, ValueError):
        worldgen_seed = None
    return SceneWorld(
        name=str(meta.get("name", "scene")),
        size=(sx, sy),
        ego_spawn=ego_spawn,
        obstacles=obstacles,
        lanes=lanes,
        npcs=npcs,
        pedestrians=pedestrians,
        walkways=walkways,
        raw=_json_sane(data),
        heightmap=_clean_heightmap(data.get("heightmap")),
        environment=_json_sane(environment) if isinstance(environment, dict) else None,
        worldgen_seed=worldgen_seed,
    )


def load_scene_file(path: str | Path) -> SceneWorld:
    p = Path(path)
    with p.open(encoding="utf-8") as f:
        return parse_scene(json.load(f))


def nearest_lane(lanes: list[LaneSample], pose: Pose) -> LaneSample | None:
    if not lanes:
        return None
    best = None
    best_d = float("inf")
    for s in lanes:
        d = math.hypot(s.x - pose.x, s.y - pose.y)
        if d < best_d:
            best_d = d
            best = s
    return best


def lane_ahead(lanes: list[LaneSample], pose: Pose, distance: float) -> LaneSample | None:
    """Pick a lane sample roughly `distance` meters ahead of pose along heading."""
    if not lanes:
        return None
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    target_x = pose.x + c * distance
    target_y = pose.y + s * distance
    best = None
    best_d = float("inf")
    for sample in lanes:
        ex = c * (sample.x - pose.x) + s * (sample.y - pose.y)
        if ex < 0.2:
            continue
        d = math.hypot(sample.x - target_x, sample.y - target_y)
        if d < best_d:
            best_d = d
            best = sample
    return best or nearest_lane(lanes, pose)


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _heading_aligned(a: float, b: float) -> bool:
    return math.cos(_angle_diff(a, b)) > 0.0


def _legal_lane_samples(lanes: list[LaneSample], theta: float) -> list[LaneSample]:
    return [s for s in lanes if _heading_aligned(theta, s.theta)]


def _forward_segment(from_xy: tuple[float, float], to_xy: tuple[float, float], heading: float) -> bool:
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    if math.hypot(dx, dy) < 1e-6:
        return True
    return math.cos(_angle_diff(math.atan2(dy, dx), heading)) > -0.15


def _synth_forward(pose: Pose, distance: float = 16.0, n: int = 8) -> list[tuple[float, float]]:
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return [
        (pose.x + c * distance * (i / n), pose.y + s * distance * (i / n))
        for i in range(n + 1)
    ]


def build_forward_lane_path(
    pose: Pose,
    lanes: list[LaneSample],
    count: int = 20,
) -> list[tuple[float, float]]:
    """Open cruise along legal-direction lane samples — never reverses or wraps."""
    legal = _legal_lane_samples(lanes, pose.theta)
    pool = legal if len(legal) >= 2 else list(lanes)
    if len(pool) < 2:
        return _synth_forward(pose)

    nearest_i = min(range(len(pool)), key=lambda i: math.hypot(pool[i].x - pose.x, pool[i].y - pose.y))
    path: list[tuple[float, float]] = [(pose.x, pose.y)]
    idx = nearest_i
    used: set[int] = set()
    guard = 0
    heading = pose.theta
    while len(path) < count and guard < len(pool) * 2:
        guard += 1
        pt = pool[idx]
        last = path[-1]
        cand_xy = (pt.x, pt.y)
        if math.hypot(pt.x - last[0], pt.y - last[1]) > 0.3:
            if not _forward_segment(last, cand_xy, heading):
                break
            path.append(cand_xy)
            dx = cand_xy[0] - last[0]
            dy = cand_xy[1] - last[1]
            if math.hypot(dx, dy) > 1e-6:
                heading = math.atan2(dy, dx)
        used.add(idx)

        c, s = math.cos(pt.theta), math.sin(pt.theta)
        best_j: int | None = None
        best_score = -float("inf")
        for j, cand in enumerate(pool):
            if j in used:
                continue
            ex = c * (cand.x - pt.x) + s * (cand.y - pt.y)
            ey = -s * (cand.x - pt.x) + c * (cand.y - pt.y)
            if ex < 0.15:
                continue
            if legal and not _heading_aligned(pt.theta, cand.theta):
                continue  # opposite carriageway
            score = ex - abs(ey) * 2.5
            if score > best_score:
                best_score = score
                best_j = j
        if best_j is None:
            break
        idx = best_j

    if len(path) < 2:
        return _synth_forward(pose)
    return path


def build_uturn_path(pose: Pose, lanes: list[LaneSample], count: int = 22) -> list[tuple[float, float]]:
    """U-turn into the opposite lane, then cruise (sim-driven, no reversing along path)."""
    nearest = nearest_lane(lanes, pose)
    # Prefer turning toward opposite-lane samples
    opp_theta = (nearest.theta + math.pi) if nearest else (pose.theta + math.pi)
    opposite = _legal_lane_samples(lanes, opp_theta)
    # Side: +1 = left U-turn in ego (typical), choose toward opposite lane
    side = 1.0
    if opposite:
        target = min(opposite, key=lambda sm: math.hypot(sm.x - pose.x, sm.y - pose.y))
        lx = math.cos(pose.theta) * (target.x - pose.x) + math.sin(pose.theta) * (target.y - pose.y)
        ly = -math.sin(pose.theta) * (target.x - pose.x) + math.cos(pose.theta) * (target.y - pose.y)
        if abs(ly) > 0.2:
            side = 1.0 if ly > 0 else -1.0

    radius = 4.0
    n_arc = 10
    path: list[tuple[float, float]] = [(pose.x, pose.y)]
    for i in range(1, n_arc + 1):
        a = (math.pi * i) / n_arc
        # Arc in ego frame, then to world
        ex = radius * math.sin(a)
        ey = side * radius * (1.0 - math.cos(a))
        c, s = math.cos(pose.theta), math.sin(pose.theta)
        path.append((pose.x + c * ex - s * ey, pose.y + s * ex + c * ey))

    land = path[-1]
    land_pose = Pose(x=land[0], y=land[1], theta=pose.theta + side * math.pi)
    cruise = build_forward_lane_path(land_pose, lanes, count=max(6, count - len(path)))
    for pt in cruise[1:]:
        if math.hypot(pt[0] - path[-1][0], pt[1] - path[-1][1]) > 0.25:
            path.append(pt)
    return path if len(path) >= 2 else _synth_forward(pose)


def build_turn_path(pose: Pose, lanes: list[LaneSample], count: int = 20) -> list[tuple[float, float]]:
    """Turn onto a crossing / differently headed legal lane when available."""
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    candidates: list[LaneSample] = []
    for sample in lanes:
        ex = c * (sample.x - pose.x) + s * (sample.y - pose.y)
        if ex < 1.0 or ex > 18.0:
            continue
        dth = abs(_angle_diff(sample.theta, pose.theta))
        if 0.4 < dth < 2.4:  # ~25°–140° — a real turn, not U or straight
            candidates.append(sample)
    if not candidates:
        return build_forward_lane_path(pose, lanes, count=count)

    target = min(
        candidates,
        key=lambda sm: math.hypot(sm.x - pose.x, sm.y - pose.y) + 0.5 * abs(_angle_diff(sm.theta, pose.theta)),
    )
    # Approach curve toward target sample, then cruise on its heading
    path: list[tuple[float, float]] = [(pose.x, pose.y)]
    for i in range(1, 7):
        t = i / 6.0
        # Ease toward target position
        path.append((pose.x + (target.x - pose.x) * t, pose.y + (target.y - pose.y) * t))
    land_pose = Pose(x=target.x, y=target.y, theta=target.theta)
    cruise = build_forward_lane_path(land_pose, lanes, count=max(6, count - len(path)))
    for pt in cruise[1:]:
        if math.hypot(pt[0] - path[-1][0], pt[1] - path[-1][1]) > 0.25:
            path.append(pt)
    return path if len(path) >= 2 else build_forward_lane_path(pose, lanes, count=count)


def replan_npc_path(
    npc: NpcState,
    lanes: list[LaneSample],
    rng: random.Random | None = None,
) -> None:
    """Sim-only: pick continue / U-turn / turn. Canopy does not drive NPCs."""
    rng = rng or _NPC_RNG
    pose = npc.pose
    if not lanes:
        npc.path = _synth_forward(pose)
        npc.path_index = 0
        return

    roll = rng.random()
    forward = build_forward_lane_path(pose, lanes)
    # End of road / short cruise → bias toward U-turn or turn
    if len(forward) < 5:
        roll = min(roll + 0.35, 0.99)

    if roll < 0.55:
        path = forward
    elif roll < 0.82:
        path = build_uturn_path(pose, lanes)
    else:
        path = build_turn_path(pose, lanes)

    # Sanitize: drop any reverse segments relative to progress
    cleaned: list[tuple[float, float]] = [path[0]]
    heading = pose.theta
    for pt in path[1:]:
        if _forward_segment(cleaned[-1], pt, heading):
            dx = pt[0] - cleaned[-1][0]
            dy = pt[1] - cleaned[-1][1]
            if math.hypot(dx, dy) > 1e-6:
                heading = math.atan2(dy, dx)
            cleaned.append(pt)
    if len(cleaned) < 2:
        cleaned = forward if len(forward) >= 2 else _synth_forward(pose)
    npc.path = cleaned
    npc.path_index = 0


def step_npcs(
    npcs: list[NpcState],
    dt: float,
    lanes: list[LaneSample] | None = None,
    rng: random.Random | None = None,
) -> None:
    """Advance moving NPCs along open paths; replan at end (no forward/back looping).

    NPCs ignore world obstacles (phase through props). Sim-driven only — not Canopy.
    """
    lane_list = lanes or []
    for npc in npcs:
        if npc.parked:
            continue
        if len(npc.path) < 2:
            replan_npc_path(npc, lane_list, rng)
            if len(npc.path) < 2:
                continue

        # Past end → replan (continue / U-turn / turn). Never wrap the path.
        if npc.path_index >= len(npc.path):
            replan_npc_path(npc, lane_list, rng)
            continue

        tx, ty = npc.path[npc.path_index]
        dx = tx - npc.pose.x
        dy = ty - npc.pose.y
        dist = math.hypot(dx, dy)
        if dist < 0.45:
            npc.path_index += 1
            if npc.path_index >= len(npc.path):
                replan_npc_path(npc, lane_list, rng)
                continue
            tx, ty = npc.path[npc.path_index]
            dx = tx - npc.pose.x
            dy = ty - npc.pose.y
            dist = math.hypot(dx, dy)

        if dist < 1e-6:
            npc.path_index += 1
            continue

        # If next waypoint is behind us, abort and replan (illegal reverse cruise)
        desired = math.atan2(dy, dx)
        if math.cos(_angle_diff(desired, npc.pose.theta)) < -0.2 and dist > 1.0:
            replan_npc_path(npc, lane_list, rng)
            continue

        step = min(npc.speed * dt, dist)
        npc.pose = Pose(
            x=npc.pose.x + math.cos(desired) * step,
            y=npc.pose.y + math.sin(desired) * step,
            theta=desired,
        )


def build_lane_path_from_pose(pose: Pose, lanes: list[LaneSample], count: int = 24) -> list[tuple[float, float]]:
    """Initial open cruise path for a moving NPC."""
    return build_forward_lane_path(pose, lanes, count=count)


def ensure_moving_npc_paths(npcs: list[NpcState], lanes: list[LaneSample]) -> None:
    """Fill/rebuild cruise paths — open legal-direction paths only (no reverse loops)."""
    for npc in npcs:
        if npc.parked:
            continue
        # Drop authored paths that reverse; always prefer sim open cruise
        if len(npc.path) >= 2:
            heading = npc.pose.theta
            bad = False
            for i in range(len(npc.path) - 1):
                if not _forward_segment(npc.path[i], npc.path[i + 1], heading):
                    bad = True
                    break
                dx = npc.path[i + 1][0] - npc.path[i][0]
                dy = npc.path[i + 1][1] - npc.path[i][1]
                if math.hypot(dx, dy) > 1e-6:
                    heading = math.atan2(dy, dx)
            if not bad and lanes:
                mid = npc.path[len(npc.path) // 2]
                d = min(math.hypot(sm.x - mid[0], sm.y - mid[1]) for sm in lanes)
                if d < 6.0:
                    npc.path_index = 0
                    continue
        npc.path = build_forward_lane_path(npc.pose, lanes)
        npc.path_index = 0


def npc_obstacles(npcs: list[NpcState]) -> list[Obstacle]:
    """Ego still senses NPCs; NPCs themselves do not collide with world props."""
    return [
        Obstacle(type="circle", center=(n.pose.x, n.pose.y), radius=1.1, kind="npc") for n in npcs
    ]


def build_walkway_path(
    pose: Pose,
    walkways: list[LaneSample],
    count: int = 16,
) -> list[tuple[float, float]]:
    """Nearest-neighbor stroll along sidewalk / crosswalk samples."""
    if len(walkways) < 2:
        return _synth_forward(pose, distance=8.0, n=6)
    remaining = list(walkways)
    cur = min(remaining, key=lambda s: math.hypot(s.x - pose.x, s.y - pose.y))
    path: list[tuple[float, float]] = [(pose.x, pose.y), (cur.x, cur.y)]
    remaining = [s for s in remaining if s is not cur]
    while len(path) < count and remaining:
        last = path[-1]
        nxt = min(remaining, key=lambda s: math.hypot(s.x - last[0], s.y - last[1]))
        d = math.hypot(nxt.x - last[0], nxt.y - last[1])
        if d > 12.0:
            break
        path.append((nxt.x, nxt.y))
        remaining = [s for s in remaining if s is not nxt]
    if len(path) < 2:
        return _synth_forward(pose, distance=8.0, n=6)
    return path


def ensure_pedestrian_paths(
    peds: list[PedestrianState], walkways: list[LaneSample]
) -> None:
    for ped in peds:
        if len(ped.path) >= 2:
            continue
        ped.path = build_walkway_path(ped.pose, walkways)
        ped.path_index = 0


def replan_pedestrian_path(
    ped: PedestrianState, walkways: list[LaneSample], rng: random.Random | None = None
) -> None:
    # Walkway stroll is deterministic nearest-neighbor; rng kept for the
    # shared replan signature used by step_*.
    ped.path = build_walkway_path(ped.pose, walkways)
    ped.path_index = 0


def step_pedestrians(
    peds: list[PedestrianState],
    dt: float,
    walkways: list[LaneSample] | None = None,
    rng: random.Random | None = None,
) -> None:
    walk = list(walkways or [])
    r = rng or _NPC_RNG
    for ped in peds:
        if len(ped.path) < 2:
            replan_pedestrian_path(ped, walk, r)
            if len(ped.path) < 2:
                continue
        if ped.path_index >= len(ped.path):
            replan_pedestrian_path(ped, walk, r)
            continue
        tx, ty = ped.path[ped.path_index]
        dx = tx - ped.pose.x
        dy = ty - ped.pose.y
        dist = math.hypot(dx, dy)
        if dist < 0.35:
            ped.path_index += 1
            if ped.path_index >= len(ped.path):
                replan_pedestrian_path(ped, walk, r)
            continue
        desired = math.atan2(dy, dx)
        step = min(ped.speed * dt, dist)
        ped.pose = Pose(
            x=ped.pose.x + math.cos(desired) * step,
            y=ped.pose.y + math.sin(desired) * step,
            theta=desired,
        )


def pedestrian_obstacles(peds: list[PedestrianState]) -> list[Obstacle]:
    return [
        Obstacle(
            type="circle",
            center=(p.pose.x, p.pose.y),
            radius=0.35,
            kind="pedestrian",
        )
        for p in peds
    ]
