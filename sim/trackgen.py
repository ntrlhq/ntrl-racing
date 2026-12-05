"""Seeded racing-circuit generator for UGV benchmarks.

Produces closed-loop tracks as scene documents (and headless scenario dicts):
cone gates on the centerline (soft), barrier curbs on both edges (hard), and
a few off-track trees. Road segments along the centerline give the scene a
lane graph so lane-following instincts and the guide path have something to
follow.

Kinds: oval, kidney, figure8, slalom. Deterministic per (kind, seed).
"""

from __future__ import annotations

import math
import random
from typing import Any

TRACK_KINDS = ("oval", "kidney", "figure8", "slalom", "random")

TRACK_HALF_WIDTH_M = 3.0      # drivable half width (curbs sit at ±this)
GATE_SPACING_M = 10.0         # cone gate every N meters along the loop
GATE_OFFSET_M = 2.0           # each gate is a cone pair this far either side of the centerline
CARROT_M = 25.0               # rolling goal this far ahead on the centerline — a far direction hint, not a close target; the model picks its own line/braking
CURB_SPACING_M = 6.0          # barrier curb every N meters per edge (gaps are policed by lap off-track timing)
SAMPLE_SPACING_M = 2.0        # centerline sampling / road segment length
MARGIN_M = 9.0                # world margin around the track bounding box
START_BACK_M = 6.0            # spawn this far behind the start/finish line
ARRIVE_RADIUS_M = 2.0


def _resample(points: list[tuple[float, float]], spacing: float) -> list[tuple[float, float, float]]:
    """Resample a closed polyline to ~`spacing` steps, returning (x, y, heading)."""
    pts = list(points)
    if len(pts) < 3:
        raise ValueError("track needs at least 3 centerline points")
    segs: list[float] = []
    total = 0.0
    for a, b in zip(pts, pts[1:] + pts[:1]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        segs.append(d)
        total += d
    n = max(8, int(total / spacing))
    out: list[tuple[float, float, float]] = []
    acc = 0.0
    for i, (a, b) in enumerate(zip(pts, pts[1:] + pts[:1])):
        d = segs[i]
        if d < 1e-9:
            continue
        steps = max(1, int(d / spacing))
        for k in range(steps):
            t = k / steps
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
                        math.atan2(b[1] - a[1], b[0] - a[0])))
    return out


def _centerline(kind: str, rng: random.Random) -> list[tuple[float, float]]:
    """Closed-loop centerline as a coarse polyline (world coords, roughly centered at 0)."""
    if kind == "oval":
        rx = rng.uniform(14.0, 22.0)
        ry = rng.uniform(9.0, 14.0)
        n = 48
        return [
            (rx * math.cos(2 * math.pi * i / n), ry * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]
    if kind == "kidney":
        # Bean-shaped closed curve: an ellipse whose ends are pulled up so the
        # bottom side is flatter than the top. One smooth loop, no chords.
        a = rng.uniform(16.0, 22.0)
        b = rng.uniform(9.0, 12.0)
        d = rng.uniform(0.35, 0.55) * b
        n = 64
        return [
            (a * math.cos(2 * math.pi * i / n),
             b * math.sin(2 * math.pi * i / n) + d * math.cos(2 * math.pi * i / n) ** 2)
            for i in range(n)
        ]
    if kind == "figure8":
        a = rng.uniform(13.0, 18.0)
        n = 64
        pts = []
        for i in range(n):
            t = 2 * math.pi * i / n
            denom = 1.0 + math.sin(t) ** 2
            pts.append((a * math.cos(t) / denom, a * math.sin(t) * math.cos(t) / denom))
        return pts
    if kind == "slalom":
        # Stadium with a sinusoidal top straight (chicanes) + semicircular ends
        length = rng.uniform(36.0, 48.0)
        half_w = rng.uniform(8.0, 11.0)
        n_wig = 2
        # Keep chicane curvature gentle: a bend tighter than the half width puts
        # the inner curb across the racing line
        k = 2 * math.pi * n_wig / length
        amp = min(rng.uniform(2.0, 3.5), 0.2 / (k * k))
        return _slalom_loop(length, half_w, amp, n_wig, n_straight=24, n_arc=16)
    if kind == "random":
        # Unseen circuit: closed Catmull-Rom spline through jittered control
        # points — straights, sweepers, hairpins, esses, all mixed.
        n = rng.randint(6, 10)
        base_r = rng.uniform(14.0, 24.0)
        cps = []
        for i in range(n):
            a = 2.0 * math.pi * i / n
            r = base_r * rng.uniform(0.55, 1.45)
            cps.append((r * math.cos(a), r * math.sin(a)))
        return _catmull_rom_closed(cps, samples_per_seg=14)
    raise ValueError(f"unknown track kind {kind!r}")


def _catmull_rom_closed(cps: list[tuple[float, float]], samples_per_seg: int) -> list[tuple[float, float]]:
    """Closed Catmull-Rom spline through control points → smooth closed loop."""
    pts: list[tuple[float, float]] = []
    n = len(cps)
    for i in range(n):
        p0 = cps[(i - 1) % n]
        p1 = cps[i]
        p2 = cps[(i + 1) % n]
        p3 = cps[(i + 2) % n]
        for k in range(samples_per_seg):
            t = k / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            pts.append((x, y))
    return pts


def _slalom_loop(length: float, half_w: float, amp: float, n_wig: int, n_straight: int, n_arc: int) -> list[tuple[float, float]]:
    """Closed loop: wiggly top straight, semicircular right end, straight bottom, semicircular left end."""
    r = half_w + amp + 1.5
    pts: list[tuple[float, float]] = []
    for i in range(n_straight + 1):
        x = -length / 2 + length * i / n_straight
        y = amp * math.sin(2 * math.pi * n_wig * i / n_straight)
        pts.append((x, y + r))
    # right end semicircle from (L/2, r) to (L/2, -r), bulging +x
    for i in range(1, n_arc + 1):
        a = math.pi / 2 - math.pi * i / n_arc
        pts.append((length / 2 + r * math.cos(a), r * math.sin(a)))
    # bottom straight back
    for i in range(1, n_straight + 1):
        x = length / 2 - length * i / n_straight
        pts.append((x, -r))
    # left end semicircle from (-L/2, -r) to (-L/2, r), bulging -x
    for i in range(1, n_arc + 1):
        a = -math.pi / 2 - math.pi * i / n_arc
        pts.append((-length / 2 + r * math.cos(a), r * math.sin(a)))
    return pts


def _blocks_other_stretch(
    x: float, y: float, idx: int, pts: list[tuple[float, float, float]], clearance: float
) -> bool:
    """True if (x, y) sits within `clearance` of a stretch of track far from `idx` along the loop.

    A figure-8 crosses itself: curbs and gates for one branch would otherwise land
    on the other branch's racing line at the crossing.
    """
    n = len(pts)
    near = max(8, n // 8)  # samples counted as "the same stretch"
    for j in range(n):
        gap = abs(j - idx)
        if min(gap, n - gap) <= near:
            continue
        if math.hypot(x - pts[j][0], y - pts[j][1]) < clearance:
            return True
    return False


def generate_track_doc(seed: int, kind: str, *, half_width: float = TRACK_HALF_WIDTH_M) -> dict[str, Any]:
    """Build a full scene document for a seeded track."""
    if kind not in TRACK_KINDS:
        raise ValueError(f"unknown track kind {kind!r}; choose from {TRACK_KINDS}")
    # String seeds hash deterministically; tuple hash() is randomized per process
    rng = random.Random(f"{kind}:{seed}")
    raw = _centerline(kind, rng)
    samples = _resample(raw, SAMPLE_SPACING_M)

    # Center the track in the world with a margin
    xs = [p[0] for p in samples]
    ys = [p[1] for p in samples]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    size = (max(xs) - min(xs) + 2 * MARGIN_M, max(ys) - min(ys) + 2 * MARGIN_M)
    pts = [(x - cx + size[0] / 2.0, y - cy + size[1] / 2.0, th) for x, y, th in samples]

    props: list[dict[str, Any]] = []
    # Cone gates: a soft pair flanking the racing line every GATE_SPACING_M
    # (a cone on the centerline would be hit by any rover that follows the track)
    arc = 0.0
    gate_at = 0.0
    for i in range(len(pts)):
        if i:
            x0, y0, _ = pts[i - 1]
            x1, y1, _ = pts[i]
            arc += math.hypot(x1 - x0, y1 - y0)
        if arc >= gate_at:
            x, y, th = pts[i]
            nx, ny = -math.sin(th), math.cos(th)
            for side in (1.0, -1.0):
                cx, cy = x + side * GATE_OFFSET_M * nx, y + side * GATE_OFFSET_M * ny
                if _blocks_other_stretch(cx, cy, i, pts, 1.2):
                    continue
                props.append({
                    "kind": "cone",
                    "scale": 1.2,
                    "pose": {"x": round(cx, 3), "y": round(cy, 3), "theta": round(th, 3)},
                })
            gate_at = arc + GATE_SPACING_M
    # Barrier curbs on both edges
    arc = 0.0
    curb_at = 0.0
    for i in range(len(pts)):
        if i:
            x0, y0, _ = pts[i - 1]
            x1, y1, _ = pts[i]
            arc += math.hypot(x1 - x0, y1 - y0)
        if arc >= curb_at:
            x, y, th = pts[i]
            nx, ny = -math.sin(th), math.cos(th)  # left normal
            for side in (1.0, -1.0):
                bx, by = x + side * half_width * nx, y + side * half_width * ny
                if _blocks_other_stretch(bx, by, i, pts, half_width + 1.0):
                    continue
                props.append({
                    "kind": "barrier",
                    "scale": 1.0,
                    "pose": {"x": round(bx, 3), "y": round(by, 3), "theta": round(th, 3)},
                })
            curb_at = arc + CURB_SPACING_M
    # Off-track trees (hard decor)
    n_trees = rng.randint(2, 5)
    for _ in range(n_trees):
        k = rng.randrange(len(pts))
        x, y, th = pts[k]
        nx, ny = -math.sin(th), math.cos(th)
        side = rng.choice((1.0, -1.0))
        d = half_width + rng.uniform(3.0, 6.0)
        scale = rng.uniform(0.8, 1.3)
        tx, ty = x + side * d * nx, y + side * d * ny
        if _blocks_other_stretch(tx, ty, k, pts, half_width + 1.0):
            continue
        props.append({"kind": "tree", "scale": scale, "pose": {"x": round(tx, 3), "y": round(ty, 3), "theta": 0.0}})

    # Road segments along the centerline (single lane at the center)
    roads: list[dict[str, Any]] = []
    for i in range(len(pts)):
        x, y, th = pts[i]
        x2, y2, _ = pts[(i + 1) % len(pts)]
        seg = math.hypot(x2 - x, y2 - y)
        roads.append({
            "kind": "straight",
            "pose": {"x": round(x, 3), "y": round(y, 3), "theta": round(th, 3)},
            "length": round(seg, 3),
            "lane_count": 1,
            "lane_width": 2 * half_width,
            "has_sidewalk": False,
        })

    # Spawn START_BACK_M behind the start/finish line, goal on the line
    back = max(1, int(START_BACK_M / SAMPLE_SPACING_M))
    sx, sy, sth = pts[-back]
    gx, gy, _ = pts[0]

    return {
        "meta": {"name": f"track_{kind}_{seed}", "size": [round(size[0], 2), round(size[1], 2)], "seed": seed},
        "ego_spawn": {"x": round(sx, 3), "y": round(sy, 3), "theta": round(sth, 3)},
        "props": props,
        "roads": roads,
        "npcs": [],
        "summon_goal": {"x": round(gx, 3), "y": round(gy, 3), "theta": 0.0},
        # Lap timing: forward progress along this centerline from the start line
        "lap": {
            "centerline": [[round(x, 3), round(y, 3)] for x, y, _ in pts],
            "half_width": half_width,
            "carrot_m": CARROT_M,
        },
    }


def _obstacle_dicts(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert scene props to scenario-world obstacle entries."""
    from sim.scene_loader import _prop_obstacle

    out: list[dict[str, Any]] = []
    for prop in doc.get("props", []):
        p = prop.get("pose", {})
        obs = _prop_obstacle(
            str(prop.get("kind", "prop")),
            float(p.get("x", 0.0)),
            float(p.get("y", 0.0)),
            float(prop.get("scale", 1.0)),
            theta=float(p.get("theta", 0.0)),
        )
        if obs.type == "circle":
            out.append({"type": "circle", "center": [obs.center[0], obs.center[1]], "radius": obs.radius, "kind": obs.kind})
        else:
            out.append({"type": "box", "center": [obs.center[0], obs.center[1]], "size": [obs.size[0], obs.size[1]], "kind": obs.kind})
    return out


def generate_track_scenario(
    seed: int,
    kind: str,
    *,
    embodiment: str = "configs/racing.yaml",
    duration_sec: float = 120.0,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Headless scenario dict: drive the full loop back to the start/finish line."""
    doc = generate_track_doc(seed, kind)
    size = doc["meta"]["size"]
    spawn = doc["ego_spawn"]
    goal = doc["summon_goal"]
    instinct: dict[str, Any] = {}
    if provider:
        instinct["provider"] = provider
    if model:
        instinct["provider"] = "learned"
        instinct["model"] = model
    scenario: dict[str, Any] = {
        "name": doc["meta"]["name"],
        "world": {"size": size, "obstacles": _obstacle_dicts(doc)},
        "agent": {"spawn": spawn, "embodiment": embodiment},
        "mission": {"type": "summon", "goal": goal},
        "lap": doc["lap"],
        "duration_sec": duration_sec,
        "assert": [
            {"type": "no_collision"},
            {"type": "arrive_within", "max_sec": duration_sec},
            {"type": "stay_on_track", "max_off_track_sec": 8.0},
        ],
    }
    if instinct:
        scenario["instinct"] = instinct
    return scenario


def generate_wild_scenario(
    seed: int,
    *,
    embodiment: str = "configs/rc_rover.yaml",
    duration_sec: float = 60.0,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """General-UGV work site: a seeded procedural wilds map with a work goal
    (summon arrival, not laps)."""
    from sim.worldgen import generate_world
    from sim.scene_loader import parse_scene

    gw = generate_world(int(seed))
    scene = parse_scene(gw.scene)
    goal = gw.goal or (scene.raw or {}).get("summon_goal")
    gx = float(goal[0] if isinstance(goal, (list, tuple)) else goal["x"])
    gy = float(goal[1] if isinstance(goal, (list, tuple)) else goal["y"])
    instinct: dict[str, Any] = {}
    if provider:
        instinct["provider"] = provider
    if model:
        instinct["provider"] = "learned"
        instinct["model"] = model
    scenario: dict[str, Any] = {
        "name": f"wild_{seed}",
        "world": {"size": list(scene.size), "obstacles": _obstacle_dicts(scene.raw or gw.scene)},
        "agent": {"spawn": {"x": scene.ego_spawn.x, "y": scene.ego_spawn.y, "theta": scene.ego_spawn.theta},
                  "embodiment": embodiment},
        "mission": {"type": "summon", "goal": {"x": gx, "y": gy}},
        "duration_sec": duration_sec,
        "assert": [{"type": "no_collision"}, {"type": "arrive_within", "max_sec": duration_sec}],
    }
    if instinct:
        scenario["instinct"] = instinct
    return scenario


def load_benchmark(path: str | Any) -> list[dict[str, Any]]:
    """Read a benchmark manifest: {tracks: [{name, kind, seed}, ...]} or
    {worksites: [{name, seed}, ...]} for general-UGV work maps."""
    from canopy.runtime.config import load_yaml

    data = load_yaml(path)
    out = []
    for t in data.get("tracks", []):
        out.append({
            "name": str(t.get("name", f"{t.get('kind')}_{t.get('seed')}")),
            "type": "track",
            "kind": str(t["kind"]),
            "seed": int(t["seed"]),
        })
    for w in data.get("worksites", []):
        out.append({
            "name": str(w.get("name", f"wild_{w.get('seed')}")),
            "type": "work",
            "seed": int(w["seed"]),
        })
    return out
