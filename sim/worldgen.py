"""Seeded off-road world generation — heightmap, cover, and lighting."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from canopy.types import Obstacle

TimeOfDay = Literal["dawn", "morning", "noon", "dusk", "overcast", "night"]

WORLD_SIZE = (80.0, 80.0)
WORLD_SIZE_MIN_M = 10.0
WORLD_SIZE_MAX_M = 320.0
HEIGHTMAP_N = 64
# Keep ~1.25 m cells as maps grow, capped so sync payloads stay sane
HEIGHTMAP_CELL_M = 1.25
HEIGHTMAP_N_MAX = 224
MAX_HEIGHT_M = 5.0
CLEAR_RADIUS_M = 3.0
EDGE_MARGIN_M = 12.0
MAX_SPAWN_SLOPE = 0.22  # rise/run
TREE_COUNT = (45, 85)
BUSH_COUNT = (55, 110)
ROCK_COUNT = (22, 48)
# Cover counts scale with area, capped so huge maps don't turn into walls
COVER_AREA_CAP = 6.0
FOREST_GROVE_FRACTION = 0.45  # share of trees packed into groves
GROVE_COUNT = (1, 4)
GROVE_SPAN_FRACTION = 0.11  # grove scatter sigma as a fraction of map span
LAKE_MIN_RADIUS_M = 3.5
LAKE_MAX_RADIUS_M = 9.0
LAKE_DEPTH_M = (0.7, 1.5)
GOAL_DIST_MIN_M = 8.0
GOAL_DIST_MAX_M = 35.0
ROVER_RADIUS_M = 0.15
NAV_CELL_M = 0.75
GOAL_SAMPLES = 80
LAYOUT_RETRIES = 8
SPAWN_RETRIES = 6

TIME_PRESETS: dict[str, dict[str, float | str]] = {
    "dawn": {
        "time_of_day": "dawn",
        "sun_azimuth": 1.15,
        "sun_elevation": 0.18,
        "fog_near": 22.0,
        "fog_far": 78.0,
    },
    "morning": {
        "time_of_day": "morning",
        "sun_azimuth": 0.85,
        "sun_elevation": 0.55,
        "fog_near": 40.0,
        "fog_far": 110.0,
    },
    "noon": {
        "time_of_day": "noon",
        "sun_azimuth": 0.35,
        "sun_elevation": 1.22,
        "fog_near": 50.0,
        "fog_far": 130.0,
    },
    "dusk": {
        "time_of_day": "dusk",
        "sun_azimuth": 3.85,
        "sun_elevation": 0.16,
        "fog_near": 20.0,
        "fog_far": 70.0,
    },
    "overcast": {
        "time_of_day": "overcast",
        "sun_azimuth": 0.6,
        "sun_elevation": 0.85,
        "fog_near": 18.0,
        "fog_far": 65.0,
    },
    "night": {
        "time_of_day": "night",
        "sun_azimuth": 4.3,
        "sun_elevation": 0.28,
        "fog_near": 12.0,
        "fog_far": 48.0,
    },
}


def _fade(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _hash2(ix: int, iy: int, salt: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + salt * 1274126177) & 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    return n / 4294967295.0


def _value_noise(x: float, y: float, salt: int) -> float:
    x0 = math.floor(x)
    y0 = math.floor(y)
    fx = x - x0
    fy = y - y0
    u = _fade(fx)
    v = _fade(fy)
    n00 = _hash2(x0, y0, salt)
    n10 = _hash2(x0 + 1, y0, salt)
    n01 = _hash2(x0, y0 + 1, salt)
    n11 = _hash2(x0 + 1, y0 + 1, salt)
    nx0 = n00 * (1.0 - u) + n10 * u
    nx1 = n01 * (1.0 - u) + n11 * u
    return nx0 * (1.0 - v) + nx1 * v


def _fbm(x: float, y: float, salt: int, octaves: int = 4) -> float:
    amp = 1.0
    freq = 1.0
    total = 0.0
    norm = 0.0
    for i in range(octaves):
        total += amp * _value_noise(x * freq, y * freq, salt + i * 101)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / max(norm, 1e-9)


@dataclass
class Heightmap:
    origin: tuple[float, float]
    cell_size: float
    nx: int
    ny: int
    samples: list[float]
    max_height: float = MAX_HEIGHT_M

    def _index(self, i: int, j: int) -> int:
        i = max(0, min(self.nx - 1, i))
        j = max(0, min(self.ny - 1, j))
        return j * self.nx + i

    def height_at(self, x: float, y: float) -> float:
        """Bilinear sample; out-of-range clamps to the rim."""
        u = (x - self.origin[0]) / self.cell_size
        v = (y - self.origin[1]) / self.cell_size
        i0 = math.floor(u)
        j0 = math.floor(v)
        fu = u - i0
        fv = v - j0
        h00 = self.samples[self._index(i0, j0)]
        h10 = self.samples[self._index(i0 + 1, j0)]
        h01 = self.samples[self._index(i0, j0 + 1)]
        h11 = self.samples[self._index(i0 + 1, j0 + 1)]
        hx0 = h00 * (1.0 - fu) + h10 * fu
        hx1 = h01 * (1.0 - fu) + h11 * fu
        return hx0 * (1.0 - fv) + hx1 * fv

    def slope_at(self, x: float, y: float, eps: float = 0.75) -> float:
        """Approximate rise/run from finite differences (meters per meter)."""
        dx = self.height_at(x + eps, y) - self.height_at(x - eps, y)
        dy = self.height_at(x, y + eps) - self.height_at(x, y - eps)
        return math.hypot(dx, dy) / (2.0 * eps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": [self.origin[0], self.origin[1]],
            "cell_size": self.cell_size,
            "nx": self.nx,
            "ny": self.ny,
            "samples": [round(s, 3) for s in self.samples],
            "max_height": self.max_height,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Heightmap:
        origin = data["origin"]
        return cls(
            origin=(float(origin[0]), float(origin[1])),
            cell_size=float(data["cell_size"]),
            nx=int(data["nx"]),
            ny=int(data["ny"]),
            samples=[float(s) for s in data["samples"]],
            max_height=float(data.get("max_height", MAX_HEIGHT_M)),
        )


@dataclass
class EnvironmentState:
    time_of_day: TimeOfDay
    sun_azimuth: float
    sun_elevation: float
    fog_near: float
    fog_far: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_of_day": self.time_of_day,
            "sun_azimuth": round(self.sun_azimuth, 4),
            "sun_elevation": round(self.sun_elevation, 4),
            "fog_near": round(self.fog_near, 2),
            "fog_far": round(self.fog_far, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnvironmentState:
        tod = str(data.get("time_of_day", "noon"))
        if tod not in TIME_PRESETS:
            tod = "noon"
        return cls(
            time_of_day=tod,  # type: ignore[arg-type]
            sun_azimuth=float(data["sun_azimuth"]),
            sun_elevation=float(data["sun_elevation"]),
            fog_near=float(data["fog_near"]),
            fog_far=float(data["fog_far"]),
        )


@dataclass
class GeneratedWorld:
    seed: int
    scene: dict[str, Any]
    heightmap: Heightmap
    environment: EnvironmentState
    spawn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    goal: tuple[float, float, float] | None = None
    props: list[dict[str, Any]] = field(default_factory=list)

    def to_sync_dict(self) -> dict[str, Any]:
        return {
            "type": "scene_sync",
            "scene": self.scene,
            "heightmap": self.heightmap.to_dict(),
            "environment": self.environment.to_dict(),
            "seed": self.seed,
        }


def _build_heightmap(
    rng: random.Random,
    size: tuple[float, float],
    n: int,
    salt: int,
    *,
    max_height: float = MAX_HEIGHT_M,
) -> Heightmap:
    sx, sy = size
    span = max(sx, sy)
    # Square cells sized off the longer axis, then enough samples per axis to
    # span the whole map (a wide map needs more columns than rows).
    cell = span / max(n - 1, 1)
    nx = max(2, int(math.ceil(sx / cell - 1e-9)) + 1)
    ny = max(2, int(math.ceil(sy / cell - 1e-9)) + 1)
    origin = (-sx / 2.0, -sy / 2.0)
    # Stretch so ~3–4 hills fit across the map
    scale = 4.2
    samples: list[float] = []
    peak = 0.0
    for j in range(ny):
        for i in range(nx):
            u = (i * cell / span) * scale
            v = (j * cell / span) * scale
            h = _fbm(u, v, salt, octaves=5)
            # Square a bit so valleys flatten and peaks read in the hood cam
            h = h**1.15
            samples.append(h)
            if h > peak:
                peak = h
    if peak > 1e-6:
        samples = [s / peak * max_height for s in samples]
    else:
        samples = [0.0] * (nx * ny)
    return Heightmap(
        origin=origin,
        cell_size=cell,
        nx=nx,
        ny=ny,
        samples=samples,
        max_height=max_height,
    )


def _heightmap_n(size: tuple[float, float]) -> int:
    """Grid resolution that keeps ~HEIGHTMAP_CELL_M cells for a map span."""
    return max(
        HEIGHTMAP_N,
        min(HEIGHTMAP_N_MAX, int(round(max(size) / HEIGHTMAP_CELL_M))),
    )


def _max_height(size: tuple[float, float]) -> float:
    """Bigger maps get taller hills, capped at 2x the default relief."""
    return MAX_HEIGHT_M * min(2.0, max(1.0, max(size) / 140.0))


def clamp_world_size(size: tuple[float, float]) -> tuple[float, float]:
    return (
        min(WORLD_SIZE_MAX_M, max(WORLD_SIZE_MIN_M, float(size[0]))),
        min(WORLD_SIZE_MAX_M, max(WORLD_SIZE_MIN_M, float(size[1]))),
    )


def _cover_scale(size: tuple[float, float]) -> float:
    """Cover-count multiplier relative to the 80x80 default world."""
    base = WORLD_SIZE[0] * WORLD_SIZE[1]
    return min(COVER_AREA_CAP, max(0.25, (size[0] * size[1]) / base))


def _density_at(x: float, y: float, size: tuple[float, float], salt: int) -> float:
    sx, sy = size
    nx = (x + sx / 2.0) / max(sx, 1.0) * 5.5
    ny = (y + sy / 2.0) / max(sy, 1.0) * 5.5
    return _fbm(nx, ny, salt, octaves=3)


def _in_bounds(x: float, y: float, size: tuple[float, float], margin: float) -> bool:
    hx, hy = size[0] / 2.0, size[1] / 2.0
    return -hx + margin <= x <= hx - margin and -hy + margin <= y <= hy - margin


def _clear_of(
    x: float,
    y: float,
    placed: Sequence[tuple[float, float, float]],
    radius: float,
) -> bool:
    for px, py, pr in placed:
        if math.hypot(x - px, y - py) < radius + pr:
            return False
    return True


def _prop(
    kind: str, i: int, x: float, y: float, scale: float, theta: float
) -> dict[str, Any]:
    return {
        "id": f"{kind}_{i}",
        "kind": kind,
        "pose": {"x": round(x, 3), "y": round(y, 3), "theta": round(theta, 4)},
        "scale": round(scale, 3),
    }


def _prop_radius(kind: str, scale: float) -> float:
    if kind == "tree":
        return 0.7 * scale
    if kind == "bush":
        return 0.35 * scale
    if kind == "rock":
        return 0.4 * scale
    if kind == "lake":
        return scale  # lake scale is the water radius in meters
    return 0.3 * scale


def _edge_margin(size: tuple[float, float]) -> float:
    return min(EDGE_MARGIN_M, max(1.0, min(size) * 0.15))


def goal_distance_bounds(size: tuple[float, float]) -> tuple[float, float]:
    """Min/max spawn→goal distance for this map size.

    Default worlds use 8–35 m. If the usable span (shortest side minus edge
    margin) is smaller than 8 m, distances scale to 25%–80% of that span so a
    tiny custom map still gets an interior goal instead of failing generation.
    """
    margin = _edge_margin(size)
    usable = max(1.0, min(size) - 2.0 * margin)
    if usable < GOAL_DIST_MIN_M:
        lo = max(0.5, usable * 0.25)
        hi = max(lo + 0.25, usable * 0.8)
        return (lo, hi)
    # Big maps get longer summon legs so the extra space is actually used
    hi = min(usable * 0.95, max(GOAL_DIST_MAX_M, usable * 0.55))
    return (GOAL_DIST_MIN_M, hi)


# Covers the largest legal scene (MAX_SCENE_DIM_M=2000 → ~7.1M cells at
# 0.75 m); beyond that a grid request is treated as unroutable, not OOM.
MAX_NAV_CELLS = 8_000_000


def _nav_dims(
    size: tuple[float, float], cell: float
) -> tuple[float, float, int, int]:
    """Nav grid dims; (0, 0) cells means "unroutable" — callers index via
    `_cell_index`, which returns None for a zero-size grid."""
    sx, sy = size
    if not (math.isfinite(sx) and math.isfinite(sy)) or not math.isfinite(cell):
        return 0.0, 0.0, 0, 0
    if cell <= 0.0 or sx <= 0.0 or sy <= 0.0:
        return 0.0, 0.0, 0, 0
    nx = max(1, int(math.ceil(sx / cell)))
    ny = max(1, int(math.ceil(sy / cell)))
    if nx * ny > MAX_NAV_CELLS:
        return 0.0, 0.0, 0, 0
    return -sx / 2.0, -sy / 2.0, nx, ny


def _block_grid(
    obstacles: Sequence[Obstacle],
    size: tuple[float, float],
    *,
    rover_radius: float,
    cell: float,
) -> bytearray:
    ox, oy, nx, ny = _nav_dims(size, cell)
    blocked = bytearray(nx * ny)
    inflate = rover_radius
    for ob in obstacles:
        if ob.is_soft:
            continue
        cx, cy = ob.center
        # Circumradius for boxes — an AABB half-extent lets cells inside the
        # rotated footprint read as free
        rad = (
            ob.radius
            if ob.type == "circle"
            else math.hypot(float(ob.size[0]), float(ob.size[1])) * 0.5
        )
        r = rad + inflate
        i0 = max(0, int((cx - r - ox) / cell))
        i1 = min(nx - 1, int((cx + r - ox) / cell))
        j0 = max(0, int((cy - r - oy) / cell))
        j1 = min(ny - 1, int((cy + r - oy) / cell))
        r2 = r * r
        for j in range(j0, j1 + 1):
            wy = oy + (j + 0.5) * cell
            row = j * nx
            for i in range(i0, i1 + 1):
                wx = ox + (i + 0.5) * cell
                if (wx - cx) * (wx - cx) + (wy - cy) * (wy - cy) <= r2:
                    blocked[row + i] = 1
    return blocked


def _cell_index(
    x: float, y: float, ox: float, oy: float, nx: int, ny: int, cell: float
) -> int | None:
    # floor so points just outside the negative rim are not truncated into cell 0
    i = math.floor((x - ox) / cell)
    j = math.floor((y - oy) / cell)
    if i < 0 or j < 0 or i >= nx or j >= ny:
        return None
    return j * nx + i


def flood_reachable(
    start: tuple[float, float],
    obstacles: Sequence[Obstacle],
    size: tuple[float, float],
    *,
    rover_radius: float = ROVER_RADIUS_M,
    cell: float = NAV_CELL_M,
) -> bytearray | None:
    """4-connected visit mask from start, or None if spawn is blocked/OOB."""
    sx, sy = size
    if sx <= 0 or sy <= 0 or cell <= 0:
        return None
    ox, oy, nx, ny = _nav_dims(size, cell)
    blocked = _block_grid(obstacles, size, rover_radius=rover_radius, cell=cell)
    s_i = _cell_index(start[0], start[1], ox, oy, nx, ny, cell)
    if s_i is None or blocked[s_i]:
        return None
    seen = bytearray(nx * ny)
    q: deque[int] = deque([s_i])
    seen[s_i] = 1
    while q:
        cur = q.popleft()
        ci = cur % nx
        cj = cur // nx
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni = ci + di
            nj = cj + dj
            if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                continue
            n = nj * nx + ni
            if seen[n] or blocked[n]:
                continue
            seen[n] = 1
            q.append(n)
    return seen


def path_exists(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: Sequence[Obstacle],
    size: tuple[float, float],
    *,
    rover_radius: float = ROVER_RADIUS_M,
    cell: float = NAV_CELL_M,
) -> bool:
    """True iff a collision-free 4-connected grid path exists spawn→goal.

    Soft obstacles (bushes, cones, barrels, pedestrians) are ignored. Hard
    disks (trees, rocks, …) are inflated by ``rover_radius``. Cells outside
    the map rectangle are blocked.
    """
    visited = flood_reachable(
        start, obstacles, size, rover_radius=rover_radius, cell=cell
    )
    if visited is None:
        return False
    ox, oy, nx, ny = _nav_dims(size, cell)
    g_i = _cell_index(goal[0], goal[1], ox, oy, nx, ny, cell)
    return g_i is not None and bool(visited[g_i])


def shortest_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    obstacles: Sequence[Obstacle],
    size: tuple[float, float],
    *,
    rover_radius: float = ROVER_RADIUS_M,
    cell: float = NAV_CELL_M,
) -> list[tuple[float, float]] | None:
    """Collision-free 4-connected route as world XY waypoints, or None."""
    sx, sy = size
    if sx <= 0 or sy <= 0 or cell <= 0:
        return None
    ox, oy, nx, ny = _nav_dims(size, cell)
    blocked = _block_grid(obstacles, size, rover_radius=rover_radius, cell=cell)
    s_i = _cell_index(start[0], start[1], ox, oy, nx, ny, cell)
    g_i = _cell_index(goal[0], goal[1], ox, oy, nx, ny, cell)
    if s_i is None or g_i is None or blocked[s_i] or blocked[g_i]:
        return None
    if s_i == g_i:
        return [start, goal]
    parent = [-1] * (nx * ny)
    seen = bytearray(nx * ny)
    q: deque[int] = deque([s_i])
    seen[s_i] = 1
    found = False
    while q:
        cur = q.popleft()
        if cur == g_i:
            found = True
            break
        ci = cur % nx
        cj = cur // nx
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni = ci + di
            nj = cj + dj
            if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                continue
            n = nj * nx + ni
            if seen[n] or blocked[n]:
                continue
            seen[n] = 1
            parent[n] = cur
            q.append(n)
    if not found:
        return None
    cells: list[int] = []
    cur = g_i
    while True:
        cells.append(cur)
        if cur == s_i:
            break
        cur = parent[cur]
        if cur < 0:
            return None
    cells.reverse()
    pts = [
        (ox + (idx % nx + 0.5) * cell, oy + (idx // nx + 0.5) * cell) for idx in cells
    ]
    pts[0] = start
    pts[-1] = goal
    return pts


def embed_terrain(
    scene: dict[str, Any],
    *,
    heightmap: dict[str, Any] | None,
    environment: dict[str, Any] | None,
    seed: int | None,
) -> dict[str, Any]:
    """Stamp heightmap / lighting / seed onto a SceneDoc dict for save/load."""
    out = dict(scene)
    if heightmap is not None:
        out["heightmap"] = heightmap
    if environment is not None:
        out["environment"] = environment
    if seed is not None:
        out["worldgen_seed"] = seed
        meta = dict(out.get("meta") or {})
        meta["seed"] = seed
        out["meta"] = meta
    return out


def _fallback_goal_on_ring(
    spawn: tuple[float, float, float],
    size: tuple[float, float],
    min_d: float,
    max_d: float,
) -> tuple[float, float, float]:
    """Deterministic last-resort goal on the spawn distance ring, in-bounds."""
    margin = _edge_margin(size)
    hx = size[0] / 2.0 - margin
    hy = size[1] / 2.0 - margin
    sx, sy, th0 = spawn
    for i in range(16):
        th = th0 + (i * 2.0 * math.pi / 16.0)
        gx = sx + math.cos(th) * min_d
        gy = sy + math.sin(th) * min_d
        d = math.hypot(gx - sx, gy - sy)
        if _in_bounds(gx, gy, size, margin) and min_d - 1e-6 <= d <= max_d + 1e-6:
            return (gx, gy, th)
    if abs(sx) < 1e-6 and abs(sy) < 1e-6:
        ang = 0.0
    else:
        ang = math.atan2(-sy, -sx)
    gx = max(-hx, min(hx, sx + math.cos(ang) * min_d))
    gy = max(-hy, min(hy, sy + math.sin(ang) * min_d))
    return (gx, gy, th0)


def _pick_flat(
    rng: random.Random,
    hm: Heightmap,
    size: tuple[float, float],
    *,
    avoid: Sequence[tuple[float, float, float]],
    attempts: int = 80,
) -> tuple[float, float] | None:
    margin = _edge_margin(size)
    hx, hy = size[0] / 2.0 - margin, size[1] / 2.0 - margin
    if hx <= 1.0 or hy <= 1.0:
        return (0.0, 0.0)
    for _ in range(attempts):
        x = rng.uniform(-hx, hx)
        y = rng.uniform(-hy, hy)
        if hm.slope_at(x, y) > MAX_SPAWN_SLOPE:
            continue
        if not _clear_of(x, y, avoid, CLEAR_RADIUS_M):
            continue
        return (x, y)
    return None


def _pick_lake_site(
    rng: random.Random,
    hm: Heightmap,
    size: tuple[float, float],
    *,
    avoid: Sequence[tuple[float, float, float]],
    attempts: int = 60,
) -> tuple[float, float, float] | None:
    """Low, flat interior spot for a lake. Returns (x, y, radius) or None."""
    r_max = min(LAKE_MAX_RADIUS_M, min(size) * 0.09)
    if r_max <= LAKE_MIN_RADIUS_M:
        return None
    margin = _edge_margin(size)
    hx, hy = size[0] / 2.0 - margin, size[1] / 2.0 - margin
    if hx <= 2.0 or hy <= 2.0:
        return None
    best: tuple[float, float, float] | None = None
    best_h = float("inf")
    for _ in range(attempts):
        x = rng.uniform(-hx, hx)
        y = rng.uniform(-hy, hy)
        r = rng.uniform(LAKE_MIN_RADIUS_M, r_max)
        if hm.slope_at(x, y) > 0.1:
            continue
        if not _in_bounds(x, y, size, margin + r):
            continue
        if not _clear_of(x, y, avoid, r + CLEAR_RADIUS_M):
            continue
        h = hm.height_at(x, y)
        if h < best_h:
            best_h = h
            best = (x, y, r)
    return best


def _carve_lake(
    hm: Heightmap,
    cx: float,
    cy: float,
    radius: float,
    depth: float,
) -> float:
    """Depress heightmap samples into a bowl; returns the water level.

    Samples inside the radius are pulled down to a smooth bowl whose rim meets
    the center height, so the waterline sits at grade at the shore.
    """
    water = hm.height_at(cx, cy)
    i0 = max(0, int((cx - radius - hm.origin[0]) / hm.cell_size))
    i1 = min(hm.nx - 1, int((cx + radius - hm.origin[0]) / hm.cell_size) + 1)
    j0 = max(0, int((cy - radius - hm.origin[1]) / hm.cell_size))
    j1 = min(hm.ny - 1, int((cy + radius - hm.origin[1]) / hm.cell_size) + 1)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            x = hm.origin[0] + i * hm.cell_size
            y = hm.origin[1] + j * hm.cell_size
            d = math.hypot(x - cx, y - cy)
            if d >= radius:
                continue
            bowl = water - depth * (1.0 - (d / radius) ** 2)
            k = j * hm.nx + i
            hm.samples[k] = min(hm.samples[k], bowl)
    return water


def generate_world(
    seed: int | None = None,
    *,
    size: tuple[float, float] = WORLD_SIZE,
    heightmap_n: int | None = None,
) -> GeneratedWorld:
    """Build a deterministic off-road SceneDoc + heightmap + lighting.

    Spawn and goal keep a local clearance disk. After trees/rocks are placed, a
    2D occupancy-grid flood fill must find a rover-sized path between them.
    Bushes are soft and do not block that check. Goal distance is 8–35 m on
    default maps and grows with usable span; see ``goal_distance_bounds``.

    ``size`` is clamped to [WORLD_SIZE_MIN_M, WORLD_SIZE_MAX_M] per side. Maps
    larger than ~100 m carve lakes into the heightmap and pack a share of
    trees into groves; cover counts scale with map area (capped).
    """
    if seed is None:
        seed = random.randint(1, 2_147_483_646)
    rng = random.Random(seed)
    size = clamp_world_size(size)
    n = heightmap_n if heightmap_n is not None else _heightmap_n(size)
    hm = _build_heightmap(
        rng, size, n, salt=seed ^ 0x9E3779B9, max_height=_max_height(size)
    )
    min_d, max_d = goal_distance_bounds(size)
    density_salt = seed ^ 0x85EBCA6B
    cover = _cover_scale(size)
    span = max(size)

    # Lakes carve the heightmap first so spawn/cover avoid the water. Only
    # worth the space on larger maps.
    lake_props: list[dict[str, Any]] = []
    lake_disks: list[tuple[float, float, float]] = []
    if span >= 100.0:
        n_lakes = 1 + (1 if rng.random() < 0.6 else 0)
        if span > 200.0 and rng.random() < 0.5:
            n_lakes += 1
        for i in range(n_lakes):
            site = _pick_lake_site(rng, hm, size, avoid=lake_disks)
            if site is None:
                break
            lx, ly, lr = site
            water = _carve_lake(hm, lx, ly, lr, rng.uniform(*LAKE_DEPTH_M))
            p = _prop("lake", i, lx, ly, lr, 0.0)
            p["pose"]["z"] = round(water, 3)
            lake_props.append(p)
            lake_disks.append((lx, ly, lr))
    lake_obs = obstacles_from_props(lake_props)

    spawn = (0.0, 0.0, 0.0)
    goal: tuple[float, float, float] | None = None
    hard_props: list[dict[str, Any]] = []

    def _heading(xy: tuple[float, float]) -> float:
        best_th = rng.uniform(-math.pi, math.pi)
        best_score = -1.0
        look = min(8.0, max(2.0, min_d))
        for _ in range(12):
            th = rng.uniform(-math.pi, math.pi)
            fx = xy[0] + math.cos(th) * look
            fy = xy[1] + math.sin(th) * look
            score = 1.0 - min(1.0, hm.slope_at(fx, fy) / 0.5)
            if _in_bounds(fx, fy, size, 4.0):
                score += 0.3
            if score > best_score:
                best_score = score
                best_th = th
        return best_th

    def _place_kind(
        kind: str,
        count: int,
        placed: list[tuple[float, float, float]],
        *,
        prefer_forest: bool,
        prefer_slope: bool,
    ) -> list[dict[str, Any]]:
        hx = max(0.0, size[0] / 2.0 - 2.0)
        hy = max(0.0, size[1] / 2.0 - 2.0)
        out: list[dict[str, Any]] = []
        if hx <= 0.0 or hy <= 0.0:
            return out
        made = 0
        attempts = 0
        limit = max(1, count) * 18
        while made < count and attempts < limit:
            attempts += 1
            x = rng.uniform(-hx, hx)
            y = rng.uniform(-hy, hy)
            slope = hm.slope_at(x, y)
            dens = _density_at(x, y, size, density_salt)
            if kind == "tree" and slope > 0.38:
                continue
            if prefer_forest and dens < 0.48:
                continue
            if kind == "bush" and dens < 0.28 and rng.random() < 0.55:
                continue
            if prefer_slope and slope < 0.08 and rng.random() < 0.5:
                continue
            if kind == "rock" and dens > 0.72:
                continue
            if kind == "tree":
                scale = rng.uniform(0.75, 1.45)
            elif kind == "bush":
                scale = rng.uniform(0.55, 1.25)
            else:
                scale = rng.uniform(0.5, 1.9)
            rad = _prop_radius(kind, scale)
            gap = 0.35 if kind == "bush" else 0.55
            if not _clear_of(x, y, placed, rad + gap):
                continue
            theta = rng.uniform(-math.pi, math.pi)
            out.append(_prop(kind, made, x, y, scale, theta))
            placed.append((x, y, rad))
            made += 1
        return out

    def _sample_goal(
        spawn_xy: tuple[float, float],
        reserved: Sequence[tuple[float, float, float]],
        hard_obs: Sequence[Obstacle],
    ) -> tuple[float, float, float] | None:
        visited = flood_reachable(spawn_xy, hard_obs, size)
        if visited is None:
            return None
        ox, oy, nx, ny = _nav_dims(size, NAV_CELL_M)
        for _ in range(GOAL_SAMPLES):
            cand = _pick_flat(rng, hm, size, avoid=reserved)
            if cand is None:
                continue
            d = math.hypot(cand[0] - spawn_xy[0], cand[1] - spawn_xy[1])
            if d < min_d or d > max_d:
                continue
            if not point_clear_of_hard(cand[0], cand[1], hard_obs, radius=CLEAR_RADIUS_M):
                continue
            g_i = _cell_index(cand[0], cand[1], ox, oy, nx, ny, NAV_CELL_M)
            if g_i is not None and visited[g_i]:
                return (cand[0], cand[1], rng.uniform(-math.pi, math.pi))
        return None

    for _ in range(SPAWN_RETRIES):
        spawn_xy = _pick_flat(rng, hm, size, avoid=lake_disks) or (0.0, 0.0)
        spawn = (spawn_xy[0], spawn_xy[1], _heading(spawn_xy))
        reserved_spawn: list[tuple[float, float, float]] = [
            (spawn[0], spawn[1], CLEAR_RADIUS_M),
            *lake_disks,
        ]
        n_trees = int(rng.randint(*TREE_COUNT) * cover)
        n_rocks = int(rng.randint(*ROCK_COUNT) * cover)
        n_bushes = int(rng.randint(*BUSH_COUNT) * cover)
        # Forest groves: dense tree clusters around a few high-density centers
        n_grove = int(n_trees * FOREST_GROVE_FRACTION)
        groves: list[tuple[float, float]] = []
        if n_grove > 0:
            n_groves = rng.randint(
                GROVE_COUNT[0], max(GROVE_COUNT[0], min(6, int(GROVE_COUNT[1] * cover)))
            )
            for _ in range(n_groves):
                cx = cy = None  # type: ignore[assignment]
                best_d = -1.0
                for _ in range(12):
                    gx = rng.uniform(-size[0] / 2 + 6.0, size[0] / 2 - 6.0)
                    gy = rng.uniform(-size[1] / 2 + 6.0, size[1] / 2 - 6.0)
                    dens = _density_at(gx, gy, size, density_salt)
                    if dens > best_d:
                        best_d, cx, cy = dens, gx, gy
                if cx is not None:
                    groves.append((cx, cy))
        grove_sigma = span * GROVE_SPAN_FRACTION

        def _place_grove_trees(
            count: int, placed: list[tuple[float, float, float]]
        ) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            if not groves or count <= 0:
                return out
            made = 0
            attempts = 0
            limit = count * 20
            hx = size[0] / 2.0 - 2.0
            hy = size[1] / 2.0 - 2.0
            while made < count and attempts < limit:
                attempts += 1
                gcx, gcy = groves[made % len(groves)]
                x = rng.gauss(gcx, grove_sigma)
                y = rng.gauss(gcy, grove_sigma)
                if abs(x) > hx or abs(y) > hy:
                    continue
                if hm.slope_at(x, y) > 0.38:
                    continue
                scale = rng.uniform(0.75, 1.45)
                rad = _prop_radius("tree", scale)
                # Tighter spacing inside a grove than in the open scatter
                if not _clear_of(x, y, placed, rad + 0.28):
                    continue
                theta = rng.uniform(-math.pi, math.pi)
                out.append(_prop("tree", made, x, y, scale, theta))
                placed.append((x, y, rad))
                made += 1
            return out

        found = False
        for _ in range(LAYOUT_RETRIES):
            placed = list(reserved_spawn)
            hard_props = []
            grove_props = _place_grove_trees(n_grove, placed)
            n_grove_made = len(grove_props)
            for p in grove_props:
                p["id"] = f"tree_g{p['id'][5:]}"
            hard_props.extend(grove_props)
            hard_props.extend(
                _place_kind(
                    "tree",
                    n_trees - n_grove_made,
                    placed,
                    prefer_forest=True,
                    prefer_slope=False,
                )
            )
            hard_props.extend(
                _place_kind("rock", n_rocks, placed, prefer_forest=False, prefer_slope=True)
            )
            hard_obs = obstacles_from_props(hard_props) + lake_obs
            goal = _sample_goal(spawn_xy, reserved_spawn, hard_obs)
            if goal is not None:
                found = True
                break
        if found:
            break

    if goal is None:
        spawn_xy = (spawn[0], spawn[1])
        last_hard = hard_props
        last_obs = (obstacles_from_props(last_hard) if last_hard else []) + lake_obs
        hard_props = []
        reserved_spawn = [(spawn[0], spawn[1], CLEAR_RADIUS_M)]
        n_bushes = rng.randint(*BUSH_COUNT)
        goal = _sample_goal(spawn_xy, reserved_spawn, last_obs) if last_obs else None
        if goal is None:
            goal = _sample_goal(spawn_xy, reserved_spawn, lake_obs)
        if goal is None:
            goal = _fallback_goal_on_ring(spawn, size, min_d, max_d)

    # Lakes stay in the scene even when the prop layout is discarded, so the
    # final spawn/goal must never sit in water. Drop a conflicting lake rather
    # than install an untraversable world.
    if lake_props and (
        not point_clear_of_hard(
            spawn[0], spawn[1], lake_obs, radius=CLEAR_RADIUS_M
        )
        or not point_clear_of_hard(
            goal[0], goal[1], lake_obs, radius=CLEAR_RADIUS_M
        )
    ):
        keep = [
            i
            for i, (lx, ly, lr) in enumerate(lake_disks)
            if math.hypot(spawn[0] - lx, spawn[1] - ly) >= lr + CLEAR_RADIUS_M
            and math.hypot(goal[0] - lx, goal[1] - ly) >= lr + CLEAR_RADIUS_M
        ]
        lake_props = [lake_props[i] for i in keep]
        lake_disks = [lake_disks[i] for i in keep]
        lake_obs = obstacles_from_props(lake_props)
        if last_hard and path_exists(spawn_xy, (goal[0], goal[1]), last_obs, size):
            if point_clear_of_hard(
                goal[0], goal[1], last_obs, radius=CLEAR_RADIUS_M
            ) and point_clear_of_hard(
                spawn[0], spawn[1], last_obs, radius=CLEAR_RADIUS_M
            ):
                hard_props = last_hard

    reserved: list[tuple[float, float, float]] = [
        (spawn[0], spawn[1], CLEAR_RADIUS_M),
        (goal[0], goal[1], CLEAR_RADIUS_M),
        *lake_disks,
    ]
    for p in hard_props:
        pose = p["pose"]
        reserved.append(
            (
                float(pose["x"]),
                float(pose["y"]),
                _prop_radius(str(p["kind"]), float(p.get("scale", 1.0))),
            )
        )
    bush_props = _place_kind(
        "bush", n_bushes, reserved, prefer_forest=False, prefer_slope=False
    )
    props = hard_props + lake_props + bush_props

    tod_key = rng.choice(list(TIME_PRESETS.keys()))
    preset = TIME_PRESETS[tod_key]
    env = EnvironmentState(
        time_of_day=str(preset["time_of_day"]),  # type: ignore[arg-type]
        sun_azimuth=float(preset["sun_azimuth"]),
        sun_elevation=float(preset["sun_elevation"]),
        fog_near=float(preset["fog_near"]),
        fog_far=float(preset["fog_far"]),
    )

    hm_dict = hm.to_dict()
    env_dict = env.to_dict()
    scene = embed_terrain(
        {
            "meta": {"name": f"wilds_{seed}", "size": [size[0], size[1]]},
            "ego_spawn": {
                "x": round(spawn[0], 3),
                "y": round(spawn[1], 3),
                "theta": round(spawn[2], 4),
            },
            "summon_goal": {
                "x": round(goal[0], 3),
                "y": round(goal[1], 3),
                "theta": round(goal[2], 4),
            },
            "roads": [],
            "props": props,
            "npcs": [],
            "pedestrians": [],
        },
        heightmap=hm_dict,
        environment=env_dict,
        seed=seed,
    )

    return GeneratedWorld(
        seed=seed,
        scene=scene,
        heightmap=hm,
        environment=env,
        spawn=spawn,
        goal=goal,
        props=props,
    )


def obstacles_from_props(props: Sequence[dict[str, Any]]) -> list[Obstacle]:
    """Circle obstacles matching scene_loader radii (tests / goal sampling)."""
    out: list[Obstacle] = []
    for p in props:
        kind = str(p.get("kind", "prop"))
        pose = p.get("pose") or {}
        x, y = float(pose.get("x", 0.0)), float(pose.get("y", 0.0))
        scale = float(p.get("scale", 1.0))
        out.append(
            Obstacle(
                type="circle",
                center=(x, y),
                radius=_prop_radius(kind, scale),
                kind=kind,
            )
        )
    return out


def point_clear_of_hard(
    x: float,
    y: float,
    obstacles: Sequence[Obstacle],
    *,
    radius: float = CLEAR_RADIUS_M,
) -> bool:
    for ob in obstacles:
        if ob.is_soft:
            continue
        ox, oy = ob.center
        rad = (
            ob.radius
            if ob.type == "circle"
            else math.hypot(float(ob.size[0]), float(ob.size[1])) * 0.5
        )
        hit_r = rad + radius
        if math.hypot(x - ox, y - oy) < hit_r:
            return False
    return True
