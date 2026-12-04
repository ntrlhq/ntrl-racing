"""Forward-facing lidar — ranges for Canopy, not an image for Instinct."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from canopy.types import Obstacle, Pose

MAX_RANGE_M = 12.0
MAST_M = 0.45
FOV_RAD = math.radians(110.0)
N_AZ = 48
N_EL = 5
EL_MIN = math.radians(-18.0)
EL_MAX = math.radians(4.0)
AHEAD_HALF = math.radians(18.0)
GROUND_STEP_M = 0.32
MIN_HIT_M = 0.12


@dataclass(frozen=True)
class ForwardLidarScan:
    hard_ahead: float
    hard_left: float
    hard_right: float
    soft_ahead: float | None
    soft_left: float | None
    soft_right: float | None


def _obstacle_height(ob: Obstacle) -> float:
    k = ob.kind
    r = float(ob.radius) if ob.radius else 0.4
    if k == "tree":
        return max(1.8, 2.5 * (r / 0.7))
    if k == "bush":
        return max(0.35, 0.55 * (r / 0.35))
    if k == "rock":
        return max(0.22, 0.45 * (r / 0.4))
    if k == "pedestrian":
        return 1.7
    if k == "npc":
        return 1.4
    if k == "building_box":
        return 3.0
    if k == "barrier":
        return 0.7
    if k == "barrel":
        return 0.8
    if k == "cone":
        return 0.55
    return max(0.4, r * 1.2)


def _obstacle_radius(ob: Obstacle) -> float:
    if ob.type == "box":
        return 0.5 * max(float(ob.size[0]), float(ob.size[1]), 0.2)
    return max(float(ob.radius), 0.05)


def _height_at(grid: tuple[np.ndarray, tuple[float, float], float] | None, x: float, y: float) -> float:
    if grid is None:
        return 0.0
    samples, origin, cell = grid
    ny, nx = samples.shape
    u = (x - origin[0]) / cell
    v = (y - origin[1]) / cell
    i0 = int(math.floor(u))
    j0 = int(math.floor(v))
    fu, fv = u - i0, v - j0

    def sample(i: int, j: int) -> float:
        ii = 0 if i < 0 else (nx - 1 if i >= nx else i)
        jj = 0 if j < 0 else (ny - 1 if j >= ny else j)
        return float(samples[jj, ii])

    h00 = sample(i0, j0)
    h10 = sample(i0 + 1, j0)
    h01 = sample(i0, j0 + 1)
    h11 = sample(i0 + 1, j0 + 1)
    return (h00 * (1.0 - fu) + h10 * fu) * (1.0 - fv) + (h01 * (1.0 - fu) + h11 * fu) * fv


def _prep_heightmap(heightmap: dict[str, Any] | None) -> tuple[np.ndarray, tuple[float, float], float] | None:
    if not heightmap:
        return None
    nx = int(heightmap.get("nx") or 0)
    ny = int(heightmap.get("ny") or 0)
    samples = heightmap.get("samples")
    cell = float(heightmap.get("cell_size") or 0.0)
    origin = heightmap.get("origin") or (0.0, 0.0)
    if nx < 2 or ny < 2 or cell <= 0 or samples is None:
        return None
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size != nx * ny:
        return None
    arr = arr.reshape(ny, nx)
    return arr, (float(origin[0]), float(origin[1])), cell


def _ray_circle_xy(ox: float, oy: float, dx: float, dy: float, cx: float, cy: float, r: float) -> float | None:
    fx, fy = ox - cx, oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * c
    if disc < 0.0:
        return None
    sdisc = math.sqrt(disc)
    t0 = (-b - sdisc) * 0.5
    t1 = (-b + sdisc) * 0.5
    if t0 > MIN_HIT_M:
        return t0
    if t1 > MIN_HIT_M:
        return t1
    return None


def _bin_az(az: float) -> str:
    if az > AHEAD_HALF:
        return "left"
    if az < -AHEAD_HALF:
        return "right"
    return "ahead"


def scan_forward(
    pose: Pose,
    obstacles: list[Obstacle],
    *,
    heightmap: dict[str, Any] | None = None,
    max_range: float = MAX_RANGE_M,
) -> ForwardLidarScan:
    """Cheap forward unit: first-return ranges in ahead / left / right bins.

    Ground hits are ignored. Soft props (bush, cone, …) stay off the hard bins.
    """
    grid = _prep_heightmap(heightmap)
    z0 = _height_at(grid, pose.x, pose.y) + MAST_M
    ox, oy, yaw0 = pose.x, pose.y, pose.theta
    nearby: list[tuple[float, float, float, float, float, bool]] = []
    max_d = max_range + 2.0
    for ob in obstacles:
        cx, cy = ob.center
        rad = _obstacle_radius(ob)
        # Cull by outer edge, not center — a big box near ego must not drop
        if abs(cx - ox) > max_d + rad or abs(cy - oy) > max_d + rad:
            continue
        gz = _height_at(grid, cx, cy)
        nearby.append((cx, cy, rad, gz, gz + _obstacle_height(ob), ob.is_soft))

    hard = {"ahead": max_range, "left": max_range, "right": max_range}
    soft = {"ahead": max_range, "left": max_range, "right": max_range}
    half = 0.5 * FOV_RAD

    for ia in range(N_AZ):
        az = -half + (ia / max(N_AZ - 1, 1)) * FOV_RAD
        yaw = yaw0 + az
        c, s = math.cos(yaw), math.sin(yaw)
        bin_name = _bin_az(az)
        for ie in range(N_EL):
            t = ie / max(N_EL - 1, 1)
            el = EL_MIN + t * (EL_MAX - EL_MIN)
            cel, sel = math.cos(el), math.sin(el)
            hit_r = max_range
            hit_soft: bool | None = None

            for cx, cy, rad, gz, z_top, is_soft in nearby:
                t_xy = _ray_circle_xy(ox, oy, c, s, cx, cy, rad)
                if t_xy is None:
                    continue
                r3 = t_xy / cel
                if r3 < MIN_HIT_M or r3 >= hit_r:
                    continue
                wz = z0 + r3 * sel
                if wz < gz - 0.05 or wz > z_top + 0.05:
                    continue
                hit_r = r3
                hit_soft = is_soft

            if grid is not None:
                r = GROUND_STEP_M
                while r < hit_r:
                    wx = ox + r * cel * c
                    wy = oy + r * cel * s
                    wz = z0 + r * sel
                    if wz <= _height_at(grid, wx, wy) + 0.04:
                        hit_r = r
                        hit_soft = None
                        break
                    r += GROUND_STEP_M

            if hit_soft is None:
                continue
            if hit_soft:
                soft[bin_name] = min(soft[bin_name], hit_r)
            else:
                hard[bin_name] = min(hard[bin_name], hit_r)

    def none_if_clear(v: float) -> float | None:
        return None if v >= max_range - 1e-6 else v

    return ForwardLidarScan(
        hard_ahead=hard["ahead"],
        hard_left=hard["left"],
        hard_right=hard["right"],
        soft_ahead=none_if_clear(soft["ahead"]),
        soft_left=none_if_clear(soft["left"]),
        soft_right=none_if_clear(soft["right"]),
    )
