"""Top-down ego-centric camera renderer shared across training, eval, and multi-UGV sim.

Produces an RGB image oriented up-track (ego at bottom-center looking toward row 0,
ego-left toward col 0, ego-right toward col W-1) using the exact same geometry and
palette as ``web/app.js`` ``sendEgoFrame``.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from canopy.types import Obstacle, Pose

# Camera field of view (meters across the square frame):
# 16 m tall (13.1 m ahead of ego, 2.9 m behind) × 16 m wide (±8 m left/right).
CAM_SPAN_M = 16.0
EGO_V_FRAC = 0.82

# Palette shared with web/app.js
COL_GRASS = (16, 26, 18)
COL_TRACK = (58, 65, 80)
COL_CURB = (100, 110, 128)
COL_CONE = (255, 122, 26)
COL_BARRIER = (210, 60, 60)
COL_TREE = (44, 92, 56)
COL_ROCK = (118, 122, 130)
COL_NPC = (56, 189, 248)
COL_EGO = (255, 210, 63)


def _ego_to_px(
    fwd: float,
    left: float,
    *,
    u0: float,
    v0: float,
    px_per_m: float,
) -> tuple[float, float]:
    """Map ego-frame (+fwd ahead, +left left) to image pixel (u right, v down)."""
    return u0 - left * px_per_m, v0 - fwd * px_per_m


def render_ego_camera(
    pose: Pose,
    *,
    centerline: Sequence[Sequence[float]] | None = None,
    half_width: float = 3.2,
    obstacles: Sequence[Obstacle] = (),
    other_ugvs: Sequence[Pose] = (),
    size: int = 64,
) -> np.ndarray:
    """Render an HxWx3 uint8 RGB ego-centric top-down camera frame."""
    img = Image.new("RGB", (size, size), COL_GRASS)
    draw = ImageDraw.Draw(img)

    px_per_m = size / CAM_SPAN_M
    u0 = size * 0.5
    v0 = size * EGO_V_FRAC
    c = math.cos(pose.theta)
    s = math.sin(pose.theta)
    ex, ey = float(pose.x), float(pose.y)

    def w2p(wx: float, wy: float) -> tuple[float, float]:
        dx = wx - ex
        dy = wy - ey
        fwd = c * dx + s * dy
        left = -s * dx + c * dy
        return u0 - left * px_per_m, v0 - fwd * px_per_m

    # 1. Asphalt track ribbon (polygon strip along closed centerline)
    if centerline and len(centerline) >= 3:
        n = len(centerline)
        pts = [(float(p[0]), float(p[1])) for p in centerline]
        outer: list[tuple[float, float]] = []
        inner: list[tuple[float, float]] = []
        hw = float(half_width)
        for i in range(n):
            x0, y0 = pts[(i - 1) % n]
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            tx = x2 - x0
            ty = y2 - y0
            mag = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / mag, tx / mag
            outer.append(w2p(x1 + hw * nx, y1 + hw * ny))
            inner.append(w2p(x1 - hw * nx, y1 - hw * ny))
        # Draw each quad segment (handles self-crossing figure-8 cleanly!)
        for i in range(n):
            j = (i + 1) % n
            # Cull segments completely outside the camera viewport
            quad = (outer[i], outer[j], inner[j], inner[i])
            xs = (quad[0][0], quad[1][0], quad[2][0], quad[3][0])
            ys = (quad[0][1], quad[1][1], quad[2][1], quad[3][1])
            if max(xs) < -4 or min(xs) > size + 4 or max(ys) < -4 or min(ys) > size + 4:
                continue
            draw.polygon(quad, fill=COL_TRACK)
            draw.line((outer[i], outer[j]), fill=COL_CURB, width=1)
            draw.line((inner[i], inner[j]), fill=COL_CURB, width=1)

    # 2. World obstacles (cones, barriers, trees, rocks, NPCs)
    cull_r2 = (CAM_SPAN_M * 1.1) ** 2
    for ob in obstacles:
        cx, cy = float(ob.center[0]), float(ob.center[1])
        dx, dy = cx - ex, cy - ey
        if dx * dx + dy * dy > cull_r2:
            continue
        u, v = w2p(cx, cy)
        if u < -8 or u > size + 8 or v < -8 or v > size + 8:
            continue
        kind = str(ob.kind or "rock")
        if kind == "cone":
            r = max(1.2, float(ob.radius or 0.25) * px_per_m)
            draw.ellipse((u - r, v - r, u + r, v + r), fill=COL_CONE)
        elif kind == "barrier" or ob.type == "box":
            col = COL_BARRIER if kind == "barrier" else (COL_NPC if kind == "npc" else COL_ROCK)
            hx = max(0.2, float(ob.size[0]) * 0.5) if ob.type == "box" else max(0.3, float(ob.radius))
            hy = max(0.15, float(ob.size[1]) * 0.5) if ob.type == "box" else max(0.3, float(ob.radius))
            oth = float(getattr(ob, "theta", 0.0) or 0.0)
            oc, os = math.cos(oth), math.sin(oth)
            corners = [
                w2p(cx + oc * sx - os * sy, cy + os * sx + oc * sy)
                for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
            ]
            draw.polygon(corners, fill=col)
        elif kind in ("tree", "bush"):
            r = max(1.5, float(ob.radius or 0.6) * px_per_m)
            draw.ellipse((u - r, v - r, u + r, v + r), fill=COL_TREE)
        elif kind in ("npc", "pedestrian"):
            r = max(1.5, float(ob.radius or 0.4) * px_per_m)
            draw.ellipse((u - r, v - r, u + r, v + r), fill=COL_NPC)
        else:
            r = max(1.5, float(ob.radius or 0.4) * px_per_m)
            draw.ellipse((u - r, v - r, u + r, v + r), fill=COL_ROCK)

    # 3. Other UGVs in multi-UGV races
    for op in other_ugvs:
        dx, dy = float(op.x) - ex, float(op.y) - ey
        if dx * dx + dy * dy > cull_r2:
            continue
        oc, os = math.cos(op.theta), math.sin(op.theta)
        hx, hy = 0.55, 0.34
        corners = [
            w2p(op.x + oc * sx - os * sy, op.y + os * sx + oc * sy)
            for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        ]
        draw.polygon(corners, fill=COL_NPC)

    # 4. Ego rover marker at (u0, v0) pointing up (-v)
    ehx = max(1.5, 0.32 * px_per_m)
    ehy = max(2.2, 0.50 * px_per_m)
    draw.rectangle((u0 - ehx, v0 - ehy, u0 + ehx, v0 + ehy), fill=COL_EGO)

    return np.asarray(img, dtype=np.uint8)


def compute_racing_line(
    centerline: Sequence[Sequence[float]],
    *,
    max_offset_m: float = 1.45,
    iterations: int = 250,
) -> list[tuple[float, float]]:
    """Minimum-curvature out-in-out racing line bounded inside the track corridor.

    Minimizes discrete squared curvature ``sum ||p_{i+1} - 2 p_i + p_{i-1}||^2``
    with lateral offsets constrained to ``[-max_offset_m, +max_offset_m]``:
    widens on corner entry, clips the inside apex, tracks out on exit, and
    straightens S-bends / slaloms while staying strictly inside the curb cones.
    """
    n = len(centerline)
    if n < 5:
        return [(float(p[0]), float(p[1])) for p in centerline]

    cx = np.array([float(p[0]) for p in centerline], dtype=np.float64)
    cy = np.array([float(p[1]) for p in centerline], dtype=np.float64)

    # Unit left normal at each sample
    tx = np.roll(cx, -1) - np.roll(cx, 1)
    ty = np.roll(cy, -1) - np.roll(cy, 1)
    mag = np.hypot(tx, ty)
    mag = np.where(mag < 1e-6, 1.0, mag)
    nx = -ty / mag
    ny = tx / mag

    # Gradient descent on E = 0.5 * sum ||d2x||^2 + ||d2y||^2 (plus tiny length term)
    # where d2p_i = p_{i+1} - 2 p_i + p_{i-1} and dE/dp_i = d2p_{i-1} - 2 d2p_i + d2p_{i+1}.
    alpha = np.zeros(n, dtype=np.float64)
    step = 0.05
    for _ in range(iterations):
        px = cx + alpha * nx
        py = cy + alpha * ny
        # Multi-scale curvature (stride 1 + stride 3) so both tight chicanes and
        # sweeping oval/kidney turns carve full out-in-out apexes
        grad_x = np.zeros(n, dtype=np.float64)
        grad_y = np.zeros(n, dtype=np.float64)
        for k_stride, w in ((1, 1.0), (3, 0.35)):
            d2x = np.roll(px, -k_stride) - 2.0 * px + np.roll(px, k_stride)
            d2y = np.roll(py, -k_stride) - 2.0 * py + np.roll(py, k_stride)
            grad_x += w * (np.roll(d2x, k_stride) - 2.0 * d2x + np.roll(d2x, -k_stride) - 0.015 * d2x)
            grad_y += w * (np.roll(d2y, k_stride) - 2.0 * d2y + np.roll(d2y, -k_stride) - 0.015 * d2y)
        grad_a = grad_x * nx + grad_y * ny
        alpha = np.clip(alpha - step * grad_a, -max_offset_m, max_offset_m)

    rx = cx + alpha * nx
    ry = cy + alpha * ny
    return [(float(rx[i]), float(ry[i])) for i in range(n)]
