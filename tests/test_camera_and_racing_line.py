"""Tests for the ego-centric top-down camera renderer and minimum-curvature racing line."""

from __future__ import annotations

import math

import numpy as np

from canopy.sense.camera import (
    COL_CONE,
    COL_EGO,
    COL_NPC,
    COL_TRACK,
    EGO_V_FRAC,
    compute_racing_line,
    render_ego_camera,
)
from canopy.types import Pose
from sim.trackgen import generate_track_doc
from sim.world import Obstacle


def test_camera_forward_and_left_sign_conventions() -> None:
    """Verify +fwd renders UP (v < v0) and +left renders LEFT (u < u0)."""
    pose = Pose(x=10.0, y=10.0, theta=0.0)
    # Cone 4 m straight ahead, rival 3 m to the left (+y at theta=0)
    cone = Obstacle(type="circle", center=(14.0, 10.0), radius=0.35, kind="cone")
    rival = Pose(x=10.0, y=13.0, theta=0.0)
    img = render_ego_camera(pose, obstacles=[cone], other_ugvs=[rival], size=64)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8

    u0, v0 = 32, int(round(64 * EGO_V_FRAC))
    # Ego gold pixel at (u0, v0)
    assert tuple(int(c) for c in img[v0, u0]) == COL_EGO

    # Cone pixels should lie above v0 (v < v0) and centered horizontally (~u0)
    cone_mask = np.all(img == np.array(COL_CONE, dtype=np.uint8), axis=-1)
    assert cone_mask.any(), "expected cone pixels in forward camera"
    vs, us = np.where(cone_mask)
    assert float(vs.mean()) < v0 - 10.0
    assert abs(float(us.mean()) - u0) < 3.0

    # Rival (+left) pixels should lie left of u0 (u < u0)
    rival_mask = np.all(img == np.array(COL_NPC, dtype=np.uint8), axis=-1)
    assert rival_mask.any(), "expected rival UGV pixels in camera"
    rvs, rus = np.where(rival_mask)
    assert float(rus.mean()) < u0 - 8.0
    assert abs(float(rvs.mean()) - v0) < 4.0


def test_camera_mirror_symmetry() -> None:
    """Mirroring an obstacle left <-> right horizontally flips the rendered image."""
    pose = Pose(x=0.0, y=0.0, theta=0.4)
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    # Place obstacle at (fwd=+5, left=+2) vs (fwd=+5, left=-2)
    ob_l = Obstacle(type="circle", center=(5 * c - 2 * s, 5 * s + 2 * c), radius=0.4, kind="cone")
    ob_r = Obstacle(type="circle", center=(5 * c + 2 * s, 5 * s - 2 * c), radius=0.4, kind="cone")
    img_l = render_ego_camera(pose, obstacles=[ob_l], size=64)
    img_r = render_ego_camera(pose, obstacles=[ob_r], size=64)
    ml = np.all(img_l == np.array(COL_CONE, dtype=np.uint8), axis=-1)
    mr = np.all(img_r == np.array(COL_CONE, dtype=np.uint8), axis=-1)
    assert ml.any() and mr.any()
    _, ul = np.where(ml)
    _, ur = np.where(mr)
    assert abs((ul.mean() + ur.mean()) - 63.0) < 2.0


def test_camera_renders_asphalt_track_ribbon() -> None:
    doc = generate_track_doc(11, "oval")
    pts = [tuple(p) for p in doc["lap"]["centerline"]]
    p0, p1 = pts[0], pts[1]
    pose = Pose(p0[0], p0[1], math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    img = render_ego_camera(pose, centerline=pts, half_width=3.2, size=64)
    asphalt = np.all(img == np.array(COL_TRACK, dtype=np.uint8), axis=-1)
    frac = float(asphalt.mean())
    assert 0.15 < frac < 0.75, f"unexpected asphalt coverage: {frac:.3f}"


def test_compute_racing_line_reduces_slalom_curvature_and_stays_in_corridor() -> None:
    doc = generate_track_doc(13, "slalom")
    pts = [tuple(p) for p in doc["lap"]["centerline"]]
    rline = compute_racing_line(pts, max_offset_m=1.2)
    assert len(rline) == len(pts)

    def max_curv(poly: list[tuple[float, float]]) -> float:
        n = len(poly)
        mc = 0.0
        for i in range(n):
            ax, ay = poly[(i - 1) % n]
            bx, by = poly[i]
            cx, cy = poly[(i + 1) % n]
            t1 = math.atan2(by - ay, bx - ax)
            t2 = math.atan2(cy - by, cx - bx)
            dth = (t2 - t1 + math.pi) % (2.0 * math.pi) - math.pi
            ds = 0.5 * (math.hypot(bx - ax, by - ay) + math.hypot(cx - bx, cy - by))
            mc = max(mc, abs(dth) / max(ds, 1e-3))
        return mc

    # Curvature must drop significantly while every vertex stays within max_offset_m
    assert max_curv(rline) < 0.75 * max_curv(pts)
    offsets = [math.hypot(rx - cx, ry - cy) for (rx, ry), (cx, cy) in zip(rline, pts)]
    assert max(offsets) <= 1.21
    assert max(offsets) >= 0.5, "racing line should actively carve apexes"
