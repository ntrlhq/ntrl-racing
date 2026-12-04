"""Forward lane U-turn — Instinct skill for wrong-way / behind-goal / dead-end.

Produces ego-frame path dots so Hybrid/rules can demo the maneuver for BC.
Prefers a forward arc into the opposite carriageway over reverse recovery.
"""

from __future__ import annotations

import math
from typing import Sequence

from canopy.control.pure_pursuit import SPACING_CRAWL_M
from canopy.types import LaneSample, PathDot, Pose

DEFAULT_DOT_COUNT = 10
DEFAULT_RADIUS_M = 3.5
# Search radius for opposite-carriageway samples (shared by detection + path)
OPPOSITE_LANE_RADIUS_M = 12.0


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _odom_to_ego(pose: Pose, wx: float, wy: float) -> tuple[float, float]:
    dx = wx - pose.x
    dy = wy - pose.y
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return c * dx + s * dy, -s * dx + c * dy


def _heading_opposed(ego_theta: float, lane_theta: float, *, cos_max: float = -0.5) -> bool:
    """True when lane travel is roughly opposite ego (~>120° apart)."""
    return math.cos(_angle_diff(ego_theta, lane_theta)) <= cos_max


def opposite_lane_samples(
    lanes: Sequence[LaneSample],
    pose: Pose,
    *,
    radius_m: float = OPPOSITE_LANE_RADIUS_M,
) -> list[LaneSample]:
    """Oncoming / opposite-direction lane samples near ego."""
    out: list[LaneSample] = []
    for sm in lanes:
        if math.hypot(sm.x - pose.x, sm.y - pose.y) > radius_m:
            continue
        if _heading_opposed(pose.theta, sm.theta):
            out.append(sm)
    return out


def can_forward_uturn(
    pose: Pose,
    lanes: Sequence[LaneSample],
    *,
    radius_m: float = OPPOSITE_LANE_RADIUS_M,
) -> bool:
    """True when lane samples exist to land on after a π yaw (legal or opposite)."""
    return len(opposite_lane_samples(lanes, pose, radius_m=radius_m)) >= 1


def goal_needs_uturn(pose: Pose, goal: Pose, *, behind_m: float = 3.0) -> bool:
    """Goal is clearly behind ego — continuing forward won't help."""
    ex, ey = _odom_to_ego(pose, goal.x, goal.y)
    if ex >= -behind_m:
        return False
    # Mostly behind, not a sharp lateral-only target
    return abs(ex) >= abs(ey) * 0.55


def uturn_path(
    pose: Pose,
    lanes: Sequence[LaneSample],
    *,
    n: int = DEFAULT_DOT_COUNT,
    radius: float = DEFAULT_RADIUS_M,
) -> list[PathDot] | None:
    """Forward U-turn arc (ego-frame dots) into the opposite lane.

    Returns None if no opposite lane — caller should reverse or stay put.
    """
    opposite = opposite_lane_samples(lanes, pose)
    if not opposite:
        return None

    target = min(opposite, key=lambda sm: math.hypot(sm.x - pose.x, sm.y - pose.y))
    _, ey = _odom_to_ego(pose, target.x, target.y)
    # +y = left in ego; prefer turning toward the opposite lane
    side = 1.0 if ey >= 0.0 else -1.0
    if abs(ey) < 0.35:
        # Ambiguous lateral — prefer left (keep-right recovery into oncoming-left)
        side = 1.0

    # Land the arc on the opposite lane: 2·r is the lateral throw, so a
    # fixed radius overshoots a close carriageway and undershoots a far one.
    r = min(float(radius), max(2.2, abs(ey) / 2.0))
    path: list[PathDot] = []
    # Sample the π arc; leave a little cruise on the new heading
    n_arc = max(6, n - 2)
    for i in range(1, n_arc + 1):
        a = (math.pi * i) / n_arc
        ex = r * math.sin(a)
        ey_arc = side * r * (1.0 - math.cos(a))
        path.append(PathDot(x=ex, y=ey_arc, t=0.1 * i))

    # Extend a few crawl dots along the completed U heading (ego +side*π ≈ reverse)
    # After π yaw, forward in new heading is -x in the original ego frame if we
    # kept sampling the arc end — instead append short forward in post-turn ego:
    # at a=π: ex=0, ey=2r*side. Continue along post-turn +x ≈ original -x direction
    # by walking toward nearest opposite sample in ego frame.
    land_x, land_y = path[-1].x, path[-1].y
    tx, ty = _odom_to_ego(pose, target.x, target.y)
    # Direction from arc end toward opposite lane target
    dx, dy = tx - land_x, ty - land_y
    dist = math.hypot(dx, dy)
    if dist > 0.2:
        ux, uy = dx / dist, dy / dist
        for j in range(1, max(2, n - len(path)) + 1):
            path.append(
                PathDot(
                    x=land_x + ux * SPACING_CRAWL_M * j * 2.0,
                    y=land_y + uy * SPACING_CRAWL_M * j * 2.0,
                    t=0.1 * (n_arc + j),
                )
            )
    # Keep short-horizon length for pure pursuit
    if len(path) > n:
        path = path[:n]
    if len(path) < 5:
        return None
    return path
