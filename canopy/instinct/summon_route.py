"""Road-network routing for Summon — follow lanes/turns, not a straight cut."""

from __future__ import annotations

import heapq
import math
from typing import Sequence

from canopy.control.pure_pursuit import SPACING_CRAWL_M, SPACING_MAINTAIN_M
from canopy.types import LaneSample, PathDot, Pose

DEFAULT_DOT_COUNT = 10


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _odom_to_ego(pose: Pose, wx: float, wy: float) -> tuple[float, float]:
    dx = wx - pose.x
    dy = wy - pose.y
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return c * dx + s * dy, -s * dx + c * dy


def _nearest_index(lanes: Sequence[LaneSample], x: float, y: float, *, theta: float | None = None) -> int:
    best_i = 0
    best = float("inf")
    for i, sm in enumerate(lanes):
        d = math.hypot(sm.x - x, sm.y - y)
        if theta is not None:
            # Prefer lanes aligned with travel when equidistant-ish
            align = 0.0 if math.cos(_angle_diff(theta, sm.theta)) > 0 else 2.5
            d = d + align
        if d < best:
            best = d
            best_i = i
    return best_i


def build_lane_graph(lanes: Sequence[LaneSample]) -> list[list[tuple[int, float]]]:
    """Directed graph: forward along roads + turns at nearby heading changes."""
    n = len(lanes)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, a in enumerate(lanes):
        ca, sa = math.cos(a.theta), math.sin(a.theta)
        for j, b in enumerate(lanes):
            if i == j:
                continue
            dx = b.x - a.x
            dy = b.y - a.y
            dist = math.hypot(dx, dy)
            if dist < 0.2 or dist > 5.5:
                continue
            ex = ca * dx + sa * dy
            ey = -sa * dx + ca * dy
            dth = abs(_angle_diff(b.theta, a.theta))
            # Same-direction forward (stay in lane / road)
            if ex > 0.12 and abs(ey) < 2.4 and dth < 0.75:
                adj[i].append((j, dist))
            # Turn: nearby and meaningful heading change (intersection / corner)
            elif dist < 3.8 and 0.45 < dth < 2.6 and ex > -0.8:
                adj[i].append((j, dist * 1.2))
    return adj


# The lane list is rebuilt only on scene swaps, so the O(n²) graph can be
# cached per list identity (holding the ref keeps `id` unambiguous).
_GRAPH_CACHE: list[tuple[Sequence[LaneSample], list[list[tuple[int, float]]]]] = []


def _cached_lane_graph(lanes: Sequence[LaneSample]) -> list[list[tuple[int, float]]]:
    if _GRAPH_CACHE and _GRAPH_CACHE[0][0] is lanes:
        return _GRAPH_CACHE[0][1]
    adj = build_lane_graph(lanes)
    _GRAPH_CACHE[:] = [(lanes, adj)]
    return adj


def astar_route(
    lanes: Sequence[LaneSample],
    start_i: int,
    goal_i: int,
    adj: list[list[tuple[int, float]]],
) -> list[int] | None:
    if start_i == goal_i:
        return [start_i]
    goal = lanes[goal_i]

    def h(i: int) -> float:
        sm = lanes[i]
        return math.hypot(sm.x - goal.x, sm.y - goal.y)

    open_h: list[tuple[float, int]] = [(h(start_i), start_i)]
    came: dict[int, int] = {}
    gscore = {start_i: 0.0}
    closed: set[int] = set()

    while open_h:
        _, cur = heapq.heappop(open_h)
        if cur in closed:
            continue
        if cur == goal_i:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            path.reverse()
            return path
        closed.add(cur)
        for nxt, cost in adj[cur]:
            ng = gscore[cur] + cost
            if ng < gscore.get(nxt, float("inf")):
                gscore[nxt] = ng
                came[nxt] = cur
                heapq.heappush(open_h, (ng + h(nxt), nxt))
    return None


def _resample_world_polyline(
    pose: Pose,
    world_pts: Sequence[tuple[float, float]],
    *,
    spacing: float,
    n: int,
) -> list[PathDot]:
    """Take world waypoints, keep those ahead / on route, emit ego-frame dots."""
    if not world_pts:
        return []
    # Convert to ego; drop only clearly-behind points so the route's intent
    # (e.g. a tight hook back) survives instead of being clipped to +x. A
    # waypoint ~<1.5 m behind ego is just "past the route start" — clamp it.
    ego: list[tuple[float, float]] = []
    for wx, wy in world_pts:
        ex, ey = _odom_to_ego(pose, wx, wy)
        if ex > -1.5:
            ego.append((max(ex, 0.05) if ex < 0.05 else ex, ey))
    if len(ego) < 2:
        # Aim at first useful world point
        wx, wy = world_pts[min(1, len(world_pts) - 1)]
        ex, ey = _odom_to_ego(pose, wx, wy)
        dist = math.hypot(ex, ey) or 1.0
        return [
            PathDot(x=(ex / dist) * spacing * (i + 1), y=(ey / dist) * spacing * (i + 1), t=0.1 * (i + 1))
            for i in range(n)
        ]

    # Deduplicate
    cleaned: list[tuple[float, float]] = [ego[0]]
    for p in ego[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.08:
            cleaned.append(p)

    path: list[PathDot] = []
    seg_i = 0
    cursor = cleaned[0]
    dist_along = 0.0
    target_s = spacing
    while len(path) < n and seg_i < len(cleaned) - 1:
        nxt = cleaned[seg_i + 1]
        seg_len = math.hypot(nxt[0] - cursor[0], nxt[1] - cursor[1])
        if seg_len < 1e-9:
            seg_i += 1
            cursor = nxt
            continue
        remain = target_s - dist_along
        if seg_len >= remain:
            t = remain / seg_len
            px = cursor[0] + t * (nxt[0] - cursor[0])
            py = cursor[1] + t * (nxt[1] - cursor[1])
            path.append(PathDot(x=px, y=py, t=0.1 * (len(path) + 1)))
            cursor = (px, py)
            dist_along = 0.0
            target_s = spacing
        else:
            dist_along += seg_len
            cursor = nxt
            seg_i += 1

    # Pad along the remaining polyline direction rather than blindly +x
    while len(path) < n:
        last = path[-1] if path else PathDot(x=0.0, y=0.0)
        if len(path) >= 2:
            dx = path[-1].x - path[-2].x
            dy = path[-1].y - path[-2].y
        else:
            nxt = cleaned[min(seg_i + 1, len(cleaned) - 1)]
            dx = nxt[0] - last.x
            dy = nxt[1] - last.y
        mag = math.hypot(dx, dy)
        if mag < 1e-6:
            dx, dy, mag = 1.0, 0.0, 1.0
        path.append(
            PathDot(
                x=last.x + spacing * dx / mag,
                y=last.y + spacing * dy / mag,
                t=0.1 * (len(path) + 1),
            )
        )
    return path


def world_polyline_to_dots(
    pose: Pose,
    world_pts: Sequence[tuple[float, float]],
    *,
    spacing: float = SPACING_MAINTAIN_M,
    n: int = DEFAULT_DOT_COUNT,
) -> list[PathDot]:
    """Resample a world-frame polyline into short-horizon ego path dots."""
    return _resample_world_polyline(pose, world_pts, spacing=spacing, n=n)


def summon_route_path(
    pose: Pose,
    goal: Pose,
    lanes: Sequence[LaneSample],
    *,
    spacing: float = SPACING_MAINTAIN_M,
    n: int = DEFAULT_DOT_COUNT,
) -> list[PathDot] | None:
    """Plan along the lane graph from ego to goal; return short-horizon ego dots.

    Returns None if lanes are missing or no route exists (caller should not
    fall back to a straight cut through the world).
    """
    if len(lanes) < 2:
        return None

    start_i = _nearest_index(lanes, pose.x, pose.y, theta=pose.theta)
    # A ~zero goal theta is "no heading given", not "face east"
    goal_theta = goal.theta if abs(goal.theta) > 1e-3 else None
    goal_i = _nearest_index(lanes, goal.x, goal.y, theta=goal_theta)
    adj = _cached_lane_graph(lanes)
    indices = astar_route(lanes, start_i, goal_i, adj)
    if not indices:
        return None

    world_pts = [(lanes[i].x, lanes[i].y) for i in indices]
    # Append exact goal so final approach isn't stuck on last lane sample
    if math.hypot(goal.x - world_pts[-1][0], goal.y - world_pts[-1][1]) > 0.4:
        world_pts.append((goal.x, goal.y))

    # Start the route at the first vertex we're already near — the earliest
    # match, not the global closest, so we never skip past required turns.
    best_k = 0
    best_d = float("inf")
    for k, (wx, wy) in enumerate(world_pts):
        d = math.hypot(wx - pose.x, wy - pose.y)
        if d <= 3.0:
            best_k = k
            break
        if d < best_d:
            best_d = d
            best_k = k
    world_pts = world_pts[best_k:]
    if len(world_pts) < 2:
        world_pts = [(pose.x, pose.y), (goal.x, goal.y)]

    # Route genuinely starts well behind ego: emit unclamped aim dots at the
    # first waypoint so the caller can see the backward intent and U-turn
    # instead of resampling a hook into a forward skid. Same -1.5 m gate the
    # resampler uses, so a vertex we'd drop never silently becomes +x.
    ex0, ey0 = _odom_to_ego(pose, world_pts[0][0], world_pts[0][1])
    if ex0 < -1.5:
        dist0 = math.hypot(ex0, ey0)
        if dist0 > 1e-3:
            return [
                PathDot(
                    x=ex0 / dist0 * SPACING_CRAWL_M * (i + 1),
                    y=ey0 / dist0 * SPACING_CRAWL_M * (i + 1),
                    t=0.1 * (i + 1),
                )
                for i in range(n)
            ]

    path = _resample_world_polyline(pose, world_pts, spacing=spacing, n=n)
    return path if path else None


def aim_at_goal_path(pose: Pose, goal: Pose, n: int = 5) -> list[PathDot]:
    """Aim dots straight at the goal in ego frame at crawl spacing.

    Off-road summon fallback — there is no lane graph to follow, so the
    shortest path to the marker is also the sane one."""
    ex, ey = _odom_to_ego(pose, goal.x, goal.y)
    dist = math.hypot(ex, ey)
    if dist < 1e-3:
        return [PathDot(x=SPACING_CRAWL_M * (i + 1), y=0.0, t=0.1 * (i + 1)) for i in range(n)]
    ux, uy = ex / dist, ey / dist
    sp = SPACING_CRAWL_M
    return [PathDot(x=ux * sp * (i + 1), y=uy * sp * (i + 1), t=0.1 * (i + 1)) for i in range(n)]
