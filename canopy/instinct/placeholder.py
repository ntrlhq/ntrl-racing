"""PlaceholderInstinct — lane follow, obstacle bypass, auto-reverse.

Path-dot spacing encodes speed: farther apart = faster, closer = slower.
"""

from __future__ import annotations

import math
from typing import Sequence

from canopy.control.pure_pursuit import (
    SPACING_ACCEL_M,
    SPACING_CRAWL_M,
    SPACING_MAINTAIN_M,
)
from canopy.types import (
    DriveAction,
    DriveIntent,
    InstinctInput,
    InstinctOutput,
    LaneSample,
    PathDot,
    Pose,
    RoamMission,
    SummonMission,
)
from canopy.instinct.summon_route import aim_at_goal_path, summon_route_path
from canopy.instinct.uturn import (
    can_forward_uturn,
    goal_needs_uturn,
    uturn_path,
)

OBSTACLE_STOP_RANGE_M = 1.5
OBSTACLE_REVERSE_RANGE_M = 0.7
SOFT_NOTICE_RANGE_M = 3.0  # Instinct steers around soft markers inside this
FLANK_CLEAR_M = 2.0
DEFAULT_DOT_COUNT = 10
# InstinctOutput contract: 5–15 dots, even when holding still
MIN_DOT_COUNT = 5
BYPASS_LATERAL_M = 1.6
AUTO_REVERSE_TICKS = 35

DOT_SPACING_M = SPACING_MAINTAIN_M
# Heading alignment: |Δθ| ≤ 90° counts as same travel direction
_ALIGN_COS = 0.0  # cos(90°)


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _heading_aligned(pose_theta: float, sample_theta: float) -> bool:
    return math.cos(_angle_diff(pose_theta, sample_theta)) > _ALIGN_COS


def _nearest_lane(lanes: Sequence[LaneSample], pose: Pose) -> LaneSample | None:
    if not lanes:
        return None
    return min(lanes, key=lambda sm: math.hypot(sm.x - pose.x, sm.y - pose.y))


def _is_wrong_way(
    pose: Pose,
    lanes: Sequence[LaneSample],
    *,
    radius_m: float = 5.0,
    nearest_band_m: float = 2.0,
) -> bool:
    """True when the nearest road ribbon opposes ego heading.

    Search out to ``radius_m``, but only judge samples on the nearest ribbon
    (within ``nearest_band_m`` of the closest sample). That keeps the opposite
    carriageway from falsely legalizing wrong-way travel on a dual road, without
    shrinking the filter so sparse lanes go silent.
    """
    nearby = [
        s
        for s in lanes
        if math.hypot(s.x - pose.x, s.y - pose.y) <= radius_m
    ]
    if not nearby:
        return False
    nearby.sort(key=lambda s: math.hypot(s.x - pose.x, s.y - pose.y))
    d0 = math.hypot(nearby[0].x - pose.x, nearby[0].y - pose.y)
    cluster = [
        s
        for s in nearby
        if math.hypot(s.x - pose.x, s.y - pose.y) <= d0 + nearest_band_m
    ]
    if any(_heading_aligned(pose.theta, s.theta) for s in cluster):
        return False
    return True


def _legal_lanes(lanes: Sequence[LaneSample], pose: Pose) -> list[LaneSample]:
    """Lane samples whose travel direction matches ego (keep with traffic)."""
    return [s for s in lanes if _heading_aligned(pose.theta, s.theta)]


def _wrong_way_correction_path(
    pose: Pose,
    lanes: Sequence[LaneSample],
    *,
    spacing: float = SPACING_CRAWL_M,
    n: int = DEFAULT_DOT_COUNT,
) -> list[PathDot]:
    """Recover from wrong-way by reversing with a mild turn — never skate sideways.

    Forward yaw-sweep arcs crossed lanes and buildings; Stage 0 uses a reverse
    U-turn style path (negative ego-x) so pure pursuit backs and swings toward
    the legal lane heading.
    """
    nearest = _nearest_lane(lanes, pose)
    if nearest is None:
        return _reverse_path(n=n, spacing=spacing, curve_y=-0.8)

    dtheta = _angle_diff(nearest.theta, pose.theta)
    # While reversing, curve toward closing the heading error (prefer right if ~180°)
    if abs(abs(dtheta) - math.pi) < 0.25:
        curve_y = -1.0  # default right-hand reverse swing
    else:
        # Sign: positive ego-y = left; choose the side that reduces |dtheta| when backing
        curve_y = -1.0 if dtheta > 0 else 1.0
    return _reverse_path(n=n, spacing=spacing * 1.1, curve_y=curve_y * 1.15)


def _straight_path(
    n: int = DEFAULT_DOT_COUNT,
    spacing: float = DOT_SPACING_M,
    y: float = 0.0,
) -> list[PathDot]:
    return [PathDot(x=spacing * (i + 1), y=y, t=0.1 * (i + 1)) for i in range(n)]


def _reverse_path(
    n: int = 10,
    spacing: float = SPACING_CRAWL_M,
    curve_y: float = 0.0,
) -> list[PathDot]:
    """Ego-frame reverse plan: negative x, optional lateral arc for turn-while-reversing."""
    path: list[PathDot] = []
    for i in range(n):
        d = spacing * (i + 1)
        # Lateral grows along the reverse arc (turn while backing up)
        lat = curve_y * min(1.0, d / max(spacing * (n * 0.45), 1e-3))
        path.append(PathDot(x=-d, y=lat, t=0.1 * (i + 1)))
    return path


def _odom_to_ego(pose: Pose, wx: float, wy: float) -> tuple[float, float]:
    dx = wx - pose.x
    dy = wy - pose.y
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return c * dx + s * dy, -s * dx + c * dy


def _samples_ahead(
    lanes: Sequence[LaneSample],
    pose: Pose,
    n: int,
    spacing: float,
    *,
    legal_only: bool = True,
) -> list[tuple[float, float]]:
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    if not lanes:
        return [
            (pose.x + c * spacing * (i + 1), pose.y + s * spacing * (i + 1))
            for i in range(n)
        ]
    pool = _legal_lanes(lanes, pose) if legal_only else list(lanes)
    if not pool and legal_only:
        # No legal-direction samples — caller should treat as wrong-way
        return []
    scored: list[tuple[float, LaneSample]] = []
    for sample in pool:
        ex = c * (sample.x - pose.x) + s * (sample.y - pose.y)
        if ex > 0.05:
            scored.append((ex, sample))
    scored.sort(key=lambda t: t[0])
    if not scored:
        nearest = min(pool, key=lambda sm: math.hypot(sm.x - pose.x, sm.y - pose.y))
        lc, ls = math.cos(nearest.theta), math.sin(nearest.theta)
        return [
            (nearest.x + lc * spacing * (i + 1), nearest.y + ls * spacing * (i + 1))
            for i in range(n)
        ]
    pts = [(sm.x, sm.y) for _, sm in scored[:n]]
    while len(pts) < n:
        last = pts[-1]
        th = scored[min(len(scored) - 1, len(pts) - 1)][1].theta
        pts.append((last[0] + math.cos(th) * spacing, last[1] + math.sin(th) * spacing))
    return pts


def _lane_path(
    pose: Pose,
    lanes: Sequence[LaneSample],
    *,
    spacing: float,
    n: int = DEFAULT_DOT_COUNT,
    lateral_offset: float = 0.0,
    legal_only: bool = True,
) -> list[PathDot]:
    """Snap path dots onto lane centerline (plus optional lateral offset)."""
    pts = _samples_ahead(lanes, pose, max(n * 2, 8), spacing, legal_only=legal_only)
    if not pts:
        return _straight_path(n, spacing=spacing)

    c, s = math.cos(pose.theta), math.sin(pose.theta)
    if abs(lateral_offset) > 1e-6:
        pts = [(x - s * lateral_offset, y + c * lateral_offset) for x, y in pts]

    # Convert to ego and re-sample at uniform spacing along the polyline
    ego_poly: list[tuple[float, float]] = []
    for wx, wy in pts:
        ex, ey = _odom_to_ego(pose, wx, wy)
        if ex > 0.05:
            ego_poly.append((ex, ey))
    if not ego_poly:
        return _straight_path(n, spacing=spacing)

    # Walk arc length along ego polyline
    path: list[PathDot] = []
    seg_i = 0
    dist_along = 0.0
    cursor = ego_poly[0]
    target_s = spacing
    while len(path) < n and seg_i < len(ego_poly) - 1:
        nxt = ego_poly[seg_i + 1]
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

    # Pad forward if short — continue toward where the lane polyline was
    # heading (the resample ran out of samples), not blindly +x.
    while len(path) < n:
        last = path[-1] if path else PathDot(x=0.0, y=0.0)
        if len(path) >= 2:
            dx = path[-1].x - path[-2].x
            dy = path[-1].y - path[-2].y
        else:
            nxt = ego_poly[min(seg_i + 1, len(ego_poly) - 1)]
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


class PlaceholderInstinct:
    """Lane-aware path; bypass obstacles; auto-reverse when boxed in."""

    def __init__(self) -> None:
        self._config: dict = {}
        self._stop_range = OBSTACLE_STOP_RANGE_M
        self._reverse_range = OBSTACLE_REVERSE_RANGE_M
        self._lanes: list[LaneSample] = []
        self._action_ticks = 0
        self._active_action: DriveAction | None = None
        self._lane_offset = 0.0
        self._auto_reverse_ticks = 0
        self._bypass_side: float = 0.0  # sticky +left / -right while clearing
        self._wrong_way = False

    @property
    def wants_reverse(self) -> bool:
        return self._auto_reverse_ticks > 0 or self._active_action == "reverse"

    @property
    def wants_uturn(self) -> bool:
        return self._active_action == "u_turn"

    @property
    def on_wrong_way(self) -> bool:
        """True when last infer saw illegal wrong-way / wrong-side travel."""
        return self._wrong_way

    async def init(self, config: dict) -> None:
        self._config = config
        self._stop_range = float(config.get("stop_range_m", OBSTACLE_STOP_RANGE_M))
        self._reverse_range = float(config.get("reverse_range_m", OBSTACLE_REVERSE_RANGE_M))

    def set_lanes(self, lanes: list[LaneSample]) -> None:
        self._lanes = list(lanes)

    async def destroy(self) -> None:
        return None

    def reset_episode(self) -> None:
        """Clear per-episode control state on respawn / new goal."""
        self._auto_reverse_ticks = 0
        self._active_action = None
        self._action_ticks = 0
        self._lane_offset = 0.0
        self._bypass_side = 0.0
        self._wrong_way = False

    def _apply_lane_legality(self, pose: Pose, *, allow_wrong_side: bool = False) -> InstinctOutput | None:
        """Keep-right / wrong-way rule. Returns a corrective plan when illegal."""
        self._wrong_way = False
        if not self._lanes or allow_wrong_side:
            return None
        if not _is_wrong_way(pose, self._lanes):
            return None
        self._wrong_way = True
        # Prefer a forward U-turn into the opposite lane when available (learnable).
        # Fall back to reverse recovery on one-way / no opposite carriageway.
        path = uturn_path(pose, self._lanes)
        if path is not None and can_forward_uturn(pose, self._lanes):
            self._begin_action("u_turn")
            self._auto_reverse_ticks = 0
            return InstinctOutput(
                path=path,
                drive="crawl",
                confidence=0.72,
                context="onroad",
            )
        self._auto_reverse_ticks = max(self._auto_reverse_ticks, AUTO_REVERSE_TICKS)
        return InstinctOutput(
            path=_wrong_way_correction_path(pose, self._lanes),
            drive="crawl",
            confidence=0.55,
            context="onroad",
        )

    def _uturn_output(self, pose: Pose) -> InstinctOutput | None:
        """Lane-aware forward U-turn, or None if opposite lane missing."""
        if not self._lanes:
            return None
        path = uturn_path(pose, self._lanes)
        if path is None:
            return None
        return InstinctOutput(
            path=path,
            drive="crawl",
            confidence=0.85,
            context="onroad",
        )

    def _begin_action(self, action: DriveAction | None) -> None:
        if action is None:
            return
        if action == "resume":
            self._active_action = None
            self._action_ticks = 0
            self._lane_offset = 0.0
            self._auto_reverse_ticks = 0
            self._bypass_side = 0.0
            return
        self._active_action = action
        self._action_ticks = {
            "stop_hold": 10**9,
            "pull_over": 40,
            "u_turn": 50,
            "lane_left": 25,
            "lane_right": 25,
            "reverse": 30,
            "resume": 0,
        }.get(action, 30)
        if action == "reverse":
            self._auto_reverse_ticks = max(self._auto_reverse_ticks, 30)

    def _handle_obstacle(self, input: InstinctInput) -> InstinctOutput | None:
        """Hard obstacles: bypass if a flank is clear; otherwise auto-reverse."""
        obs = input.observation
        ahead = obs.obstacle_range_ahead
        if ahead is None or ahead >= self._stop_range:
            self._bypass_side = 0.0
            return None

        left = obs.obstacle_range_left
        right = obs.obstacle_range_right
        # Missing flank data → treat as unknown/blocked for that side
        left_clear = left is not None and left >= FLANK_CLEAR_M
        right_clear = right is not None and right >= FLANK_CLEAR_M

        # Too close, or no open flank → U-turn if opposite lane exists, else reverse
        if ahead < self._reverse_range or (not left_clear and not right_clear):
            if self._lanes and can_forward_uturn(input.pose, self._lanes):
                ut = self._uturn_output(input.pose)
                if ut is not None:
                    self._begin_action("u_turn")
                    self._bypass_side = 0.0
                    self._auto_reverse_ticks = 0
                    return ut
            self._auto_reverse_ticks = max(self._auto_reverse_ticks, AUTO_REVERSE_TICKS)
            self._bypass_side = 0.0
            return self._reverse_output(input)

        # Prefer sticky side, else wider flank
        if self._bypass_side > 0 and left_clear:
            side = BYPASS_LATERAL_M
        elif self._bypass_side < 0 and right_clear:
            side = -BYPASS_LATERAL_M
        elif left_clear and right_clear:
            side = BYPASS_LATERAL_M if (left or 0) >= (right or 0) else -BYPASS_LATERAL_M
        elif left_clear:
            side = BYPASS_LATERAL_M
        else:
            side = -BYPASS_LATERAL_M
        self._bypass_side = side

        spacing = SPACING_CRAWL_M if ahead < 1.0 else SPACING_MAINTAIN_M
        if self._lanes:
            path = _lane_path(
                input.pose,
                self._lanes,
                spacing=spacing,
                lateral_offset=side * 0.7 + self._lane_offset,
            )
        else:
            path = _straight_path(spacing=spacing, y=side)
        return InstinctOutput(
            path=path,
            drive="crawl" if ahead < 1.0 else "maintain",
            confidence=0.88,
            context="onroad",
        )

    def _handle_soft_marker(self, input: InstinctInput) -> InstinctOutput | None:
        """Steer around cones/barrels — Instinct skill, not a Canopy estop.

        Never reverse for soft-only. Prefer a clear flank; if boxed, nudge left.
        Flank clearance uses the closer of soft and hard ranges so a clear soft
        side does not hide a hard wall/NPC on that flank (sim ranges are floats).
        """
        obs = input.observation
        soft = obs.soft_range_ahead
        if soft is None or soft >= SOFT_NOTICE_RANGE_M:
            return None

        def _flank_clear(soft_r: float | None, hard_r: float | None) -> bool:
            vals = [v for v in (soft_r, hard_r) if v is not None]
            if not vals:
                return False
            return min(vals) >= 1.2

        left_clear = _flank_clear(obs.soft_range_left, obs.obstacle_range_left)
        right_clear = _flank_clear(obs.soft_range_right, obs.obstacle_range_right)
        left = obs.soft_range_left
        right = obs.soft_range_right
        # Prefer the clearer soft flank when both clear; fall back to hard if soft missing
        left_score = left if left is not None else obs.obstacle_range_left
        right_score = right if right is not None else obs.obstacle_range_right

        if self._bypass_side > 0 and left_clear:
            side = BYPASS_LATERAL_M * 0.85
        elif self._bypass_side < 0 and right_clear:
            side = -BYPASS_LATERAL_M * 0.85
        elif left_clear and right_clear:
            side = (
                BYPASS_LATERAL_M * 0.85
                if (left_score or 0) >= (right_score or 0)
                else -BYPASS_LATERAL_M * 0.85
            )
        elif left_clear:
            side = BYPASS_LATERAL_M * 0.85
        elif right_clear:
            side = -BYPASS_LATERAL_M * 0.85
        else:
            # Both flanks tight — pick the less-blocked side (never reverse for cones)
            left_min = min(v for v in (obs.soft_range_left, obs.obstacle_range_left) if v is not None) if any(
                v is not None for v in (obs.soft_range_left, obs.obstacle_range_left)
            ) else 0.0
            right_min = min(v for v in (obs.soft_range_right, obs.obstacle_range_right) if v is not None) if any(
                v is not None for v in (obs.soft_range_right, obs.obstacle_range_right)
            ) else 0.0
            side = BYPASS_LATERAL_M * 0.7 if left_min >= right_min else -BYPASS_LATERAL_M * 0.7
        self._bypass_side = side

        spacing = SPACING_CRAWL_M if soft < 1.5 else SPACING_MAINTAIN_M
        if self._lanes:
            path = _lane_path(
                input.pose,
                self._lanes,
                spacing=spacing,
                lateral_offset=side * 0.55 + self._lane_offset,
            )
        else:
            path = _straight_path(spacing=spacing, y=side * 0.65)
        return InstinctOutput(
            path=path,
            drive="crawl",
            confidence=0.82,
            context="onroad",
        )

    def _reverse_output(self, input: InstinctInput | None = None) -> InstinctOutput:
        """Emit reverse path dots (negative ego-x), optionally curved to open a flank."""
        curve_y = 0.0
        spacing = SPACING_CRAWL_M
        if input is not None:
            left = input.observation.obstacle_range_left
            right = input.observation.obstacle_range_right
            # Curve reverse toward the clearer side so we can turn out of a box-in
            left_v = left if left is not None else 0.0
            right_v = right if right is not None else 0.0
            if left_v > right_v + 0.3:
                curve_y = 1.2  # swing rear toward left (+y)
            elif right_v > left_v + 0.3:
                curve_y = -1.2
            # Slightly longer spacing if we have room behind the block
            ahead = input.observation.obstacle_range_ahead
            if ahead is not None and ahead > 0.9:
                spacing = SPACING_MAINTAIN_M * 0.7
        path = _reverse_path(n=10, spacing=spacing, curve_y=curve_y)
        return InstinctOutput(
            path=path,
            drive="crawl",
            confidence=0.9,
            context="onroad",
        )

    async def infer(self, input: InstinctInput) -> InstinctOutput:
        mission = input.mission
        pose = input.pose

        if isinstance(mission, RoamMission) and mission.action:
            self._begin_action(mission.action)
            mission.action = None
            self._lane_offset = mission.lane_offset

        # Continue auto-reverse until ticks expire (unless user forced stop_hold)
        if self._auto_reverse_ticks > 0 and self._active_action != "stop_hold":
            # Summon must be allowed to turn at gaps/intersections — sticky
            # wrong-way reverse otherwise fights the route into a corner.
            if isinstance(mission, SummonMission):
                self._auto_reverse_ticks = 0
                self._wrong_way = False
            else:
                self._auto_reverse_ticks -= 1
                # Keep reversing while still blocked very close
                ahead = input.observation.obstacle_range_ahead
                if ahead is not None and ahead < self._reverse_range:
                    self._auto_reverse_ticks = max(self._auto_reverse_ticks, 5)
                return self._reverse_output(input)

        # Obstacle: hard first (may reverse), then soft markers (bypass only)
        # u_turn and stop_hold own the plan until done — don't interrupt them
        if self._active_action not in ("u_turn", "stop_hold"):
            handled = self._handle_obstacle(input)
            if handled is not None:
                self._wrong_way = False
                return handled
            soft = self._handle_soft_marker(input)
            if soft is not None:
                self._wrong_way = False
                return soft

        # Keep-right / wrong-way: illegal to drive against marked lane direction
        # lane_left may leave the legal lane; u_turn is the wrong-way recovery —
        # keep the WRONG-WAY flag live until heading is legal again.
        if self._active_action == "lane_left":
            self._wrong_way = False
        elif self._active_action == "u_turn":
            self._wrong_way = bool(self._lanes) and _is_wrong_way(pose, self._lanes)
        else:
            corr = self._apply_lane_legality(pose)
            if corr is not None:
                return corr

        if self._active_action is not None:
            out = self._action_output(input)
            self._action_ticks -= 1
            if self._action_ticks <= 0 and self._active_action != "stop_hold":
                self._active_action = None
            return out

        if isinstance(mission, SummonMission):
            return self._summon(pose, mission, guide=input.guide)

        if isinstance(mission, RoamMission):
            return self._roam(pose, mission)

        # Idle with lanes → stick to legal lane; else straight maintain
        if self._lanes:
            corr = self._apply_lane_legality(pose)
            if corr is not None:
                return corr
            return InstinctOutput(
                path=_lane_path(pose, self._lanes, spacing=SPACING_MAINTAIN_M),
                drive="maintain",
                confidence=0.8,
                context="onroad",
            )
        self._wrong_way = False
        return InstinctOutput(
            path=_straight_path(spacing=SPACING_MAINTAIN_M),
            drive="maintain",
            confidence=0.8,
            context="offroad",
        )

    def _action_output(self, input: InstinctInput) -> InstinctOutput:
        pose = input.pose
        action = self._active_action
        assert action is not None
        if action == "stop_hold":
            return InstinctOutput(
                path=_straight_path(MIN_DOT_COUNT, spacing=SPACING_CRAWL_M),
                drive="stop",
                confidence=0.95,
                context="onroad",
            )
        if action == "reverse":
            return self._reverse_output(input)
        if action == "pull_over":
            return InstinctOutput(
                path=_straight_path(spacing=SPACING_CRAWL_M, y=-1.2),
                drive="crawl",
                confidence=0.85,
                context="onroad",
            )
        if action == "lane_left":
            self._lane_offset = 3.5
            if self._lanes:
                path = _lane_path(
                    pose, self._lanes, spacing=SPACING_MAINTAIN_M, lateral_offset=self._lane_offset
                )
            else:
                path = _straight_path(spacing=SPACING_MAINTAIN_M, y=1.5)
            return InstinctOutput(path=path, drive="maintain", confidence=0.85, context="onroad")
        if action == "lane_right":
            self._lane_offset = -3.5
            if self._lanes:
                path = _lane_path(
                    pose, self._lanes, spacing=SPACING_MAINTAIN_M, lateral_offset=self._lane_offset
                )
            else:
                path = _straight_path(spacing=SPACING_MAINTAIN_M, y=-1.5)
            return InstinctOutput(path=path, drive="maintain", confidence=0.85, context="onroad")
        if action == "u_turn":
            ut = self._uturn_output(pose)
            if ut is not None:
                return ut
            # No opposite lane — fixed left arc fallback (manual demo still works)
            path = []
            for i in range(10):
                a = (i + 1) / 10 * math.pi
                path.append(
                    PathDot(
                        x=math.sin(a) * 2.5,
                        y=(1 - math.cos(a)) * 2.5,
                        t=0.1 * (i + 1),
                    )
                )
            return InstinctOutput(path=path, drive="crawl", confidence=0.75, context="onroad")
        return InstinctOutput(
            path=_straight_path(spacing=SPACING_MAINTAIN_M),
            drive="maintain",
            confidence=0.8,
            context="onroad",
        )

    def _roam(self, pose: Pose, mission: RoamMission) -> InstinctOutput:
        corr = self._apply_lane_legality(pose)
        if corr is not None:
            return corr
        offset = mission.lane_offset or self._lane_offset
        drive: DriveIntent = "maintain"
        spacing = SPACING_MAINTAIN_M
        legal = _legal_lanes(self._lanes, pose) if self._lanes else []
        if legal and abs(offset) < 1e-3:
            ahead = _samples_ahead(self._lanes, pose, DEFAULT_DOT_COUNT, SPACING_ACCEL_M)
            if len(ahead) >= DEFAULT_DOT_COUNT:
                drive = "accelerate"
                spacing = SPACING_ACCEL_M
        if legal:
            path = _lane_path(pose, self._lanes, spacing=spacing, lateral_offset=offset)
        elif self._lanes:
            # Shouldn't reach: legality would have corrected
            path = _lane_path(pose, self._lanes, spacing=spacing, lateral_offset=offset, legal_only=False)
        else:
            path = _straight_path(spacing=spacing)
        return InstinctOutput(path=path, drive=drive, confidence=0.8, context="onroad")

    def _summon(self, pose: Pose, mission: SummonMission, guide: list | None = None) -> InstinctOutput:
        goal = mission.goal
        dist = math.hypot(goal.x - pose.x, goal.y - pose.y)
        if dist <= mission.arrive_radius:
            self._wrong_way = False
            return InstinctOutput(
                path=_straight_path(MIN_DOT_COUNT, spacing=SPACING_CRAWL_M),
                drive="stop",
                confidence=0.95,
                context="onroad",
            )

        # Do not run wrong-way reverse mid-summon. Intersection turns leave the
        # old lane heading before the new one "takes"; legality fights that.
        # A* route already prefers legal lane directions.
        self._wrong_way = False

        if dist < 3.0:
            drive: DriveIntent = "crawl"
            spacing = SPACING_CRAWL_M
        elif dist > 12.0:
            drive = "accelerate"
            spacing = SPACING_ACCEL_M
        else:
            drive = "maintain"
            spacing = SPACING_MAINTAIN_M

        # Road-network route: go down the street, turn, continue — never cut a chord
        if self._lanes:
            routed = summon_route_path(pose, goal, self._lanes, spacing=spacing)
            behind = goal_needs_uturn(pose, goal)
            route_starts_back = bool(
                routed
                and sum(d.x for d in routed[: min(4, len(routed))]) < 0.0
            )
            # Behind-goal / reverse route on a two-way road → forward U-turn for BC demos
            if can_forward_uturn(pose, self._lanes) and (behind or route_starts_back):
                ut = self._uturn_output(pose)
                if ut is not None:
                    self._begin_action("u_turn")
                    return ut
            if routed is not None:
                path = routed
            else:
                path = _lane_path(pose, self._lanes, spacing=SPACING_CRAWL_M)
                drive = "crawl"
            return InstinctOutput(path=path, drive=drive, confidence=0.85, context="onroad")

        # Off-road / no lanes: Canopy's orange corridor if we have one, else aim at the goal
        if guide and len(guide) >= 5:
            return InstinctOutput(path=list(guide)[:DEFAULT_DOT_COUNT], drive=drive, confidence=0.75, context="offroad")
        path = aim_at_goal_path(pose, goal, n=DEFAULT_DOT_COUNT)
        return InstinctOutput(path=path, drive=drive, confidence=0.7, context="offroad")
