"""Pure pursuit / carrot-on-a-stick controller (Phase α).

Velocity is driven primarily by path-dot spacing:
  closer dots → slower, farther dots → faster (including maintain).

Paths with dots behind the ego (negative ego-x) are reverse maneuvers:
  negative velocity + curvature so the vehicle can turn while reversing.
"""

from __future__ import annotations

import math

from canopy.types import ActuatorCommand, DriveIntent, InstinctOutput, PathDot, Pose

DEFAULT_SPEEDS: dict[DriveIntent, float] = {
    "stop": 0.0,
    "crawl": 0.2,
    "maintain": 0.8,
    "accelerate": 1.2,
}

# Spacing (meters between consecutive ego dots) → speed anchors
SPACING_CRAWL_M = 0.12
SPACING_MAINTAIN_M = 0.25
SPACING_ACCEL_M = 0.40


def ego_to_odom(pose: Pose, dot: PathDot) -> tuple[float, float]:
    """Transform ego-frame path dot to odom frame."""
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    x = pose.x + c * dot.x - s * dot.y
    y = pose.y + s * dot.x + c * dot.y
    return x, y


def mean_dot_spacing(path: list[PathDot]) -> float:
    """Mean distance between consecutive ego-frame path dots."""
    if len(path) < 2:
        if len(path) == 1:
            return math.hypot(path[0].x, path[0].y)
        return SPACING_MAINTAIN_M
    total = 0.0
    pts = [PathDot(x=0.0, y=0.0), *path]
    for i in range(1, len(pts)):
        total += math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y)
    return total / (len(pts) - 1)


def path_is_reverse(path: list[PathDot]) -> bool:
    """True when the plan lies mostly behind the ego (reverse dots)."""
    if not path:
        return False
    mean_x = sum(d.x for d in path) / len(path)
    behind = sum(1 for d in path if d.x < 0.0)
    return mean_x < 0.0 or behind > len(path) / 2


def speed_from_spacing(
    spacing: float,
    *,
    crawl_v: float,
    maintain_v: float,
    accel_v: float,
) -> float:
    """Map mean dot spacing to a target speed (piecewise linear)."""
    if spacing <= SPACING_CRAWL_M:
        return crawl_v * (spacing / SPACING_CRAWL_M) if SPACING_CRAWL_M > 0 else 0.0
    if spacing <= SPACING_MAINTAIN_M:
        t = (spacing - SPACING_CRAWL_M) / (SPACING_MAINTAIN_M - SPACING_CRAWL_M)
        return crawl_v + t * (maintain_v - crawl_v)
    if spacing <= SPACING_ACCEL_M:
        t = (spacing - SPACING_MAINTAIN_M) / (SPACING_ACCEL_M - SPACING_MAINTAIN_M)
        return maintain_v + t * (accel_v - maintain_v)
    return accel_v


class PurePursuitController:
    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.lookahead_dot_index = int(cfg.get("lookahead_dot_index", 2))
        self.default_speed = float(cfg.get("default_speed", 0.8))
        speeds = cfg.get("speeds", {})
        self.speeds: dict[str, float] = {**DEFAULT_SPEEDS, **speeds}
        self.max_speed = float(cfg.get("max_speed", 1.5))
        self.wheelbase = float(cfg.get("wheelbase", 0.25))
        self.reverse_speed_scale = float(cfg.get("reverse_speed_scale", 0.85))
        min_r = float(cfg.get("min_turn_radius", 0.0))
        self.max_curvature = (1.0 / min_r) if min_r > 1e-6 else None

    def track(
        self,
        pose: Pose,
        instinct_output: InstinctOutput | None,
    ) -> ActuatorCommand:
        if instinct_output is None or not instinct_output.path:
            return ActuatorCommand()

        if instinct_output.drive == "stop":
            return ActuatorCommand(
                target_velocity=0.0,
                target_curvature=0.0,
            )

        reversing = path_is_reverse(instinct_output.path)
        idx = min(self.lookahead_dot_index, len(instinct_output.path) - 1)
        target_dot = instinct_output.path[idx]
        # Dots already live in the ego frame — no odom round-trip needed
        local_x = float(target_dot.x)
        local_y = float(target_dot.y)

        ld2 = local_x * local_x + local_y * local_y
        if ld2 < 1e-6:
            curvature = 0.0
        else:
            # Pure pursuit κ = 2y / L^2. In reverse, flip sign so steering
            # still arcs toward the target while velocity is negative.
            curvature = 2.0 * local_y / ld2
            if reversing:
                curvature = -curvature
        if self.max_curvature is not None:
            curvature = max(-self.max_curvature, min(self.max_curvature, curvature))

        spacing = mean_dot_spacing(instinct_output.path)
        v = speed_from_spacing(
            spacing,
            crawl_v=float(self.speeds.get("crawl", 0.2)),
            maintain_v=float(self.speeds.get("maintain", self.default_speed)),
            accel_v=float(self.speeds.get("accelerate", 1.2)),
        )
        v *= max(instinct_output.confidence, 0.0)
        if instinct_output.drive == "crawl":
            v = min(v, float(self.speeds.get("crawl", 0.2)))
        elif instinct_output.drive == "maintain":
            v = min(v, float(self.speeds.get("maintain", self.default_speed)))
        v = min(v, self.max_speed)

        if reversing:
            v = -abs(v) * self.reverse_speed_scale
        elif local_x < 0:
            # Accidental behind-target while going forward — slow, don't full reverse
            v *= 0.5

        return ActuatorCommand(
            target_velocity=v,
            target_curvature=curvature,
        )
