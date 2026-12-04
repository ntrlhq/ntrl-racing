"""Teacher path from pilot teleop — labels for Instinct behavior cloning."""

from __future__ import annotations

import math

from canopy.types import DriveIntent, PathDot


def drive_from_speed(v: float, *, crawl: float = 0.5, maintain: float = 2.0) -> DriveIntent:
    av = abs(v)
    # Reverse is not a drive intent — the path dots carry it; label it a stop
    if av < 0.05 or v < 0.0:
        return "stop"
    if av <= crawl + 1e-6:
        return "crawl"
    if av <= maintain + 1e-6:
        return "maintain"
    return "accelerate"


def teacher_path_from_teleop(
    *,
    throttle: float,
    steer: float,
    max_speed: float,
    min_turn_radius: float,
    teleop_steer_speed_soften: float = 0.55,
    n: int = 10,
    dt: float = 0.1,
) -> tuple[list[PathDot], DriveIntent, float, float]:
    """Roll a short ego-frame planar trajectory under constant teleop (v, κ).

    Returns (path_dots, drive, target_velocity, target_curvature).
    """
    throttle = max(-1.0, min(1.0, float(throttle)))
    steer = max(-1.0, min(1.0, float(steer)))
    min_r = max(float(min_turn_radius), 0.5)
    max_kappa = 1.0 / min_r
    soften = float(teleop_steer_speed_soften)
    speed_scale = max(0.35, 1.0 - soften * abs(throttle))
    v = throttle * float(max_speed)
    kappa = steer * max_kappa * speed_scale

    # Integrate in ego frame: start at origin facing +x
    x = y = 0.0
    theta = 0.0
    path: list[PathDot] = []
    for i in range(n):
        omega = v * kappa
        x += v * math.cos(theta) * dt
        y += v * math.sin(theta) * dt
        if abs(omega) >= 1e-9:
            theta += omega * dt
        t = dt * (i + 1)
        path.append(PathDot(x=x, y=y, t=t))

    # Stationary teleop: emit truthful zero dots, not a phantom crawl forward
    if all(abs(d.x) < 1e-4 and abs(d.y) < 1e-4 for d in path):
        path = [PathDot(x=0.0, y=0.0, t=dt * (i + 1)) for i in range(n)]
        return path, "stop", 0.0, 0.0

    return path, drive_from_speed(v), v, kappa
