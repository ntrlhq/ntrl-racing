"""Minimal 2D top-down sim world with differential-drive (UGV) kinematics."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

from canopy.types import ActuatorCommand, Obstacle, Pose

_log = logging.getLogger(__name__)


@dataclass
class SimWorld:
    size: tuple[float, float] = (10.0, 10.0)
    obstacles: list[Obstacle] = field(default_factory=list)
    pose: Pose = field(default_factory=lambda: Pose(0.0, 0.0, 0.0))
    rover_radius: float = 0.15
    max_speed: float = 1.5
    min_speed: float = 0.0
    cruise_speed: float = 0.0
    sprint_speed: float = 0.0
    max_turn_rate: float = 0.0
    ground_ops: bool = False
    ground_turn_rate: float = 0.5
    rotation_speed: float = 0.0
    max_accel: float = 0.0
    max_decel: float = 0.0
    wheelbase: float = 0.25
    _vx: float = 0.0
    _omega: float = 0.0
    collided: bool = False
    # Latched for the whole episode: `collided` is per-tick (cleared on the
    # next clean step), but scenario asserts need "did it ever hit".
    ever_collided: bool = False
    # Dynamic obstacles refreshed from NPCs each tick (in addition to static props)
    dynamic_obstacles: list[Obstacle] = field(default_factory=list)

    @classmethod
    def from_config(cls, config: dict) -> SimWorld:
        world_cfg = config.get("world", {})
        size = tuple(world_cfg.get("size", [10, 10]))
        obstacles: list[Obstacle] = []
        for o in world_cfg.get("obstacles", []):
            center = tuple(o["center"])
            if o.get("type") == "circle":
                obstacles.append(
                    Obstacle(
                        type="circle",
                        center=(float(center[0]), float(center[1])),
                        radius=float(o["radius"]),
                        kind=str(o.get("kind", "")),
                    )
                )
            elif o.get("type") == "box":
                size_b = o.get("size", [1.0, 1.0])
                obstacles.append(
                    Obstacle(
                        type="box",
                        center=(float(center[0]), float(center[1])),
                        size=(float(size_b[0]), float(size_b[1])),
                        kind=str(o.get("kind", "")),
                    )
                )
            else:
                _log.warning(
                    "unknown obstacle type %r — approximating as circle r=%s",
                    o.get("type"),
                    o.get("radius", 0.3),
                )
                obstacles.append(
                    Obstacle(
                        type="circle",
                        center=(float(center[0]), float(center[1])),
                        radius=float(o.get("radius", 0.3)),
                        kind=str(o.get("kind", "")),
                    )
                )
        spawn = config.get("spawn", {})
        pose = Pose(
            x=float(spawn.get("x", 0.0)),
            y=float(spawn.get("y", 0.0)),
            theta=float(spawn.get("theta", 0.0)),
        )
        return cls(
            size=(float(size[0]), float(size[1])),
            obstacles=obstacles,
            pose=pose,
            rover_radius=float(config.get("rover_radius", 0.15)),
            max_speed=float(config.get("max_speed", 1.5)),
            min_speed=float(config.get("min_speed", 0.0)),
            cruise_speed=float(config.get("cruise_speed", 0.0)),
            sprint_speed=float(config.get("sprint_speed", 0.0)),
            max_turn_rate=float(config.get("max_turn_rate", 0.0)),
            ground_ops=bool(config.get("ground_ops", False)),
            ground_turn_rate=float(config.get("ground_turn_rate", 0.5)),
            rotation_speed=float(config.get("rotation_speed", 0.0)),
            max_accel=float(config.get("max_accel", 0.0)),
            max_decel=float(config.get("max_decel", 0.0)),
            wheelbase=float(config.get("wheelbase", 0.25)),
        )

    @classmethod
    def from_scenario(cls, scenario: dict, embodiment_cfg: dict | None = None) -> SimWorld:
        emb = embodiment_cfg or {}
        merged: dict[str, Any] = {
            "world": scenario.get("world", {}),
            "spawn": scenario.get("agent", {}).get("spawn", {}),
            "rover_radius": emb.get("rover_radius", 0.15),
            "max_speed": emb.get("max_speed", 1.5),
            "min_speed": emb.get("min_speed", 0.0),
            "cruise_speed": emb.get("cruise_speed", 0.0),
            "sprint_speed": emb.get("sprint_speed", 0.0),
            "max_turn_rate": emb.get("max_turn_rate", 0.0),
            "ground_ops": emb.get("ground_ops", False),
            "ground_turn_rate": emb.get("ground_turn_rate", 0.5),
            "rotation_speed": emb.get("rotation_speed", 0.0),
            "max_accel": emb.get("max_accel", 0.0),
            "max_decel": emb.get("max_decel", 0.0),
            "wheelbase": emb.get("wheelbase", 0.25),
        }
        return cls.from_config(merged)

    def set_pose(self, pose: Pose) -> None:
        self.pose = pose
        self.collided = False
        self.ever_collided = False
        self._vx = 0.0
        self._omega = 0.0

    @property
    def velocity(self) -> tuple[float, float]:
        return self._vx, self._omega

    def step(self, cmd: ActuatorCommand, dt: float) -> None:
        v_cmd = max(-self.max_speed, min(self.max_speed, cmd.target_velocity))
        powered_ground = self.ground_ops
        if self.min_speed > 0.0 and abs(v_cmd) > 1e-6 and not powered_ground:
            v_cmd = math.copysign(
                min(max(abs(v_cmd), self.min_speed), self.max_speed),
                v_cmd,
            )
        v = v_cmd
        kappa = cmd.target_curvature
        omega = v * kappa
        turn_rate = self.ground_turn_rate if powered_ground else self.max_turn_rate
        if turn_rate > 0.0:
            omega = max(-turn_rate, min(turn_rate, omega))

        # Substep so large v*dt cannot tunnel through thin obstacles
        max_step = max(self.rover_radius * 0.5, 0.05)
        travel = abs(v) * abs(dt)
        # Cap substeps: a pathological dt degrades to tunneling rather than hanging
        n = max(1, min(64, int(math.ceil(travel / max_step)))) if travel > 1e-12 else 1
        sub_dt = dt / n
        obstacles = self.all_obstacles()

        for _ in range(n):
            prev = self.pose
            th = prev.theta
            cand = Pose(
                x=prev.x + v * math.cos(th) * sub_dt,
                y=prev.y + v * math.sin(th) * sub_dt,
                theta=th if abs(omega) < 1e-9 else th + omega * sub_dt,
            )
            self.pose = cand
            if self._collides(obstacles):
                self.pose = Pose(
                    x=prev.x,
                    y=prev.y,
                    theta=prev.theta,
                    frame=prev.frame,
                )
                self.collided = True
                self.ever_collided = True
                self._vx = 0.0
                self._omega = 0.0
                return

        self.collided = False
        self._vx = v
        self._omega = omega

    def pose_collides(self, pose: Pose | None = None) -> bool:
        """Collision check for an arbitrary pose (defaults to current)."""
        saved = self.pose
        if pose is not None:
            self.pose = pose
        hit = self._collides()
        self.pose = saved
        return hit

    def all_obstacles(self) -> list[Obstacle]:
        if not self.dynamic_obstacles:
            return self.obstacles
        return [*self.obstacles, *self.dynamic_obstacles]

    def _collides(self, obstacles: list[Obstacle] | None = None) -> bool:
        for obs in obstacles if obstacles is not None else self.all_obstacles():
            if obs.type == "circle":
                dx = self.pose.x - obs.center[0]
                dy = self.pose.y - obs.center[1]
                if math.hypot(dx, dy) < obs.radius + self.rover_radius:
                    return True
            elif obs.type == "box":
                hx, hy = obs.size[0] / 2.0, obs.size[1] / 2.0
                # Circle vs AABB: distance to closest point on the box
                nx = min(max(self.pose.x, obs.center[0] - hx), obs.center[0] + hx)
                ny = min(max(self.pose.y, obs.center[1] - hy), obs.center[1] + hy)
                if math.hypot(self.pose.x - nx, self.pose.y - ny) < self.rover_radius:
                    return True
        return False

    def distance_to_nearest_obstacle(self) -> float:
        obstacles = self.all_obstacles()
        if not obstacles:
            return float("inf")
        best = float("inf")
        for obs in obstacles:
            if obs.type == "circle":
                d = math.hypot(self.pose.x - obs.center[0], self.pose.y - obs.center[1]) - obs.radius
                best = min(best, d)
            elif obs.type == "box":
                # Distance to AABB surface (approx)
                hx, hy = obs.size[0] / 2.0, obs.size[1] / 2.0
                dx = max(abs(self.pose.x - obs.center[0]) - hx, 0.0)
                dy = max(abs(self.pose.y - obs.center[1]) - hy, 0.0)
                best = min(best, math.hypot(dx, dy))
        return best

    def range_ahead(
        self,
        corridor_half_width: float = 0.4,
        max_range: float = 10.0,
        *,
        lateral_offset: float = 0.0,
        soft: bool = False,
    ) -> float:
        """Ground-truth range along an ego-forward corridor.

        soft=False → hard obstacles only (buildings, NPCs) for stop/reverse.
        soft=True  → soft markers only (cones, barrels) for Instinct bypass.
        """
        c, s = math.cos(self.pose.theta), math.sin(self.pose.theta)
        best = max_range
        for obs in self.all_obstacles():
            if soft and not obs.is_soft:
                continue
            if not soft and not obs.blocks_instinct:
                continue
            if obs.type != "circle":
                cx, cy = obs.center
                ex = c * (cx - self.pose.x) + s * (cy - self.pose.y)
                ey = -s * (cx - self.pose.x) + c * (cy - self.pose.y) - lateral_offset
                r = math.hypot(obs.size[0], obs.size[1]) / 2.0
                if ex > 0 and abs(ey) < corridor_half_width + r:
                    best = min(best, max(0.0, ex - r))
                continue

            cx, cy = obs.center
            dx = cx - self.pose.x
            dy = cy - self.pose.y
            ex = c * dx + s * dy
            ey = -s * dx + c * dy - lateral_offset
            if ex <= 0:
                continue
            if abs(ey) > corridor_half_width + obs.radius:
                continue
            lateral = min(abs(ey), obs.radius)
            depth = math.sqrt(max(obs.radius * obs.radius - lateral * lateral, 0.0))
            best = min(best, max(0.0, ex - depth))
        return best

    def range_bundle(
        self,
        corridor_half_width: float = 0.75,
        flank: float = 1.6,
        max_range: float = 10.0,
    ) -> dict[str, float]:
        """Hard and soft ranges ahead/left/right in one obstacle pass."""
        c, s = math.cos(self.pose.theta), math.sin(self.pose.theta)
        px, py = self.pose.x, self.pose.y
        hard = [max_range, max_range, max_range]
        soft = [max_range, max_range, max_range]
        offsets = (0.0, flank, -flank)
        for obs in self.all_obstacles():
            cx, cy = obs.center
            dx = cx - px
            dy = cy - py
            ex = c * dx + s * dy
            if ex <= 0:
                continue
            ey0 = -s * dx + c * dy
            if obs.type == "circle":
                r = obs.radius
            else:
                r = math.hypot(obs.size[0], obs.size[1]) / 2.0
            dest = soft if obs.is_soft else hard
            for i, off in enumerate(offsets):
                ey = ey0 - off
                if abs(ey) > corridor_half_width + r:
                    continue
                if obs.type == "circle":
                    lateral = min(abs(ey), r)
                    d = max(0.0, ex - math.sqrt(max(r * r - lateral * lateral, 0.0)))
                else:
                    d = max(0.0, ex - r)
                dest[i] = min(dest[i], d)
        return {
            "obstacle_range_ahead": hard[0],
            "obstacle_range_left": hard[1],
            "obstacle_range_right": hard[2],
            "soft_range_ahead": soft[0],
            "soft_range_left": soft[1],
            "soft_range_right": soft[2],
        }


def world_from_config(
    config: dict,
    *,
    size: tuple[float, float],
    obstacles: list[Obstacle],
    pose: Pose,
    dynamic_obstacles: list[Obstacle] | None = None,
) -> "SimWorld":
    """Build a SimWorld from a flat platform config dict."""
    return SimWorld(
        size=size,
        obstacles=list(obstacles),
        pose=pose,
        rover_radius=float(config.get("rover_radius", 0.15)),
        max_speed=float(config["max_speed"]),
        min_speed=float(config.get("min_speed", 0.0)),
        cruise_speed=float(config.get("cruise_speed", 0.0)),
        sprint_speed=float(config.get("sprint_speed", 0.0)),
        max_turn_rate=float(config.get("max_turn_rate", 0.0)),
        ground_ops=bool(config.get("ground_ops", False)),
        ground_turn_rate=float(config.get("ground_turn_rate", 0.5)),
        rotation_speed=float(config.get("rotation_speed", 0.0)),
        max_accel=float(config.get("max_accel", 0.0)),
        max_decel=float(config.get("max_decel", 0.0)),
        wheelbase=float(config["wheelbase"]),
        dynamic_obstacles=dynamic_obstacles or [],
    )
