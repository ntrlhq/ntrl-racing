"""Core Canopy / Instinct dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Union

import numpy as np

DriveIntent = Literal["stop", "crawl", "maintain", "accelerate"]
Context = Literal["offroad", "onroad", "indoor", "mixed"]
PoseFrame = Literal["odom", "map", "ego"]
DriveAction = Literal[
    "stop_hold",
    "pull_over",
    "u_turn",
    "lane_left",
    "lane_right",
    "reverse",
    "resume",
]
DriveMode = Literal["idle", "roam", "summon", "pilot", "autonomous"]


@dataclass
class ImuSample:
    ax: float = 0.0
    ay: float = 0.0
    az: float = 0.0
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.0


@dataclass
class Odometry:
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0


@dataclass
class GpsSample:
    lat: float = 0.0
    lon: float = 0.0
    heading: float = 0.0


@dataclass
class Observation:
    timestamp: float  # seconds, monotonic
    image: Optional[np.ndarray] = None  # HxWx3 RGB, optional in v0 sim
    imu: Optional[ImuSample] = None
    odometry: Optional[Odometry] = None
    gps: Optional[GpsSample] = None
    # Hard obstacles (buildings, cars) — reverse / emergency Instinct logic
    obstacle_range_ahead: Optional[float] = None
    obstacle_range_left: Optional[float] = None   # corridor biased +y (left)
    obstacle_range_right: Optional[float] = None  # corridor biased -y (right)
    # Soft markers (cones, barrels) — Instinct may bypass; Canopy does not estop
    soft_range_ahead: Optional[float] = None
    soft_range_left: Optional[float] = None
    soft_range_right: Optional[float] = None


@dataclass
class Pose:
    x: float  # meters
    y: float  # meters
    theta: float  # radians, heading
    frame: PoseFrame = "odom"


@dataclass
class PathDot:
    x: float  # meters ahead in ego frame (+x = forward)
    y: float  # meters left (+y = left)
    theta: Optional[float] = None
    t: Optional[float] = None


@dataclass
class InstinctOutput:
    path: list[PathDot]  # length 5–15
    drive: DriveIntent
    confidence: float  # 0.0–1.0
    context: Context = "offroad"


@dataclass
class IdleMission:
    type: Literal["idle"] = "idle"


@dataclass
class FollowPathMission:
    type: Literal["follow_path"] = "follow_path"
    waypoints: list[Pose] = field(default_factory=list)


@dataclass
class RoamMission:
    type: Literal["roam"] = "roam"
    action: Optional[DriveAction] = None
    lane_offset: float = 0.0  # meters left of lane center


@dataclass
class SummonMission:
    type: Literal["summon"] = "summon"
    goal: Pose = field(default_factory=lambda: Pose(0.0, 0.0, 0.0))
    arrive_radius: float = 1.0


Mission = Union[IdleMission, FollowPathMission, RoamMission, SummonMission]


@dataclass
class EmbodimentLimits:
    max_speed: float  # m/s
    max_accel: float
    wheelbase: float
    min_turn_radius: float


@dataclass
class InstinctInput:
    observation: Observation
    pose: Pose
    mission: Mission
    embodiment_limits: EmbodimentLimits
    previous_output: Optional[InstinctOutput] = None
    # Ego-frame suggested corridor (Canopy orange guide). Instinct may leave it.
    guide: list[PathDot] = field(default_factory=list)


@dataclass
class ActuatorCommand:
    target_velocity: float = 0.0  # m/s
    target_curvature: float = 0.0  # 1/m
    left_wheel: Optional[float] = None  # -1..1
    right_wheel: Optional[float] = None


@dataclass
class Detection:
    """Normalized image-space detection (0–1 box coords)."""

    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    hazard: bool = False
    track_id: Optional[int] = None


# Soft props: collide physically; Instinct may steer around; Canopy does not estop
SOFT_OBSTACLE_KINDS = frozenset({"cone", "barrel", "pedestrian", "bush"})


@dataclass
class Obstacle:
    type: Literal["circle", "box"]
    center: tuple[float, float]
    radius: float = 0.0
    size: tuple[float, float] = (0.0, 0.0)  # for box: width, height
    kind: str = ""  # prop label: cone, barrel, building_box, npc, …

    @property
    def is_soft(self) -> bool:
        return self.kind in SOFT_OBSTACLE_KINDS

    @property
    def blocks_instinct(self) -> bool:
        """Hard obstacles enter hard corridor ranges (not soft markers)."""
        return not self.is_soft


@dataclass
class WorldModel:
    obstacles: list[Obstacle] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    # Ego-approximate hard ranges from vision (meters); None = unknown
    range_ahead: Optional[float] = None
    range_left: Optional[float] = None
    range_right: Optional[float] = None
    # Soft marker ranges (cones) — Instinct bypass only
    soft_range_ahead: Optional[float] = None
    soft_range_left: Optional[float] = None
    soft_range_right: Optional[float] = None
    context: Context = "offroad"
    source: str = "stub"  # stub | heuristic | fused
    confidence: float = 0.0


@dataclass
class LaneSample:
    """A point on a lane centerline in odom/map frame."""

    x: float
    y: float
    theta: float
