"""Shared builders for the Canopy test suite."""

from __future__ import annotations

import math
from pathlib import Path

from canopy.types import (
    EmbodimentLimits,
    IdleMission,
    InstinctInput,
    LaneSample,
    Mission,
    Observation,
    Pose,
)

__all__ = [
    "REPO_ROOT",
    "dual_carriage",
    "eastbound_lane",
    "instinct_input",
    "rover_limits",
    "westbound_lane",
]

REPO_ROOT = Path(__file__).resolve().parents[2]


def rover_limits() -> EmbodimentLimits:
    """Limits of the reference RC rover used across Instinct tests."""
    return EmbodimentLimits(max_speed=1.5, max_accel=2.0, wheelbase=0.25, min_turn_radius=0.3)


def eastbound_lane(*, y: float = -1.75, length: int = 30) -> list[LaneSample]:
    """Legal eastbound lane along +x (right-hand drive)."""
    return [LaneSample(x=float(i), y=y, theta=0.0) for i in range(0, length)]


def westbound_lane(*, y: float = 1.75, length: int = 30) -> list[LaneSample]:
    """Oncoming westbound lane along -x."""
    return [LaneSample(x=float(i), y=y, theta=math.pi) for i in range(0, length)]


def dual_carriage() -> list[LaneSample]:
    """Two-way road: eastbound right lane + westbound left (oncoming)."""
    return eastbound_lane() + westbound_lane()


def instinct_input(
    range_ahead: float | None,
    *,
    left: float | None = None,
    right: float | None = None,
    soft_ahead: float | None = None,
    soft_left: float | None = None,
    soft_right: float | None = None,
    pose: Pose | None = None,
    mission: Mission | None = None,
) -> InstinctInput:
    """Instinct input with only range channels populated."""
    return InstinctInput(
        observation=Observation(
            timestamp=0.0,
            obstacle_range_ahead=range_ahead,
            obstacle_range_left=left,
            obstacle_range_right=right,
            soft_range_ahead=soft_ahead,
            soft_range_left=soft_left,
            soft_range_right=soft_right,
        ),
        pose=pose or Pose(0.0, 0.0, 0.0),
        mission=mission or IdleMission(),
        embodiment_limits=rover_limits(),
    )
