"""Fuse WorldModel ranges into Observation for Instinct."""

from __future__ import annotations

from dataclasses import replace

from canopy.types import Observation, WorldModel

# Vision must be at least this confident to affect Instinct ranges
DEFAULT_MIN_VISION_CONF = 0.45


def _conservative_range(gt: float | None, vision: float | None) -> float | None:
    """Never let vision *clear* a closer GT obstacle — take the nearer (safer) range."""
    if vision is None:
        return gt
    if gt is None:
        return vision
    return min(gt, vision)


def apply_world_to_observation(
    obs: Observation,
    world: WorldModel,
    *,
    prefer_vision: bool = True,
    min_confidence: float = DEFAULT_MIN_VISION_CONF,
) -> Observation:
    """Merge vision into GT ranges without allowing unsafe clears.

    Hard and soft ranges stay separate: soft (cones) never inflate hard stop
    ranges; Canopy does not estop on soft alone.
    """
    if not prefer_vision or world.source == "stub":
        return obs
    if world.confidence < min_confidence:
        return obs
    has_any = any(
        v is not None
        for v in (
            world.range_ahead,
            world.range_left,
            world.range_right,
            world.soft_range_ahead,
            world.soft_range_left,
            world.soft_range_right,
        )
    )
    if not has_any:
        return obs

    return replace(
        obs,
        obstacle_range_ahead=_conservative_range(obs.obstacle_range_ahead, world.range_ahead),
        obstacle_range_left=_conservative_range(obs.obstacle_range_left, world.range_left),
        obstacle_range_right=_conservative_range(obs.obstacle_range_right, world.range_right),
        soft_range_ahead=_conservative_range(obs.soft_range_ahead, world.soft_range_ahead),
        soft_range_left=_conservative_range(obs.soft_range_left, world.soft_range_left),
        soft_range_right=_conservative_range(obs.soft_range_right, world.soft_range_right),
    )
