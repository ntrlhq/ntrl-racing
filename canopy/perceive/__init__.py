"""Perception package — ego camera → WorldModel (Phase β)."""

from canopy.perceive.factory import create_perception
from canopy.perceive.fuse import apply_world_to_observation
from canopy.perceive.heuristic import HeuristicPerception
from canopy.perceive.provider import PerceptionProvider
from canopy.perceive.stub import StubWorldModel

__all__ = [
    "PerceptionProvider",
    "StubWorldModel",
    "HeuristicPerception",
    "create_perception",
    "apply_world_to_observation",
]
