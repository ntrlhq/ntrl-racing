"""Build a PerceptionProvider from config."""

from __future__ import annotations

from typing import Any

from canopy.perceive.heuristic import HeuristicPerception
from canopy.perceive.stub import StubWorldModel


def create_perception(config: dict[str, Any] | None = None):
    """``provider``: stub | heuristic | auto (default stub — lidar owns ranges)."""
    cfg = config or {}
    name = str(cfg.get("provider", "auto")).lower()
    if name == "heuristic":
        return HeuristicPerception()
    if name in ("stub", "auto"):
        return StubWorldModel()
    raise ValueError(f"unknown perception provider {name!r}")
