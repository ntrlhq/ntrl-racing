"""Stub perception — empty world model (Phase α fallback)."""

from __future__ import annotations

from canopy.perceive.provider import PerceptionProvider
from canopy.types import Observation, WorldModel

__all__ = ["PerceptionProvider", "StubWorldModel"]


class StubWorldModel:
    async def init(self, config: dict) -> None:
        self._config = config

    async def process(self, obs: Observation) -> WorldModel:
        _ = obs
        return WorldModel(obstacles=[], source="stub", confidence=0.0)

    async def destroy(self) -> None:
        return None
