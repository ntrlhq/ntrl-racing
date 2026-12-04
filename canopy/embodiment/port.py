"""EmbodimentPort protocol."""

from __future__ import annotations

from typing import Protocol

from canopy.types import ActuatorCommand, Observation, Pose


class EmbodimentPort(Protocol):
    async def init(self, config: dict) -> None: ...

    def read_pose(self) -> Pose: ...

    def apply(self, cmd: ActuatorCommand) -> None: ...

    def estop(self) -> None: ...

    def build_observation(self, timestamp: float, *, reuse: Observation | None = None) -> Observation: ...
