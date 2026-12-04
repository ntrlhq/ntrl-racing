"""Mock embodiment for unit tests — no physics."""

from __future__ import annotations

from canopy.types import ActuatorCommand, Observation, Odometry, Pose


class MockEmbodiment:
    def __init__(self, pose: Pose | None = None) -> None:
        self._pose = pose or Pose(x=0.0, y=0.0, theta=0.0)
        self._last_cmd: ActuatorCommand | None = None
        self._estopped = False

    async def init(self, config: dict) -> None:
        spawn = config.get("spawn", {})
        if spawn:
            self._pose = Pose(
                x=float(spawn.get("x", 0.0)),
                y=float(spawn.get("y", 0.0)),
                theta=float(spawn.get("theta", 0.0)),
            )

    def read_pose(self) -> Pose:
        return self._pose

    def apply(self, cmd: ActuatorCommand) -> None:
        if self._estopped:
            self._last_cmd = ActuatorCommand()
            return
        self._last_cmd = cmd

    def estop(self) -> None:
        self._estopped = True
        self._last_cmd = ActuatorCommand()

    def build_observation(self, timestamp: float, *, reuse: Observation | None = None) -> Observation:
        return Observation(timestamp=timestamp, odometry=Odometry())

    @property
    def last_cmd(self) -> ActuatorCommand | None:
        return self._last_cmd
