"""Sim-backed embodiment — wraps sim world physics."""

from __future__ import annotations

from canopy.types import ActuatorCommand, Observation, Odometry, Pose
from sim.world import SimWorld


class SimEmbodiment:
    """2D differential-drive embodiment driven by SimWorld."""

    def __init__(self, world: SimWorld | None = None) -> None:
        self._world = world
        self._estopped = False
        self._dt = 1.0 / 50.0

    async def init(self, config: dict) -> None:
        self._dt = float(config.get("dt", self._dt))
        if self._world is None:
            from sim.world import SimWorld

            self._world = SimWorld.from_config(config)
        spawn = config.get("spawn")
        if spawn:
            self._world.set_pose(
                Pose(
                    x=float(spawn.get("x", 0.0)),
                    y=float(spawn.get("y", 0.0)),
                    theta=float(spawn.get("theta", 0.0)),
                )
            )

    @property
    def world(self) -> SimWorld:
        assert self._world is not None
        return self._world

    def read_pose(self) -> Pose:
        return self.world.pose

    def apply(self, cmd: ActuatorCommand) -> None:
        if self._estopped:
            self.world.step(ActuatorCommand(), self._dt)
            return
        self.world.step(cmd, self._dt)

    def estop(self) -> None:
        # Just latch — the next apply() already steps a zero command
        self._estopped = True

    def build_observation(self, timestamp: float, *, reuse: Observation | None = None) -> Observation:
        vx, omega = self.world.velocity
        odom = Odometry(vx=vx, vy=0.0, omega=omega)
        if reuse is not None:
            return Observation(
                timestamp=timestamp,
                odometry=odom,
                obstacle_range_ahead=reuse.obstacle_range_ahead,
                obstacle_range_left=reuse.obstacle_range_left,
                obstacle_range_right=reuse.obstacle_range_right,
                soft_range_ahead=reuse.soft_range_ahead,
                soft_range_left=reuse.soft_range_left,
                soft_range_right=reuse.soft_range_right,
            )
        r = self.world.range_bundle(corridor_half_width=0.75, flank=1.6)
        return Observation(
            timestamp=timestamp,
            odometry=odom,
            **r,
        )
