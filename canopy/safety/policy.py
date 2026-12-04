"""Software estop only. Instinct owns driving."""

from __future__ import annotations

from canopy.types import ActuatorCommand


class SafetyPolicy:
    def __init__(self, config: dict | None = None) -> None:
        self.software_estop = bool((config or {}).get("software_estop", False))

    def set_software_estop(self, on: bool) -> None:
        self.software_estop = on

    def filter(self, cmd: ActuatorCommand) -> ActuatorCommand:
        if not self.software_estop:
            return cmd
        return ActuatorCommand(
            target_velocity=0.0,
            target_curvature=0.0,
            left_wheel=0.0 if cmd.left_wheel is not None else None,
            right_wheel=0.0 if cmd.right_wheel is not None else None,
        )
