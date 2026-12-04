"""Per-tick telemetry frames for after-action review.

`TelemetryFrame` is one immutable snapshot of the ego vehicle.
`TelemetryLog` is a fixed-capacity ring buffer the session appends to
every tick — the WebSocket payload sent to the browser stays untouched,
so replay can run at full fidelity without increasing broadcast cost.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EgoSample:
    x: float
    y: float
    theta: float
    vx: float          # forward speed, m/s
    omega: float       # yaw rate, rad/s


@dataclass(frozen=True)
class TelemetryFrame:
    t: float
    platform: str
    mode: str
    driving: bool
    arrived: bool
    ego: EgoSample


@dataclass
class TelemetryLog:
    """Bounded history of `TelemetryFrame`s — the scrubber's data source."""

    capacity: int = 9000  # ~5 min at 30 Hz
    frames: deque = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.frames = deque(maxlen=self.capacity)

    def append(self, frame: TelemetryFrame) -> None:
        self.frames.append(frame)

    def clear(self) -> None:
        self.frames.clear()
