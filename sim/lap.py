"""Lap timing for closed-circuit benchmarks.

A lap is only complete after the rover has made forward progress around the
whole centerline and is back on the start/finish line; driving the few metres
from spawn to the line does not count. The tracker is a scorer: it reads the
rover pose and never feeds anything back to Instinct.

Progress `s` is arc length along the centerline measured from the start/finish
line (negative while the rover is still behind it). Reversing lowers `s`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

WINDOW = 10  # samples searched either side of the last matched segment


@dataclass
class LapTracker:
    centerline: Sequence[Sequence[float]]
    half_width: float = 3.0
    carrot_m: float = 0.0  # >0: roll a Summon goal this far ahead along the centerline
    # filled in by __post_init__
    perimeter: float = field(init=False, default=0.0)
    s: float = field(init=False, default=0.0)
    s_max: float = field(init=False, default=0.0)
    lap_t: float | None = field(init=False, default=None)
    done_t: float | None = field(init=False, default=None)
    start_t: float | None = field(init=False, default=None)
    max_lateral: float = field(init=False, default=0.0)
    off_track_sec: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        pts = [(float(p[0]), float(p[1])) for p in self.centerline]
        if len(pts) < 3:
            raise ValueError("lap centerline needs at least 3 points")
        self._pts = pts
        self._n = len(pts)
        self._seg = [
            math.hypot(pts[(i + 1) % self._n][0] - pts[i][0], pts[(i + 1) % self._n][1] - pts[i][1])
            for i in range(self._n)
        ]
        self._arc = [0.0]
        for length in self._seg[:-1]:
            self._arc.append(self._arc[-1] + length)
        self.perimeter = sum(self._seg)
        self._idx: int | None = None
        self._prev_arc = 0.0
        self._prev_t: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LapTracker":
        return cls(centerline=data["centerline"], half_width=float(data.get("half_width", 3.0)),
            carrot_m=float(data.get("carrot_m", 0.0)),
        )

    def _project(self, x: float, y: float, candidates: Sequence[int]) -> tuple[int, float, float]:
        """Closest centerline segment among candidates → (index, arc position, lateral distance)."""
        best = (candidates[0], 0.0, float("inf"))
        for i in candidates:
            ax, ay = self._pts[i]
            bx, by = self._pts[(i + 1) % self._n]
            dx, dy = bx - ax, by - ay
            seg2 = dx * dx + dy * dy
            u = 0.0 if seg2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / seg2))
            d = math.hypot(x - (ax + u * dx), y - (ay + u * dy))
            if d < best[2]:
                best = (i, self._arc[i] + u * self._seg[i], d)
        return best

    def update(self, x: float, y: float, t: float) -> bool:
        """Feed the rover pose at sim time t. Returns True once the lap is complete."""
        if self.done_t is not None:
            return True
        if self._idx is None:
            idx, arc, lateral = self._project(x, y, range(self._n))
            # Spawn sits behind the line: map the arc position into (-P/2, P/2]
            self.s = arc - self.perimeter if arc > self.perimeter / 2.0 else arc
            self.s_max = self.s
        else:
            window = [(self._idx + k) % self._n for k in range(-WINDOW, WINDOW + 1)]
            idx, arc, lateral = self._project(x, y, window)
            delta = arc - self._prev_arc
            half = self.perimeter / 2.0
            if delta > half:
                delta -= self.perimeter
            elif delta < -half:
                delta += self.perimeter
            self.s += delta
        self._idx = idx
        self._prev_arc = arc
        self.s_max = max(self.s_max, self.s)

        self.max_lateral = max(self.max_lateral, lateral)
        if lateral > self.half_width and self._prev_t is not None:
            self.off_track_sec += max(0.0, t - self._prev_t)
        self._prev_t = t

        if self.start_t is None and self.s >= 0.0:
            self.start_t = t
        # epsilon: arc deltas accumulate float error, so exact >= can miss by ~1e-14
        if self.start_t is not None and self.s >= self.perimeter - 1e-9:
            self.lap_t = t - self.start_t
            self.done_t = t
            return True
        return False

    def line_ahead(self, count: int = 40) -> list[tuple[float, float]]:
        """Centerline points from the rover's current position forward — the
        general racing line. This is all the guidance a driver should get."""
        start = self._idx if self._idx is not None else 0
        return [self._pts[(start + k) % self._n] for k in range(count)]

    def carrot(self, ahead_m: float) -> tuple[float, float, float]:
        """Point `ahead_m` of arc length ahead of the rover along the centerline (x, y, heading).

        Wraps past the start/finish line, so the goal keeps moving ahead of a rover
        that is about to finish and never parks it short of the line.
        """
        arc = (self.s + ahead_m) % self.perimeter
        i = max(0, min(self._n - 1, int(self._bisect(arc))))
        ax, ay = self._pts[i]
        bx, by = self._pts[(i + 1) % self._n]
        u = 0.0 if self._seg[i] < 1e-9 else max(0.0, min(1.0, (arc - self._arc[i]) / self._seg[i]))
        return ax + u * (bx - ax), ay + u * (by - ay), math.atan2(by - ay, bx - ax)

    def _bisect(self, arc: float) -> int:
        lo, hi = 0, self._n - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._arc[mid] <= arc:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @property
    def progress(self) -> float:
        """Fraction of the lap covered, 0..1 (best forward progress reached)."""
        return max(0.0, min(1.0, self.s_max / self.perimeter)) if self.perimeter else 0.0
