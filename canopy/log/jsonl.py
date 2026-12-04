"""JSONL tick logger."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from canopy.types import ActuatorCommand, InstinctOutput, Pose


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, np.ndarray):
        return None  # skip images in v0 logs
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


class JsonlLogger:
    def __init__(self, path_template: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = path_template.replace("{timestamp}", ts)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def record(
        self,
        *,
        tick: int,
        t: float,
        pose: Pose,
        instinct_output: InstinctOutput | None,
        cmd: ActuatorCommand,
        extra: dict | None = None,
    ) -> None:
        row = {
            "tick": tick,
            "t": t,
            "pose": asdict(pose),
            "instinct_output": asdict(instinct_output) if instinct_output else None,
            "cmd": asdict(cmd),
        }
        if extra:
            row.update(extra)
        self._fh.write(json.dumps(row, default=_json_default) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
