"""Instinct demo logger — pilot samples for behavior cloning (Stage 1)."""

from __future__ import annotations

import base64
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from canopy.types import PathDot, Pose

_log = logging.getLogger(__name__)


class InstinctDemoLogger:
    """Append-only JSONL of teacher-labeled driving samples."""

    def __init__(self, path_template: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = path_template.replace("{timestamp}", ts)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")
        self.samples = 0

    @staticmethod
    def encode_image_jpeg(image: np.ndarray | None, *, quality: int = 70) -> str | None:
        if image is None or not isinstance(image, np.ndarray):
            return None
        try:
            from PIL import Image

            arr = image
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return None
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            _log.warning("demo image jpeg encode failed; row written without image", exc_info=True)
            return None

    def record(
        self,
        *,
        t: float,
        pose: Pose,
        throttle: float,
        steer: float,
        target_velocity: float,
        target_curvature: float,
        teacher_path: list[PathDot],
        teacher_drive: str,
        image: np.ndarray | None = None,
        vx: float = 0.0,
        omega: float = 0.0,
        ranges: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        jpeg_b64 = self.encode_image_jpeg(image)
        row: dict[str, Any] = {
            "t": t,
            "pose": asdict(pose),
            "odometry": {"vx": vx, "omega": omega},
            "ranges": ranges or {},
            "teleop": {"throttle": throttle, "steer": steer},
            "cmd": {
                "target_velocity": target_velocity,
                "target_curvature": target_curvature,
            },
            "teacher_path": [
                {"x": d.x, "y": d.y, "t": d.t} for d in teacher_path
            ],
            "teacher_drive": teacher_drive,
            "jpeg_b64": jpeg_b64,
            "image_hw": list(image.shape[:2]) if image is not None else None,
        }
        if extra:
            row.update(extra)
        self.write_row(row)

    def write_row(self, row: dict[str, Any]) -> None:
        """Append a pre-built row (e.g. buffered auto-train samples)."""
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()
        self.samples += 1

    def close(self) -> None:
        self._fh.close()
