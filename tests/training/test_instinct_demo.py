"""Stage 1: teacher path from teleop + demo logger."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from canopy.instinct.teacher import drive_from_speed, teacher_path_from_teleop
from canopy.log.demo import InstinctDemoLogger
from canopy.types import Pose


def test_teacher_forward_path():
    path, drive, v, kappa = teacher_path_from_teleop(
        throttle=1.0,
        steer=0.0,
        max_speed=4.0,
        min_turn_radius=3.0,
    )
    assert drive in ("maintain", "accelerate")
    assert v > 0
    assert abs(kappa) < 1e-6
    assert len(path) == 10
    assert path[-1].x > path[0].x
    assert all(abs(d.y) < 0.05 for d in path)


def test_teacher_steers_and_reverse():
    path, drive, v, kappa = teacher_path_from_teleop(
        throttle=-0.5,
        steer=1.0,
        max_speed=4.0,
        min_turn_radius=3.0,
    )
    assert v < 0
    assert kappa != 0
    assert path[-1].x < 0 or abs(path[-1].y) > 0.05


def test_drive_from_speed_buckets():
    assert drive_from_speed(0.0) == "stop"
    assert drive_from_speed(0.4) == "crawl"
    assert drive_from_speed(1.5) == "maintain"
    assert drive_from_speed(3.5) == "accelerate"


def test_demo_logger_writes_jsonl(tmp_path: Path):
    log = InstinctDemoLogger(str(tmp_path / "demo_{timestamp}.jsonl"))
    img = np.zeros((45, 80, 3), dtype=np.uint8)
    img[20:30, 30:50] = (200, 40, 40)
    path, drive, v, k = teacher_path_from_teleop(
        throttle=0.8,
        steer=-0.2,
        max_speed=4.0,
        min_turn_radius=3.0,
    )
    log.record(
        t=1.0,
        pose=Pose(1.0, 2.0, 0.1),
        throttle=0.8,
        steer=-0.2,
        target_velocity=v,
        target_curvature=k,
        teacher_path=path,
        teacher_drive=drive,
        image=img,
        vx=1.0,
        omega=0.0,
    )
    log.close()
    assert log.samples == 1
    assert log.path.exists()
    row = json.loads(log.path.read_text(encoding="utf-8").strip())
    assert row["teacher_drive"] == drive
    assert len(row["teacher_path"]) == 10
    assert row["jpeg_b64"]
    assert row["teleop"]["throttle"] == pytest.approx(0.8)
