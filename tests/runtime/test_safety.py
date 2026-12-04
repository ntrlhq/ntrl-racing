"""SafetyPolicy — software estop zeros; otherwise Instinct's command passes."""

from __future__ import annotations

import pytest

from canopy.safety.policy import SafetyPolicy
from canopy.types import ActuatorCommand


def test_passes_command_through():
    safety = SafetyPolicy()
    cmd = ActuatorCommand(target_velocity=0.8, target_curvature=0.1)
    filtered = safety.filter(cmd)
    assert filtered is cmd


def test_software_estop():
    safety = SafetyPolicy()
    safety.set_software_estop(True)
    cmd = ActuatorCommand(target_velocity=0.8, left_wheel=0.4, right_wheel=0.4)
    filtered = safety.filter(cmd)
    assert filtered.target_velocity == 0.0
    assert filtered.target_curvature == 0.0
    assert filtered.left_wheel == 0.0
    assert filtered.right_wheel == 0.0


def test_software_estop_zeroes_planar_command() -> None:
    safety = SafetyPolicy()
    safety.set_software_estop(True)

    filtered = safety.filter(ActuatorCommand(target_velocity=3.0, target_curvature=0.5))

    assert filtered.target_velocity == pytest.approx(0.0)
    assert filtered.target_curvature == pytest.approx(0.0)


def test_software_estop_clears():
    safety = SafetyPolicy()
    safety.set_software_estop(True)
    safety.set_software_estop(False)
    cmd = ActuatorCommand(target_velocity=0.8)
    assert safety.filter(cmd).target_velocity == 0.8
