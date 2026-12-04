from __future__ import annotations

import pytest

import canopy.runtime.loop as runtime_loop
from canopy.runtime.config import load_yaml
from sim.world import SimWorld
from tests.support import REPO_ROOT


@pytest.mark.parametrize("configured", [False, True])
def test_from_scenario_forwards_ground_dynamics(configured) -> None:
    config = {"ground_ops": True, "ground_turn_rate": 0.7, "rotation_speed": 128.0} if configured else {}
    world = SimWorld.from_scenario({}, config)
    assert world.ground_ops is configured
    assert world.ground_turn_rate == pytest.approx(0.7 if configured else 0.5)
    assert world.rotation_speed == pytest.approx(128.0 if configured else 0.0)


@pytest.mark.asyncio
async def test_run_loop_forwards_ground_dynamics(monkeypatch, tmp_path) -> None:
    config = load_yaml(REPO_ROOT / "configs" / "rc_rover.yaml")
    config["ground_ops"] = True
    config["ground_turn_rate"] = 0.7
    config["rotation_speed"] = 128.0
    config["instinct"] = {"provider": "placeholder", "rate_hz": 10}
    worlds = []
    original = SimWorld.from_config

    def capture(config):
        world = original(config)
        worlds.append(world)
        return world

    monkeypatch.setattr(runtime_loop.SimWorld, "from_config", staticmethod(capture))
    await runtime_loop.run_loop(config, duration_sec=0.0, realtime=False, log_path=str(tmp_path / "run.jsonl"))
    assert len(worlds) == 1
    assert worlds[0].ground_ops
    assert worlds[0].ground_turn_rate == pytest.approx(0.7)
    assert worlds[0].rotation_speed == pytest.approx(128.0)
