"""Pilot curriculum — human drives auto-train-style Summon goals."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from canopy.bridge.session import LiveSession
from canopy.train.auto_eval import PilotCurriculumState
from canopy.types import Pose


def test_pilot_curriculum_defaults():
    pc = PilotCurriculumState()
    assert pc.active is False
    assert pc.episodes_total == 10
    assert pc.procedural is True


@pytest.mark.asyncio
async def test_pilot_curriculum_places_goal_and_stays_pilot(tmp_path: Path):
    session = LiveSession()
    await session.start()
    # Redirect demos into tmp
    if session.demo_logger is not None:
        session.demo_logger.close()
    from canopy.log.demo import InstinctDemoLogger

    session.demo_logger = InstinctDemoLogger(str(tmp_path / "demo_{timestamp}.jsonl"))
    session.start_pilot_curriculum(episodes=2, max_episode_sec=30.0)
    assert session.pilot_curriculum.active
    assert session.mode == "pilot"
    assert session.driving
    assert session.summon_goal is not None
    goal = session.summon_goal
    d = math.hypot(goal.x - session.world.pose.x, goal.y - session.world.pose.y)
    assert d >= 7.0

    # Teleport onto goal → arrive this tick → advance episode
    session.world.set_pose(Pose(goal.x, goal.y, goal.theta))
    await session.tick()
    assert session.pilot_curriculum.successes >= 1


@pytest.mark.asyncio
async def test_pilot_curriculum_stop_clears_goal():
    session = LiveSession()
    await session.start()
    session.start_pilot_curriculum(episodes=5)
    assert session.summon_goal is not None
    session.stop_pilot_curriculum()
    assert not session.pilot_curriculum.active
    assert session.summon_goal is None
    assert not session.driving
    assert session.pilot_curriculum.status.startswith("stopped")


@pytest.mark.asyncio
async def test_pilot_curriculum_keeps_teleop_across_episodes():
    """Held W must survive respawn — client only resends teleop on change."""
    session = LiveSession()
    await session.start()
    session.start_pilot_curriculum(episodes=3, max_episode_sec=30.0)
    session.set_teleop(0.8, -0.2)
    goal = session.summon_goal
    assert goal is not None
    session.world.set_pose(Pose(goal.x, goal.y, goal.theta))
    await session.tick()
    assert session.pilot_curriculum.successes == 1
    assert session.pilot_curriculum.active
    assert session.teleop_throttle == pytest.approx(0.8)
    assert session.teleop_steer == pytest.approx(-0.2)
    assert session.driving


@pytest.mark.asyncio
async def test_pilot_curriculum_generates_a_world_each_episode():
    session = LiveSession()
    await session.start()
    session.start_pilot_curriculum(episodes=2, max_episode_sec=30.0)
    assert session.pilot_curriculum.procedural
    assert session.scene is not None
    assert session.scene.name.startswith("wilds_")
    assert session.scene.heightmap is not None
    assert session.scene.worldgen_seed is not None
    assert session.summon_goal is not None
    seed1 = session.pilot_curriculum.last_seed
    name1 = session.scene.name
    goal = session.summon_goal
    session.world.set_pose(Pose(goal.x, goal.y, goal.theta))
    await session.tick()
    assert session.pilot_curriculum.active
    assert session.pilot_curriculum.last_seed != seed1
    assert session.scene.name.startswith("wilds_")
    assert session.scene.name != name1
    assert session.pending_scene_sync is not None
