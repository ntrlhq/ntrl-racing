"""Multi-point summon — click queue, Instinct still sees one goal."""

from __future__ import annotations

import math

import pytest

from canopy.bridge.session import LiveSession


@pytest.mark.asyncio
async def test_append_keeps_current_goal_and_adds_next():
    session = LiveSession()
    await session.start()
    session.set_summon_goal(10.0, 2.0)
    session.set_summon_goal(18.0, 8.0, append=True)
    assert session.summon_goal is not None
    assert session.summon_goal.x == pytest.approx(10.0)
    assert len(session.summon_waypoints) == 2
    assert session.summon_waypoints[1].x == pytest.approx(18.0)


@pytest.mark.asyncio
async def test_shift_replace_drops_queue():
    session = LiveSession()
    await session.start()
    session.set_summon_goal(10.0, 2.0)
    session.set_summon_goal(18.0, 8.0, append=True)
    session.set_summon_goal(4.0, 4.0, append=False)
    assert len(session.summon_waypoints) == 1
    assert session.summon_goal is not None
    assert session.summon_goal.x == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_arrive_advances_to_next_waypoint():
    session = LiveSession()
    await session.start()
    session.set_summon_goal(session.world.pose.x + 0.2, session.world.pose.y)
    session.set_summon_goal(20.0, 20.0, append=True)
    session.driving = True
    await session.tick()
    assert not session.arrived
    assert session.summon_goal is not None
    assert session.summon_goal.x == pytest.approx(20.0)
    assert len(session.summon_waypoints) == 1


@pytest.mark.asyncio
async def test_last_waypoint_stops():
    session = LiveSession()
    await session.start()
    session.set_summon_goal(session.world.pose.x + 0.2, session.world.pose.y)
    session.driving = True
    await session.tick()
    assert session.arrived
    assert session.summon_goal is not None
    assert len(session.summon_waypoints) == 1


@pytest.mark.asyncio
async def test_scene_summon_goals_list():
    session = LiveSession()
    await session.start()
    session.apply_scene_dict(
        {
            "meta": {"name": "wp", "size": [40, 40]},
            "roads": [],
            "props": [],
            "npcs": [],
            "ego_spawn": {"x": 0, "y": 0, "theta": 0},
            "summon_goals": [
                {"x": 5.0, "y": 1.0},
                {"x": 9.0, "y": 4.0},
            ],
        }
    )
    assert [round(w.x, 1) for w in session.summon_waypoints] == [5.0, 9.0]


@pytest.mark.asyncio
async def test_session_builds_ego_guide_for_instinct():
    session = LiveSession()
    await session.start()
    ego = session.world.pose
    # Procedural spawn heading is random, so place the goal ahead in ego frame.
    c, s = math.cos(ego.theta), math.sin(ego.theta)
    session.set_summon_goal(ego.x + 10.0 * c - 8.0 * s, ego.y + 10.0 * s + 8.0 * c)
    dots = session._ego_guide(ego)
    assert len(dots) >= 5
    assert dots[0].x > 0


@pytest.mark.asyncio
async def test_roam_action_clears_summon_waypoints():
    session = LiveSession()
    await session.start()
    session.set_summon_goal(10.0, 5.0)
    session.queue_action("resume")
    assert session.mode == "roam"
    assert session.summon_goal is None
    assert session.summon_waypoints == []


@pytest.mark.asyncio
async def test_zeroed_teleop_after_stop_keeps_summon_mode():
    """HUD Stop sends stop + teleop(0,0) — zero input must not enter pilot mode."""
    session = LiveSession()
    await session.start()
    session.set_mode("summon")
    session.set_summon_goal(10.0, 2.0)
    session.driving = True
    session.request_stop()
    session.set_teleop(0.0, 0.0)
    assert session.mode == "summon"
    assert not session.driving
    assert session.summon_waypoints  # Start must be able to resume the trip


@pytest.mark.asyncio
async def test_nonzero_teleop_grabs_pilot_mode():
    session = LiveSession()
    await session.start()
    session.set_mode("summon")
    session.set_teleop(0.4, 0.0)
    assert session.mode == "pilot"
