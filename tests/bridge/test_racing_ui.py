"""Racing sim wiring: generate_track scenes, lap scoring in state, /ui served."""

from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer

from canopy.bridge.server import create_app
from canopy.bridge.session import LiveSession
from sim.trackgen import TRACK_KINDS


@pytest.mark.asyncio
async def test_generate_track_installs_lap_scene() -> None:
    session = LiveSession()
    await session.start()
    payload = session.generate_track(11, "oval", pending=False)
    assert payload["type"] == "scene_sync"
    assert session.scene is not None
    assert session.lap_tracker is not None
    assert session.lap_tracker.perimeter > 50
    assert session.best_lap is None
    # wilds have no lap block
    session.generate_and_install(3, pending=False)
    assert session.lap_tracker is None


@pytest.mark.asyncio
async def test_state_carries_lap_and_completes_on_loop() -> None:
    session = LiveSession()
    await session.start()
    session.generate_track(7, "kidney", pending=False)
    session.set_mode("summon")
    session.set_driving(True)
    # drive the centerline: spawn behind the line, then the whole loop
    doc_lap = session.scene.raw["lap"]
    pts = [tuple(p) for p in doc_lap["centerline"]]
    from canopy.types import Pose

    session.world.set_pose(Pose(pts[-3][0], pts[-3][1], 0.0))
    state = await session.tick()
    assert state["lap"] is not None
    assert state["lap"]["progress"] < 1.0
    for i, (x, y) in enumerate(pts * 2):
        session.world.set_pose(Pose(x, y, 0.0))
        state = await session.tick()
        if state["lap"]["lap_t"] is not None:
            break
    assert state["lap"]["lap_t"] is not None
    assert session.best_lap is not None
    assert state["lap"]["best"] == session.best_lap


@pytest.mark.asyncio
async def test_generate_track_message_and_ui_served() -> None:
    app = create_app(token="tok")
    async with TestClient(TestServer(app)) as client:
        # /ui/ serves index.html directly (200) so ?ws=...&token=... stays intact
        r_root = await client.get("/ui/?ws=ws://127.0.0.1:8765/ws&token=tok", allow_redirects=False)
        assert r_root.status == 200
        root_body = await r_root.text()
        assert "NTRL" in root_body and "app.js" in root_body
        # /ui without trailing slash preserves query string on redirect
        r_noslash = await client.get("/ui?token=tok", allow_redirects=False)
        assert r_noslash.status == 302
        assert r_noslash.headers["Location"] == "/ui/?token=tok"
        # static UI — index served with the WS token injected (no query needed)
        r = await client.get("/ui/index.html")
        assert r.status == 200
        body = await r.text()
        assert "NTRL" in body and "app.js" in body
        assert "tok" in body and "__WS_TOKEN__" not in body
        r2 = await client.get("/ui/")
        assert r2.status == 200 and "tok" in await r2.text()
        # ws generate_track round-trip
        ws = await client.ws_connect("/ws?token=tok")
        await ws.send_json({"type": "hello", "scene": "procedural"})
        msg = await ws.receive_json()
        assert msg["type"] == "hello_ok"
        await ws.send_json({"type": "generate_track", "kind": "slalom", "seed": 13})
        seen = None
        for _ in range(10):
            msg = await ws.receive_json()
            # the hello may queue a procedural scene_sync first — skip it
            if msg.get("type") == "scene_sync" and (msg["scene"]["meta"]["name"] or "").startswith("track_"):
                seen = msg
                break
        assert seen is not None
        assert seen["scene"]["meta"]["name"] == "track_slalom_13"
        assert "lap" in seen["scene"]
        # bad kind → error event, not a crash
        await ws.send_json({"type": "generate_track", "kind": "nope"})
        for _ in range(5):
            msg = await ws.receive_json()
            if msg.get("type") == "event" and msg.get("name") == "error":
                break
        else:
            raise AssertionError("no error event for bad track kind")
        await ws.close()


def test_all_track_kinds_renderable_docs() -> None:
    from sim.trackgen import generate_track_doc

    for kind in TRACK_KINDS:
        doc = generate_track_doc(3, kind)
        assert len(doc["lap"]["centerline"]) > 10
        assert doc["props"] and doc["roads"]


@pytest.mark.asyncio
async def test_live_session_races_track_cleanly_without_stale_guide() -> None:
    """Clicking a track + Start in the live bridge sim drives a clean lap with
    the champion checkpoint (no stale start-line guide pulling it backward)."""
    session = LiveSession()
    await session.start()
    try:
        # rules brain for a deterministic clean lap — the learned champion is
        # evaluated by the lab, not here
        from canopy.instinct.factory import create_instinct

        session.instinct = create_instinct({"provider": "placeholder"})
        await session.instinct.init({})
        session.generate_track(11, "oval", pending=False)
        session.instinct.set_lanes(session.scene.lanes)
        # tracks are pure roam now — no summon point, guide is the racing line
        assert session.mode == "roam"
        session.set_driving(True)
        state = None
        for _ in range(1500):  # 30s at 50 Hz
            state = await session.tick()
            assert not session.world.collided
            # guide is the general racing line (centerline ahead), never empty on a track
            assert state["guide_path"], "racing-line guide must be present"
            if session.best_lap is not None:
                break
        assert session.best_lap is not None
        assert session.best_lap < 25.0
        assert state is not None and state["lap"]["lap_t"] == session.best_lap
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_live_session_learned_champion_races_random_circuit_with_ego_cam() -> None:
    """Learned champion drives an unseen random circuit cleanly in roam mode
    with real up-track ego camera frames and far compass hint (no 2.5 m rail)."""
    from canopy.sense.camera import render_ego_camera

    session = LiveSession()
    await session.start()
    try:
        session.generate_track(2002, "random", pending=False)
        assert session.mode == "roam"
        session.set_driving(True)
        max_off = 0.0
        for i in range(1800):  # 36s at 50 Hz
            if i % 5 == 0 and session.lap_tracker is not None:
                p = session.world.pose
                session.last_ego_image = render_ego_camera(
                    p,
                    centerline=session.lap_tracker._pts,
                    half_width=session.lap_tracker.half_width,
                    obstacles=session.world.obstacles,
                    size=128,
                )
                session.last_ego_frame_t = session.sim_t
                session.has_ego_frame = True
            await session.tick()
            assert not session.world.collided
            if session.lap_tracker is not None:
                max_off = max(max_off, session.lap_tracker.off_track_sec)
            if session.best_lap is not None:
                break
        assert session.best_lap is not None
        assert session.best_lap < 26.0
        assert max_off < 1.0
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_champion_uses_ego_camera_pixels() -> None:
    """Vision ablation: real camera frames must meaningfully change predicted
    path vs blanked-out zero frames (proving the CNN is actually driving)."""
    import math
    import numpy as np

    from canopy.sense.camera import render_ego_camera
    from canopy.types import InstinctInput, Observation, Odometry, PathDot, Pose, RoamMission

    session = LiveSession()
    await session.start()
    try:
        session.generate_track(13, "slalom", pending=False)
        assert session.lap_tracker is not None
        lt = session.lap_tracker
        pts = lt._pts
        diffs = []
        for i in range(0, len(pts), 6):
            p0, p1 = pts[i], pts[(i + 1) % len(pts)]
            th = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            pose = Pose(p0[0], p0[1], th)
            lt.update(pose.x, pose.y, 0.0)
            cx, cy, _ = lt.carrot(lt.carrot_m)
            dx, dy = cx - pose.x, cy - pose.y
            c, s = math.cos(th), math.sin(th)
            guide = [PathDot(x=c * dx + s * dy, y=-s * dx + c * dy, t=1.0)]
            img = render_ego_camera(pose, centerline=pts, half_width=lt.half_width)
            obs_real = Observation(timestamp=0.0, image=img, odometry=Odometry(3.5, 0.0))
            obs_zero = Observation(timestamp=0.0, image=np.zeros_like(img), odometry=Odometry(3.5, 0.0))
            o1 = await session.instinct.infer(
                InstinctInput(
                    observation=obs_real,
                    pose=pose,
                    mission=RoamMission(),
                    embodiment_limits=session.limits,
                    guide=guide,
                )
            )
            o2 = await session.instinct.infer(
                InstinctInput(
                    observation=obs_zero,
                    pose=pose,
                    mission=RoamMission(),
                    embodiment_limits=session.limits,
                    guide=guide,
                )
            )
            diffs.append(max(abs(a.y - b.y) for a, b in zip(o1.path, o2.path)))
        assert float(np.mean(diffs)) > 0.08, f"CNN sensitivity too low: {float(np.mean(diffs)):.4f}m"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_multi_ugv_ws_and_live_race() -> None:
    """set_ugv_count spawns N grid-started UGVs and all race cleanly on oval_a."""
    app = create_app(token="tok")
    async with TestClient(TestServer(app)) as client:
        ws = await client.ws_connect("/ws?token=tok")
        await ws.send_json({"type": "hello", "scene": "procedural"})
        await ws.receive_json()
        await ws.send_json({"type": "generate_track", "kind": "oval", "seed": 11})
        await ws.send_json({"type": "set_ugv_count", "count": 4})
        seen_ugv_evt = False
        for _ in range(10):
            msg = await ws.receive_json()
            if msg.get("type") == "event" and msg.get("name") == "ugvs":
                seen_ugv_evt = True
                assert "4" in msg.get("detail", "")
                break
        assert seen_ugv_evt
        await ws.close()

    session = LiveSession()
    await session.start()
    try:
        session.set_ugv_count(4)
        session.generate_track(11, "oval", pending=False)
        assert len(session.rivals) == 3
        session.set_driving(True)
        st = None
        for _ in range(1800):
            st = await session.tick()
            if all(u["laps"] >= 1 for u in st["ugvs"]):
                break
        assert st is not None
        assert st["ugv_count"] == 4
        assert len(st["ugvs"]) == 4
        assert all(u["laps"] >= 1 and not u["collided"] for u in st["ugvs"])
    finally:
        await session.close()

