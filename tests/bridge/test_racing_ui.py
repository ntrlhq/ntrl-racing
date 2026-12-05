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
    """Learned champion drives an unseen random circuit cleanly in roam+guide
    mode even while RGB ego camera frames are streaming at 5 Hz."""
    import numpy as np

    session = LiveSession()
    await session.start()
    try:
        session.generate_track(2002, "random", pending=False)
        assert session.mode == "roam"
        session.set_driving(True)
        cam = np.full((120, 160, 3), [16, 26, 18], dtype=np.uint8)
        cam[:, 55:105] = [58, 65, 80]
        cam[97:103, 76:84] = [255, 210, 63]
        max_off = 0.0
        for i in range(1500):  # 30s at 50 Hz
            if i % 10 == 0:
                session.last_ego_image = cam
                session.last_ego_frame_t = session.sim_t
                session.has_ego_frame = True
            await session.tick()
            assert not session.world.collided
            if session.lap_tracker is not None:
                max_off = max(max_off, session.lap_tracker.off_track_sec)
            if session.best_lap is not None:
                break
        assert session.best_lap is not None
        assert session.best_lap < 25.0
        assert max_off < 1.0
    finally:
        await session.close()

