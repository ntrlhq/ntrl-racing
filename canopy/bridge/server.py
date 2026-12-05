"""WebSocket bridge between Canopy and the Canopy Command ego sim."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import secrets
import webbrowser
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

from aiohttp import WSMsgType, web

from canopy.bridge.session import PLATFORM_CONFIGS, LiveSession

_log = logging.getLogger(__name__)
# In-repo racing sim UI (web/), served by this bridge at /ui/.
WEB_DIR = Path(__file__).resolve().parents[2] / "web"
UI_PATH = "/ui/"

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_WILDCARD_BINDS = frozenset({"", "0.0.0.0", "::"})
# Each auto-train / pilot episode is up to several minutes of sim time;
# a client must not be able to queue an effectively unbounded run.
MAX_EPISODES = 200


async def _index(request: web.Request) -> web.Response:
    return web.Response(
        text=(
            "NTRL Racing bridge. Open the racing sim at /ui/ with the URL "
            "`ntrl-racing test` printed.\n"
        ),
        content_type="text/plain",
    )


async def _ws_handler(request: web.Request) -> web.WebSocketResponse:
    if not _origin_allowed(request, request.app["allowed_origins"]):
        raise web.HTTPForbidden(text="origin not allowed")
    if not _token_valid(request.query.get("token"), request.app["token"]):
        raise web.HTTPForbidden(text="missing or invalid token")
    session: LiveSession = request.app["session"]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    request.app["clients"].add(ws)

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data, parse_constant=_reject_constant)
                except ValueError:
                    continue
                # Valid JSON but not a message object — drop, don't crash the handler
                if not isinstance(data, dict):
                    continue
                await _handle_client(session, ws, data)
            elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                break
    finally:
        request.app["clients"].discard(ws)
    return ws


def _reject_constant(value: str) -> Any:
    """json.loads accepts NaN/Infinity by default — they poison sim state and
    re-serialize as non-standard JSON the browser can't parse."""
    raise ValueError(f"non-standard JSON constant {value!r}")


async def _handle_client(session: LiveSession, ws: web.WebSocketResponse, data: dict[str, Any]) -> None:
    # Ego frames are high-rate and decode-heavy: JPEG decode runs on a thread
    # and must never hold the sim lock.
    if data.get("type") == "ego_frame":
        frame = data.get("jpeg_b64") or data.get("frame") or ""
        agent = data.get("agent")
        if isinstance(frame, str):
            await session.set_ego_frame(
                frame, agent_id=agent if isinstance(agent, str) else None
            )
        return
    # Serialize mutations against tick so mid-await scene/mode swaps cannot
    # apply a command inferred for the previous world. Replies are buffered
    # and sent after the lock drops so a stalled client can't back-pressure
    # the sim loop.
    replies: list[dict[str, Any]] = []
    async with session._lock:
        try:
            await _handle_client_unlocked(session, replies.append, data)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            # A malformed message must not kill the WS loop or sim
            replies.append(
                {
                    "type": "event",
                    "name": "error",
                    "detail": f"bad {data.get('type')!r} message: {exc}",
                }
            )
    for reply in replies:
        try:
            await ws.send_json(reply, dumps=_strict_dumps)
        except (ConnectionError, RuntimeError, ValueError):
            return


def _strict_dumps(obj: Any) -> str:
    """Refuse to emit NaN/Infinity — invalid strict JSON the browser drops."""
    return json.dumps(obj, allow_nan=False)


async def _handle_client_unlocked(
    session: LiveSession, send: Callable[[dict[str, Any]], None], data: dict[str, Any]
) -> None:
    typ = data.get("type")
    if typ == "hello":
        if session.scene is None:
            await session.load_scene_name(str(data.get("scene") or "procedural"))
        send(
            {
                "type": "hello_ok",
                "scene_name": session.scene.name if session.scene else "procedural",
            }
        )
        sync = session.scene_sync_payload()
        if sync:
            send(sync)
    elif typ == "sim_speed":
        session.set_sim_speed(data["factor"])
    elif typ == "load_scene":
        await session.load_scene_name(str(data.get("name") or "procedural"))
        send({"type": "event", "name": "scene_loaded", "detail": session.scene.name if session.scene else ""})
        sync = session.scene_sync_payload()
        if sync:
            send(sync)
    elif typ == "generate_world":
        seed = data.get("seed")
        try:
            seed_i = int(seed) if seed is not None else None
        except (TypeError, ValueError):
            seed_i = None
        if session.auto_train.active:
            session.stop_auto_train()
        if session.pilot_curriculum.active:
            session.stop_pilot_curriculum()
        size_raw = data.get("size")
        size_t: tuple[float, float] | None = None
        if isinstance(size_raw, (list, tuple)) and len(size_raw) == 2:
            try:
                size_t = (float(size_raw[0]), float(size_raw[1]))
            except (TypeError, ValueError):
                size_t = None
            if size_t is not None and not all(math.isfinite(d) for d in size_t):
                size_t = None
        payload = session.generate_and_install(seed_i, size=size_t, pending=False)
        send(payload)
    elif typ == "generate_track":
        from sim.trackgen import TRACK_KINDS

        kind = str(data.get("kind") or "oval")
        if kind not in TRACK_KINDS:
            raise ValueError(f"unknown track kind {kind!r}")
        seed = data.get("seed")
        try:
            seed_i = int(seed) if seed is not None else None
        except (TypeError, ValueError):
            seed_i = None
        if session.auto_train.active:
            session.stop_auto_train()
        if session.pilot_curriculum.active:
            session.stop_pilot_curriculum()
        payload = session.generate_track(seed_i, kind, pending=False)
        send(payload)
        send({"type": "event", "name": "track", "detail": f"{kind} seed={payload.get('seed')}"})
    elif typ == "set_ugv_count":
        n = session.set_ugv_count(int(data.get("count", 1)))
        send({"type": "event", "name": "ugvs", "detail": f"{n} UGV{'s' if n != 1 else ''}"})
    elif typ == "edit_scene":
        scene = data.get("scene")
        if isinstance(scene, dict):
            session.apply_scene_dict(scene)
    elif typ == "set_mode":
        mode = data.get("mode", "roam")
        if mode in ("roam", "summon", "idle", "pilot"):
            session.set_mode(mode)
    elif typ == "teleop":
        throttle = float(data.get("throttle", 0.0))
        steer = float(data.get("steer", 0.0))
        if math.isfinite(throttle) and math.isfinite(steer):
            session.set_teleop(throttle, steer)
    elif typ == "start":
        session.set_driving(True)
        if session.mode == "idle":
            session.set_mode("roam")
    elif typ == "stop":
        session.request_stop()
    elif typ == "action":
        action = data.get("action")
        if action:
            session.queue_action(action)
    elif typ == "summon_goal":
        gx, gy = float(data["x"]), float(data["y"])
        if math.isfinite(gx) and math.isfinite(gy):
            session.set_summon_goal(gx, gy, append=bool(data.get("append")))
    elif typ == "set_platform":
        platform = str(data.get("platform") or "")
        if platform in PLATFORM_CONFIGS:
            await session.set_platform(platform)
            send({"type": "event", "name": "platform", "detail": platform})
            sync = session.scene_sync_payload()
            if sync:
                send(sync)
    elif typ == "spawn_ego":
        session.spawn_ego()
    elif typ == "instinct_source":
        src = session.set_instinct_source(str(data.get("source", "instinct")))
        send({"type": "event", "name": "instinct_source", "detail": src})
    elif typ == "instinct_sense":
        sense = session.set_instinct_sense(str(data.get("sense", "camera")))
        send({"type": "event", "name": "instinct_sense", "detail": sense})
    elif typ == "auto_train_start":
        train_scene = str(
            data.get("scene")
            or (session.config.get("auto_train", {}) or {}).get("scene")
            or "procedural"
        ).strip()
        procedural = train_scene in ("", "procedural", "wilds", "generated")
        if not procedural and (session.scene is None or session.scene.name != train_scene):
            await session.load_scene_name(train_scene)
        session.start_auto_train(
            episodes=_episodes(data),
            max_episode_sec=max(1.0, float(data.get("max_episode_sec", 40))),
            save_successes=bool(data.get("save_successes", True)),
            retrain_after=bool(data.get("retrain_after", False)),
            force_source=str(data.get("force_source", "instinct")),
            procedural=procedural,
        )
        send(
            {"type": "event", "name": "auto_train", "detail": session.auto_train.status}
        )
    elif typ == "auto_train_stop":
        session.stop_auto_train()
        send(
            {"type": "event", "name": "auto_train", "detail": session.auto_train.status}
        )
    elif typ == "pilot_curriculum_start":
        train_scene = str(
            data.get("scene")
            or (session.config.get("auto_train", {}) or {}).get("scene")
            or "procedural"
        ).strip()
        procedural = train_scene in ("", "procedural", "wilds", "generated")
        if not procedural and (session.scene is None or session.scene.name != train_scene):
            await session.load_scene_name(train_scene)
        session.start_pilot_curriculum(
            episodes=_episodes(data),
            max_episode_sec=max(1.0, float(data.get("max_episode_sec", 40))),
            procedural=procedural,
        )
        send(
            {
                "type": "event",
                "name": "pilot_curriculum",
                "detail": session.pilot_curriculum.status,
            }
        )
    elif typ == "pilot_curriculum_stop":
        session.stop_pilot_curriculum()
        send(
            {
                "type": "event",
                "name": "pilot_curriculum",
                "detail": session.pilot_curriculum.status,
            }
        )


def _episodes(data: dict[str, Any]) -> int:
    return min(MAX_EPISODES, max(1, int(data.get("episodes", 10))))


async def _broadcast_loop(app: web.Application) -> None:
    session: LiveSession = app["session"]
    ui_accum = 1.0
    ui_dt = 1.0 / 20.0
    while True:
        t0 = asyncio.get_running_loop().time()
        advanced = 0.0
        try:
            # A tick exception must not kill the only task that advances and
            # broadcasts the world — log, tell the clients, keep simming.
            state, advanced = await session.tick_wall()
            sync = session.pop_scene_sync()
            ui_accum += session.dt
            send = sync is not None or ui_accum >= ui_dt
            if send:
                ui_accum = 0.0
                state["events"] = session.pop_events()
                dead: list[web.WebSocketResponse] = []
                for ws in list(app["clients"]):
                    if ws.closed:
                        dead.append(ws)
                        continue
                    try:
                        if sync:
                            await ws.send_json(sync, dumps=_strict_dumps)
                        await ws.send_json(state, dumps=_strict_dumps)
                    except (ConnectionError, RuntimeError):
                        # A client that dropped mid-send must not stall the sim loop
                        dead.append(ws)
                for ws in dead:
                    app["clients"].discard(ws)
        except Exception:
            _log.exception("session tick failed")
            try:
                session._emit_event("error", "sim tick error — see server log")
            except Exception:
                pass
        remain = session.dt - (asyncio.get_running_loop().time() - t0)
        await asyncio.sleep(remain if remain > 0 else 0)
        session.record_sim_speed(asyncio.get_running_loop().time() - t0, advanced)


async def _on_startup(app: web.Application) -> None:
    session: LiveSession = app["session"]
    await session.start(app["scene_name"])
    app["broadcast_task"] = asyncio.create_task(_broadcast_loop(app))


async def _on_cleanup(app: web.Application) -> None:
    task = app.get("broadcast_task")
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    session: LiveSession = app["session"]
    await session.close()


def _origin_allowed(request: web.Request, allowed: frozenset[str]) -> bool:
    """Exact-match allowlist. A missing Origin (non-browser client) passes
    here and is gated by the token instead; the request Host is never
    trusted, since a DNS-rebinding page controls both Origin and Host."""
    origin = request.headers.get("Origin")
    if origin is None:
        return True
    if "*" in allowed:
        return True
    return origin.rstrip("/").lower() in allowed


def _token_valid(given: str | None, expected: str) -> bool:
    return bool(given) and hmac.compare_digest(given.encode(), expected.encode())


def _request_hostname(request: web.Request) -> str | None:
    raw = request.headers.get("Host")
    if not raw:
        return None
    raw = raw.strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return None
        rest = raw[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return None
        return raw[1:end]
    name, sep, port = raw.rpartition(":")
    if sep and port.isdigit():
        return name
    return raw if ":" not in raw else None


@web.middleware
async def _host_guard(request: web.Request, handler: Callable[..., Any]) -> web.StreamResponse:
    # DNS rebinding: the attacker's name resolves to us, but the browser
    # still sends its own name as Host. Reject anything not allowlisted.
    if _request_hostname(request) not in request.app["allowed_hosts"]:
        raise web.HTTPForbidden(text="host not allowed")
    return await handler(request)


def _normalize_host(host: str) -> str:
    return host.strip().lower().strip("[]")


def default_allowed_hosts(host: str) -> set[str]:
    hosts = set(LOOPBACK_HOSTS)
    if _normalize_host(host) not in _WILDCARD_BINDS:
        hosts.add(_normalize_host(host))
    extra = os.environ.get("CANOPY_ALLOWED_HOSTS", "")
    hosts.update(_normalize_host(h) for h in extra.split(",") if h.strip())
    return hosts


def default_allowed_origins(host: str, port: int) -> set[str]:
    origins = {
        f"http://localhost:{port}",
        f"http://127.0.0.1:{port}",
        f"http://[::1]:{port}",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
    if _normalize_host(host) not in _WILDCARD_BINDS:
        origins.add(f"http://{_url_host(host)}:{port}")
    extra = os.environ.get("CANOPY_WS_ORIGINS", "")
    origins.update(origin.strip() for origin in extra.split(",") if origin.strip())
    return origins


def _url_host(host: str) -> str:
    host = _normalize_host(host)
    return f"[{host}]" if ":" in host else host


def create_app(
    scene_name: str = "procedural",
    *,
    allowed_origins: Iterable[str] | None = None,
    allowed_hosts: Iterable[str] | None = None,
    token: str | None = None,
) -> web.Application:
    app = web.Application(middlewares=[_host_guard])
    app["session"] = LiveSession()
    app["clients"] = set()
    app["scene_name"] = scene_name
    app["allowed_origins"] = frozenset(
        origin.rstrip("/").lower() for origin in allowed_origins or ()
    )
    app["allowed_hosts"] = frozenset(
        _normalize_host(h) for h in (LOOPBACK_HOSTS if allowed_hosts is None else allowed_hosts)
    )
    app["token"] = token or secrets.token_urlsafe(32)
    app.router.add_get("/", _index)
    app.router.add_get("/ws", _ws_handler)
    if WEB_DIR.is_dir():

        async def _ui_index(request: web.Request) -> web.Response:
            # Inject the per-launch WS token so opening /ui/ directly (no query
            # string) still connects; /ws itself still rejects tokenless clients.
            html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
            html = html.replace("__WS_TOKEN__", request.app["token"])
            return web.Response(text=html, content_type="text/html")

        async def _ui_slash(request: web.Request) -> web.StreamResponse:
            qs = f"?{request.query_string}" if request.query_string else ""
            raise web.HTTPFound(UI_PATH + qs)

        app.router.add_get(UI_PATH.rstrip("/"), _ui_slash)
        app.router.add_get(UI_PATH, _ui_index)
        app.router.add_get(UI_PATH + "index.html", _ui_index)
        app.router.add_static(UI_PATH, WEB_DIR, show_index=False)
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    return app


async def run_bridge(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    scene: str = "procedural",
    open_browser: bool = True,
    token: str | None = None,
) -> None:
    app = create_app(
        scene_name=scene,
        allowed_origins=default_allowed_origins(host, port),
        allowed_hosts=default_allowed_hosts(host),
        token=token or os.environ.get("CANOPY_WS_TOKEN") or None,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    ui_host = "127.0.0.1" if _normalize_host(host) in _WILDCARD_BINDS else _url_host(host)
    ws_url = f"ws://{ui_host}:{port}/ws"
    print(f"ntrl-racing bridge on {ws_url}")
    url = f"http://{ui_host}:{port}{UI_PATH}?ws={ws_url}&token={quote(app['token'], safe='')}"
    print(f"racing sim: {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await runner.cleanup()


def main_sync(scene: str = "procedural", open_browser: bool = True) -> None:
    asyncio.run(run_bridge(scene=scene, open_browser=open_browser))
