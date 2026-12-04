from __future__ import annotations

from aiohttp import WSMsgType
from aiohttp.client_exceptions import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
import pytest

from canopy.bridge.server import (
    MAX_EPISODES,
    _episodes,
    create_app,
    default_allowed_hosts,
    default_allowed_origins,
)

TOKEN = "test-token"


async def _connect_and_receive(
    client: TestClient, *, origin: str | None = None, token: str | None = TOKEN
) -> None:
    headers = {"Origin": origin} if origin is not None else None
    params = {"token": token} if token is not None else None
    ws = await client.ws_connect("/ws", headers=headers, params=params)
    try:
        await ws.send_json({"type": "hello"})
        for _ in range(4):
            msg = await ws.receive()
            if msg.type != WSMsgType.TEXT:
                continue
            if msg.json().get("type") in {"state", "scene_sync"}:
                return
        raise AssertionError("bridge did not send a state or scene message")
    finally:
        await ws.close()


async def _handshake_status(
    client: TestClient, *, headers: dict[str, str] | None = None, token: str | None = TOKEN
) -> int:
    params = {"token": token} if token is not None else None
    with pytest.raises(WSServerHandshakeError) as exc_info:
        await client.ws_connect("/ws", headers=headers, params=params)
    return exc_info.value.status


@pytest.mark.asyncio
async def test_allowed_origin_can_connect() -> None:
    app = create_app(allowed_origins={"http://good.example"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        await _connect_and_receive(client, origin="http://good.example/")


@pytest.mark.asyncio
async def test_disallowed_origin_is_rejected() -> None:
    app = create_app(allowed_origins={"http://good.example"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        status = await _handshake_status(client, headers={"Origin": "http://evil.example"})
        assert status == 403


@pytest.mark.asyncio
async def test_dns_rebinding_origin_and_host_are_rejected() -> None:
    # Rebound page: Origin and Host both name the attacker's domain.
    app = create_app(allowed_origins={"http://127.0.0.1:8765"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        headers = {"Origin": "http://evil.example:8765", "Host": "evil.example:8765"}
        assert await _handshake_status(client, headers=headers) == 403
        assert await _handshake_status(client, headers=headers, token=None) == 403
        resp = await client.get("/", headers={"Host": "evil.example:8765"})
        assert resp.status == 403
        resp = await client.get("/scenes/x.json", headers={"Host": "evil.example:8765"})
        assert resp.status == 403


@pytest.mark.asyncio
async def test_rebinding_origin_matching_host_is_rejected_even_if_host_allowed() -> None:
    # The old same-origin fallback accepted Origin == http://{Host}.
    app = create_app(
        allowed_origins={"http://127.0.0.1:8765"},
        allowed_hosts={"127.0.0.1", "evil.example"},
        token=TOKEN,
    )
    async with TestClient(TestServer(app)) as client:
        headers = {"Origin": "http://evil.example:8765", "Host": "evil.example:8765"}
        assert await _handshake_status(client, headers=headers) == 403


@pytest.mark.asyncio
async def test_missing_origin_and_token_is_rejected() -> None:
    app = create_app(allowed_origins={"http://good.example"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        assert await _handshake_status(client, token=None) == 403


@pytest.mark.asyncio
async def test_wrong_token_is_rejected() -> None:
    app = create_app(allowed_origins={"http://good.example"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        headers = {"Origin": "http://good.example"}
        assert await _handshake_status(client, headers=headers, token="nope") == 403
        assert await _handshake_status(client, headers=headers, token=None) == 403


@pytest.mark.asyncio
async def test_missing_origin_with_token_can_connect() -> None:
    app = create_app(allowed_origins={"http://good.example"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        await _connect_and_receive(client)


@pytest.mark.asyncio
async def test_wildcard_origin_still_needs_token() -> None:
    app = create_app(allowed_origins={"*"}, token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        await _connect_and_receive(client, origin="http://evil.example")
        status = await _handshake_status(
            client, headers={"Origin": "http://evil.example"}, token=None
        )
        assert status == 403


@pytest.mark.asyncio
async def test_bridge_serves_no_ui_or_token() -> None:
    app = create_app(token=TOKEN)
    async with TestClient(TestServer(app)) as client:
        resp = await client.get("/")
        assert resp.status == 200
        assert TOKEN not in await resp.text()
        assert (await client.get("/index.html")).status == 404


def test_tokens_are_per_launch() -> None:
    assert create_app().get("token") != create_app().get("token")


def test_default_allowed_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CANOPY_WS_ORIGINS", raising=False)
    origins = default_allowed_origins("127.0.0.1", 8765)
    assert "http://127.0.0.1:8765" in origins
    assert "http://localhost:8765" in origins
    assert "http://localhost:5173" in origins
    assert "http://0.0.0.0:8765" not in default_allowed_origins("0.0.0.0", 8765)

    monkeypatch.setenv("CANOPY_WS_ORIGINS", "http://a:1,http://b:2")
    origins = default_allowed_origins("127.0.0.1", 8765)
    assert {"http://a:1", "http://b:2"} <= origins


def test_default_allowed_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CANOPY_ALLOWED_HOSTS", raising=False)
    assert default_allowed_hosts("127.0.0.1") == {"localhost", "127.0.0.1", "::1"}
    assert default_allowed_hosts("0.0.0.0") == {"localhost", "127.0.0.1", "::1"}
    assert "192.168.1.5" in default_allowed_hosts("192.168.1.5")

    monkeypatch.setenv("CANOPY_ALLOWED_HOSTS", "rover.lan, [fd00::1]")
    assert {"rover.lan", "fd00::1"} <= default_allowed_hosts("0.0.0.0")


def test_episodes_are_capped() -> None:
    assert _episodes({"episodes": 10**9}) == MAX_EPISODES
    assert _episodes({"episodes": 0}) == 1
    assert _episodes({}) == 10
