from __future__ import annotations

from urllib.parse import parse_qs, urlsplit

import pytest

import cli
from canopy.bridge import server


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit,environment,expected", [("flag-token", "env-token", "flag-token"), (None, "env-token", "env-token"), (None, None, None)])
async def test_run_bridge_token_precedence(monkeypatch, explicit, environment, expected) -> None:
    if environment is None:
        monkeypatch.delenv("CANOPY_WS_TOKEN", raising=False)
    else:
        monkeypatch.setenv("CANOPY_WS_TOKEN", environment)
    captured = {}

    class AppCreated(Exception):
        pass

    def create_app(**kwargs):
        captured.update(kwargs)
        raise AppCreated

    monkeypatch.setattr(server, "create_app", create_app)
    with pytest.raises(AppCreated):
        await server.run_bridge(open_browser=False, token=explicit)
    assert captured["token"] == expected


def test_cli_forwards_fixed_token(monkeypatch) -> None:
    captured = {}

    async def run_bridge(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(server, "run_bridge", run_bridge)
    cli.main(["test", "--no-browser", "--token", "flag-token"])
    assert captured["token"] == "flag-token"


def test_create_app_keeps_random_token_default() -> None:
    first, second = server.create_app(), server.create_app()
    assert first["token"]
    assert first["token"] != second["token"]
    assert server.create_app(token="fixed")["token"] == "fixed"


@pytest.mark.asyncio
@pytest.mark.parametrize("open_browser", [True, False])
async def test_run_bridge_encodes_token_in_ego_url(monkeypatch, capsys, open_browser) -> None:
    token = "fixed+token&with#fragment"
    opened = []

    class StopBridge(Exception):
        pass

    class Runner:
        def __init__(self, app):
            pass

        async def setup(self):
            pass

        async def cleanup(self):
            pass

    class Site:
        def __init__(self, *args):
            pass

        async def start(self):
            pass

    async def stop(_seconds):
        raise StopBridge

    monkeypatch.setattr(server, "create_app", lambda **kwargs: {"token": token})
    monkeypatch.setattr(server.web, "AppRunner", Runner)
    monkeypatch.setattr(server.web, "TCPSite", Site)
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    monkeypatch.setattr(server.asyncio, "sleep", stop)
    with pytest.raises(StopBridge):
        await server.run_bridge(token=token, open_browser=open_browser)
    url = capsys.readouterr().out.split("Canopy Command ego sim: ")[1].strip()
    assert "token=fixed%2Btoken%26with%23fragment" in url
    assert parse_qs(urlsplit(url).query)["token"] == [token]
    assert not urlsplit(url).fragment
    assert opened == ([url] if open_browser else [])
