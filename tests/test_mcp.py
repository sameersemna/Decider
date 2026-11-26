"""End-to-end through a real MCP client session (in-memory transport)."""

import base64
import json

import httpx
import pytest
from mcp.client.client import Client

import decider.server as server
from decider.cli import _BearerTokenMiddleware
from tests.conftest import systemone_echo


@pytest.fixture
def mcp_client(make_decider):
    d, rec = make_decider({"ollama-cloud": systemone_echo}, OLLAMA_API_KEY="k")
    server._engine = d
    yield rec
    server._engine = None


def payload(result):
    assert not result.is_error, result
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


async def test_tools_listed(mcp_client):
    async with Client(server.mcp) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == {"ask_yes_no", "choose", "rate", "decide", "list_providers"}
    assert tools["ask_yes_no"].annotations.read_only_hint is True


async def test_tool_calls(mcp_client):
    async with Client(server.mcp) as c:
        yn = payload(await c.call_tool("ask_yes_no", {"state": "500s", "question": "Outage?",
                                                      "threshold": 0.9}))
        ch = payload(await c.call_tool("choose", {"state": "500s", "question": "Team?",
                                                  "options": {"billing": "Payments", "infra": "Servers"}}))
        rt = payload(await c.call_tool("rate", {"state": "500s", "question": "Urgency?",
                                                "levels": ["low", "mid", "high"]}))
        dc = payload(await c.call_tool("decide", {"state": {"t": "x"}, "questions": {
            "a": {"type": "noul", "instructions": "?"}}}))
        lp = payload(await c.call_tool("list_providers", {}))
    assert yn["answer"] is True and yn["probability_true"] == 0.93 and yn["provider"] == "ollama-cloud"
    assert ch["choice"] == "infra" and ch["model"] == "clef"
    assert rt["most_likely_label"] == "high" and rt["most_likely_level"] == 2
    assert dc["answers"]["a"]["noul"] == 0.93
    assert lp["default_provider"] == "ollama-cloud"
    cloud = next(p for p in lp["providers"] if p["name"] == "ollama-cloud")
    assert cloud["ready"] is True and cloud["native_decisions"] is True


async def test_tool_error_is_reported(mcp_client):
    async with Client(server.mcp) as c:
        r = await c.call_tool("choose", {"state": "x", "question": "?", "options": ["only-one"]})
    assert r.is_error
    assert "2-255" in r.content[0].text


async def test_image_type_tool_error_is_reported(mcp_client):
    gif = base64.b64encode(b"GIF89a" + b"\x00" * 32).decode()
    async with Client(server.mcp) as c:
        r = await c.call_tool("choose", {
            "state": "x",
            "question": "?",
            "options": ["a", "b"],
            "images": [gif],
        })
    assert r.is_error
    assert "unsupported image type 'image/gif'" in r.content[0].text


async def ok_asgi_app(scope, receive, send):
    body = b"ok"
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/plain"), (b"content-length", b"2")],
    })
    await send({"type": "http.response.body", "body": body})


async def test_http_bearer_auth_rejects_missing_and_wrong(monkeypatch):
    app = _BearerTokenMiddleware(ok_asgi_app, "secret")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        missing = await client.get("/mcp")
        wrong = await client.get("/mcp", headers={"Authorization": "Bearer wrong"})
    assert missing.status_code == 401
    assert missing.json() == {"error": "unauthorized"}
    assert missing.headers["www-authenticate"] == 'Bearer realm="decider"'
    assert wrong.status_code == 401


async def test_http_bearer_auth_accepts_correct(monkeypatch):
    app = _BearerTokenMiddleware(ok_asgi_app, "secret")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/mcp", headers={"Authorization": "Bearer secret"})
    assert response.status_code == 200
    assert response.text == "ok"


async def test_http_bearer_auth_passes_non_http_scope(monkeypatch):
    app = _BearerTokenMiddleware(ok_asgi_app, "secret")
    called = False

    async def websocket_app(scope, receive, send):
        nonlocal called
        called = True

    app.app = websocket_app
    await app({"type": "websocket"}, None, None)
    assert called is True
