import os
import socket
import subprocess
import sys
import time

import pytest
from mcp.client.client import Client


def free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.fixture
def live_http_server(tmp_path):
    port = free_port()
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "http://127.0.0.1:1"
    env["DECIDER_PROVIDER"] = "ollama"
    env["DECIDER_MODEL"] = "clef-test"
    process = subprocess.Popen(
        [sys.executable, "-m", "decider", "serve", "--http", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(tmp_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        sock = socket.socket()
        sock.settimeout(0.1)
        try:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                break
        finally:
            sock.close()
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            pytest.fail(f"HTTP server exited early:\n{stdout}\n{stderr}")
        time.sleep(0.1)
    else:
        process.terminate()
        pytest.fail("HTTP server did not start")

    yield port

    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


async def test_live_http_mcp_tools_and_providers(live_http_server):
    url = f"http://127.0.0.1:{live_http_server}/mcp"
    async with Client(url) as client:
        tools = await client.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {"ask_yes_no", "choose", "rate", "decide", "list_providers"}

        providers = await client.call_tool("list_providers", {})
        assert not providers.is_error


