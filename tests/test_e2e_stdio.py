import os
import sys
from pathlib import Path

from mcp.client.client import Client
from mcp.client.stdio import StdioServerParameters


async def test_stdio_mcp_initialize_list_tools_and_providers(tmp_path):
    env = os.environ.copy()
    env["DECIDER_PROVIDER"] = "ollama"
    env["OLLAMA_HOST"] = "http://127.0.0.1:1"
    env["PYTHONPATH"] = str(Path(__file__).parents[1] / "src")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "decider", "serve"],
        cwd=tmp_path,
        env=env,
    )
    async with Client(params) as client:
        tools = await client.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {"ask_yes_no", "choose", "rate", "decide", "list_providers"}
        providers = await client.call_tool("list_providers", {})
        assert not providers.is_error
