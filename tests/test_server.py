import re

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import decider.server as server
from decider.providers import ProviderError
from decider.schema import DeciderValidationError


class RaisingEngine:
    def __init__(self, error):
        self.error = error

    async def decide(self, *args, **kwargs):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        DeciderValidationError("bad state"),
        ProviderError("test", "provider failed"),
        KeyError("missing"),
        ValueError("bad value"),
    ],
)
async def test_decide_routes_expected_errors_to_tool_error(monkeypatch, error):
    monkeypatch.setattr(server, "_engine", RaisingEngine(error))
    expected = str(error).strip("'") if isinstance(error, KeyError) else str(error)
    with pytest.raises(ToolError, match=re.escape(expected)):
        await server._decide("state", {"q": {"type": "noul", "instructions": "?"}})
    monkeypatch.setattr(server, "_engine", None)


async def test_ask_yes_no_rejects_invalid_threshold(monkeypatch):
    class ResultEngine:
        async def decide(self, *args, **kwargs):
            return {
                "provider": "ollama",
                "model": "clef",
                "method": "systemone",
                "answers": {"answer": {"type": "noul", "noul": 0.9}},
            }

    monkeypatch.setattr(server, "_engine", ResultEngine())
    with pytest.raises(ToolError, match="threshold"):
        await server.ask_yes_no("x", "Proceed?", threshold=0)
    monkeypatch.setattr(server, "_engine", None)
