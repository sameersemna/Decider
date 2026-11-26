import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from decider.mcp_smoke import (
    EXPECTED_TOOLS,
    extract_payload,
    main,
    smoke_calls,
)


def test_smoke_calls_cover_every_public_tool():
    calls = smoke_calls()
    assert {name for name, _ in calls} == EXPECTED_TOOLS
    assert len(calls) == len(EXPECTED_TOOLS)


def test_extract_payload_structured_content():
    result = SimpleNamespace(
        is_error=False,
        structured_content={"answer": True},
        content=[],
    )
    assert extract_payload(result) == {"answer": True}


def test_extract_payload_json_fallback_and_errors():
    result = SimpleNamespace(
        is_error=False,
        structured_content=None,
        content=[SimpleNamespace(text='{"answer": false}')],
    )
    assert extract_payload(result) == {"answer": False}

    with pytest.raises(RuntimeError, match="provider failed"):
        extract_payload(SimpleNamespace(
            is_error=True,
            structured_content=None,
            content=[SimpleNamespace(text="provider failed")],
        ))

    with pytest.raises(RuntimeError, match="no content"):
        extract_payload(SimpleNamespace(
            is_error=False,
            structured_content=None,
            content=[],
        ))


def test_main_rejects_non_positive_timeout(capsys):
    assert main(["--timeout", "0"]) == 2
    assert "timeout must be greater than 0" in capsys.readouterr().err


def test_main_returns_one_when_a_tool_fails(monkeypatch, capsys):
    async def fake_run_smoke(url, timeout):
        return {
            "url": url,
            "tools": {"ask_yes_no": {"error": "no provider"}},
            "passed": 0,
            "failed": 1,
        }

    monkeypatch.setattr("decider.mcp_smoke.run_smoke", fake_run_smoke)
    assert main([]) == 1
    output = capsys.readouterr().out
    assert "0 passed, 1 failed" in output
    assert "FAIL ask_yes_no" in output


def test_main_json_output(monkeypatch, capsys):
    async def fake_run_smoke(url, timeout):
        return {
            "url": url,
            "tools": {name: {"ok": True} for name in EXPECTED_TOOLS},
            "passed": 5,
            "failed": 0,
        }

    monkeypatch.setattr("decider.mcp_smoke.run_smoke", fake_run_smoke)
    assert main(["--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["passed"] == 5
    assert output["failed"] == 0


def test_installed_console_help():
    executable = Path(sys.executable).with_name("decider-test-mcp")
    result = subprocess.run(
        [str(executable), "--help"],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "Call every public Decider MCP tool" in result.stdout
