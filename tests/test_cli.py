import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from decider import __version__
from decider.cli import _parse_choice, main


def test_parse_choice():
    assert _parse_choice(["billing=Payments", "infra", " ops = On-call "]) == {
        "billing": "Payments",
        "infra": "infra",
        "ops": "On-call",
    }


def test_version_cli_subprocess():
    result = subprocess.run(
        [sys.executable, "-m", "decider", "--version"],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"decider {__version__}"


def test_providers_cli_subprocess():
    result = subprocess.run(
        [sys.executable, "-m", "decider", "providers"],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["default_provider"] == "ollama-cloud"
    assert "ollama-cloud" in {provider["name"] for provider in payload["providers"]}


def test_main_error_exit(monkeypatch, capsys):
    monkeypatch.setattr(
        "decider.cli._serve",
        lambda _args: (_ for _ in ()).throw(ValueError("bad config")),
    )
    with pytest.raises(SystemExit) as exc:
        main(["serve"])
    assert exc.value.code == 2
    assert "bad config" in capsys.readouterr().err


def test_main_mutually_exclusive_choice_and_level(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["ask", "Pick?", "--choice", "a=Alpha", "--level", "low"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("argv", "exit_code"),
    [
        (["ask", "Proceed?", "--provider", "missing"], 2),
        (["ask", "Proceed?", "--choice", "only"], 2),
    ],
)
def test_ask_provider_and_choice_validation_exit(monkeypatch, argv, exit_code):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    argv = [*argv, "--state", "test state"]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == exit_code


class FakeDecider:
    def __init__(self, answer):
        self.answer = answer

    async def decide(self, *args, **kwargs):
        return self.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(("probability", "threshold", "expected"), [(0.7, 0.5, 0), (0.3, 0.5, 1)])
async def test_ask_yes_no_exit_codes(monkeypatch, capsys, probability, threshold, expected):
    import decider.cli as cli

    answer = {
        "provider": "ollama",
        "model": "clef",
        "method": "systemone",
        "latency_ms": 10,
        "answers": {"answer": {"type": "noul", "noul": probability}},
    }
    monkeypatch.setattr("decider.engine.Decider", lambda: FakeDecider(answer))
    args = SimpleNamespace(
        state="test state",
        question="Proceed?",
        choice=None,
        level=None,
        image=None,
        provider=None,
        model=None,
        threshold=threshold,
        json=False,
    )
    assert await cli._ask(args) == expected
    assert capsys.readouterr().out.strip()


@pytest.mark.asyncio
async def test_ask_choice_and_score_output(monkeypatch, capsys):
    import decider.cli as cli

    choice_answer = {
        "provider": "openai",
        "model": "gpt-test",
        "method": "llm-estimated",
        "answers": {"answer": {
            "type": "choice",
            "choice": "billing",
            "probabilities": {"billing": 0.8, "infra": 0.2},
            "confidence": 0.531,
        }},
    }
    monkeypatch.setattr("decider.engine.Decider", lambda: FakeDecider(choice_answer))
    choice_args = SimpleNamespace(
        state="test state",
        question="Team?",
        choice=["billing=Payments", "infra=Servers"],
        level=None,
        image=None,
        provider="openai",
        model="gpt-test",
        threshold=0.5,
        json=False,
    )
    assert await cli._ask(choice_args) == 0
    assert "billing" in capsys.readouterr().out

    score_answer = {
        "provider": "openai",
        "model": "gpt-test",
        "method": "llm-estimated",
        "answers": {"answer": {
            "type": "score",
            "score": 1.75,
            "confidence": 0.8,
            "legend": {"0": "low", "1": "mid", "2": "high"},
            "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
        }},
    }
    monkeypatch.setattr("decider.engine.Decider", lambda: FakeDecider(score_answer))
    score_args = SimpleNamespace(
        state="test state",
        question="Urgency?",
        choice=None,
        level=["low", "mid", "high"],
        image=None,
        provider="openai",
        model="gpt-test",
        threshold=0.5,
        json=False,
    )
    assert await cli._ask(score_args) == 0
    assert "1.750" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_ask_json_output(monkeypatch, capsys):
    import decider.cli as cli

    answer = {
        "provider": "ollama",
        "model": "clef",
        "method": "systemone",
        "answers": {"answer": {"type": "noul", "noul": 0.9}},
    }
    monkeypatch.setattr("decider.engine.Decider", lambda: FakeDecider(answer))
    args = SimpleNamespace(
        state="test state",
        question="Proceed?",
        choice=None,
        level=None,
        image=None,
        provider=None,
        model=None,
        threshold=0.5,
        json=True,
    )
    assert await cli._ask(args) == 0
    assert json.loads(capsys.readouterr().out)["answers"]["answer"]["noul"] == 0.9


def test_serve_routes_stdio_and_http(monkeypatch):
    import decider.cli as cli
    calls = []

    class FakeMCP:
        def run(self, *args, **kwargs):
            calls.append((args, kwargs))

    class FakeServer:
        def __init__(self):
            self.mcp = FakeMCP()

    monkeypatch.setattr("decider.server.engine", lambda: object())
    monkeypatch.setattr("decider.server.mcp", FakeMCP())
    cli._serve(SimpleNamespace(http=False, host="127.0.0.1", port=8765))
    cli._serve(SimpleNamespace(http=True, host="127.0.0.1", port=11405))
    assert calls
