import json

import httpx
import pytest

from decider.config import load_settings
from decider.engine import Decider


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for var in ("DECIDER_PROVIDER", "DECIDER_MODEL", "DECIDER_FALLBACK", "DECIDER_TIMEOUT",
                "DECIDER_CONFIG", "DECIDER_HTTP_TOKEN", "OLLAMA_HOST", "OLLAMA_API_KEY", "OPENAI_API_KEY",
                "OPENAI_API_URL", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY",
                "SYSTEMONE_API_KEY", "SYSTEMONE_API_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.chdir(tmp_path)


class Recorder:
    """httpx MockTransport that records requests and replies via a handler."""

    def __init__(self, handler):
        self.requests: list[httpx.Request] = []
        self._handler = handler
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)


def systemone_echo(request: httpx.Request) -> httpx.Response:
    """Fake /v1/systemone: answers every question decisively."""
    body = json.loads(request.content)
    answers = {}
    for name, q in body["questions"].items():
        if q["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0.93}
        elif q["type"] == "choice":
            keys = list(q["criteria"])
            probs = {k: (0.9 if i == len(keys) - 1 else 0.1 / (len(keys) - 1)) for i, k in enumerate(keys)}
            answers[name] = {"type": "choice", "choice": keys[-1], "probabilities": probs, "confidence": 0.7}
        else:
            n = len(q["criteria"])
            answers[name] = {"type": "score", "score": n - 1.2,
                             "legend": {str(i): c for i, c in enumerate(q["criteria"])},
                             "probabilities": {str(i): (0.8 if i == n - 1 else 0.2 / (n - 1)) for i in range(n)},
                             "confidence": 0.6}
    return httpx.Response(200, json={"model": body["model"], "answers": answers,
                                     "usage": {"input_tokens": 50, "output_tokens": 1}})


@pytest.fixture
def make_decider(monkeypatch):
    def _make(handlers: dict, **env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        d = Decider(load_settings())
        recorders = {}
        for name, handler in handlers.items():
            rec = Recorder(handler)
            d.provider(name).transport = rec.transport
            recorders[name] = rec
        return d, recorders
    return _make
