import json
import math

import httpx
import pytest

from decider.providers.base import (
    DEFAULT_RETRY_DELAY,
    MAX_RETRIES,
    MAX_RETRY_DELAY,
    ProviderError,
    _retry_delay,
)
from decider.providers.llm import (
    _clean_logprob_token,
    _logprob_distribution,
    answers_from_llm,
    extract_json,
)


def test_provider_error_message_and_status():
    error = ProviderError("test", "denied", status=403)
    assert error.provider == "test"
    assert error.status == 403
    assert "[test 403] denied" == str(error)


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (503, {}, DEFAULT_RETRY_DELAY),
        (429, {"Retry-After": "7"}, 7.0),
        (429, {"Retry-After": "invalid"}, DEFAULT_RETRY_DELAY),
        (429, {"Retry-After": "999"}, MAX_RETRY_DELAY),
    ],
)
def test_retry_delay(status, headers, expected):
    response = httpx.Response(status, headers=headers)
    assert _retry_delay(response, 0) == expected


def test_retry_delay_exponential_and_capped():
    response = httpx.Response(503)
    assert _retry_delay(response, 1) == DEFAULT_RETRY_DELAY * 2
    assert _retry_delay(response, 100) == MAX_RETRY_DELAY


async def test_post_maps_timeout(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.base import Provider

    cfg = ProviderConfig("test", "openai", "https://example.test/v1", "test")
    provider = Provider(cfg, timeout=0.1)

    class TimeoutClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.TimeoutException("slow")

    provider._client = lambda: TimeoutClient()
    with pytest.raises(ProviderError, match="timed out"):
        await provider._post("https://example.test/v1/chat/completions", {}, {})


async def test_post_maps_connection_error(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.base import Provider

    cfg = ProviderConfig("test", "openai", "https://example.test/v1", "test")
    provider = Provider(cfg, timeout=1)

    class BrokenClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("offline")

    provider._client = lambda: BrokenClient()
    with pytest.raises(ProviderError, match="could not reach"):
        await provider._post("https://example.test/v1/chat/completions", {}, {})


async def test_post_maps_http_and_json_errors():
    from decider.config import ProviderConfig
    from decider.providers.base import Provider

    cfg = ProviderConfig("test", "openai", "https://example.test/v1", "test")
    provider = Provider(cfg, timeout=1)

    def handler(request):
        if "http-error" in str(request.url):
            return httpx.Response(401, json={"error": {"message": "bad key"}, "signin_url": "https://signin"})
        return httpx.Response(200, content=b"not-json")

    provider.transport = httpx.MockTransport(handler)
    with pytest.raises(ProviderError, match="401.*bad key.*signin"):
        await provider._post("https://example.test/http-error", {}, {})
    with pytest.raises(ProviderError, match="non-JSON response"):
        await provider._post("https://example.test/non-json", {}, {})


async def test_post_retries_until_exhausted(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.base import Provider

    cfg = ProviderConfig("test", "openai", "https://example.test/v1", "test")
    provider = Provider(cfg, timeout=1)
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": "down"})

    provider.transport = httpx.MockTransport(handler)

    async def no_sleep(_):
        return None

    monkeypatch.setattr("decider.providers.base.asyncio.sleep", no_sleep)
    with pytest.raises(ProviderError, match="503"):
        await provider._post("https://example.test/v1/chat/completions", {}, {})
    assert calls == MAX_RETRIES + 1


def test_extract_json_fences_and_surrounding_text():
    assert extract_json("```json\n{\"answers\": {}}\n```") == {"answers": {}}
    assert extract_json("prefix {\"answers\": {\"q\": {\"true\": 0.8}}} suffix")["answers"]["q"]["true"] == 0.8
    with pytest.raises(json.JSONDecodeError):
        extract_json("not json")


def test_answers_from_llm_wrappers_bare_number_and_uniform_warning():
    questions = {
        "yn": {"type": "noul", "instructions": "?", "criteria": {"true": "Yes", "false": "No"}},
        "choice": {"type": "choice", "instructions": "?", "criteria": {"a": None, "b": None}},
    }
    answers = answers_from_llm({
        "answers": {
            "yn": 0.8,
            "choice": {"probabilities": {"a": 1, "b": 3}},
        }
    }, questions)
    assert answers["yn"]["noul"] == 0.8
    assert answers["choice"]["probabilities"] == {"a": 0.25, "b": 0.75}

    missing = answers_from_llm({"answers": {}}, questions)
    assert missing["yn"]["noul"] == 0.5
    assert missing["yn"]["warning"]
    assert missing["choice"]["choice"] == "a"
    assert missing["choice"]["warning"]


def test_clean_logprob_token_and_distribution():
    assert _clean_logprob_token('  "a"  ') == "a"
    text = '{"answers":{"q":{"a":0.25,"b":0.75}}}'
    entries = [
        {"token": '{', "logprob": 0.0, "top_logprobs": []},
        {"token": '"answers"', "logprob": 0.0, "top_logprobs": []},
        {"token": ':{"', "logprob": 0.0, "top_logprobs": []},
        {"token": '"q"', "logprob": 0.0, "top_logprobs": []},
        {"token": ':{"', "logprob": 0.0, "top_logprobs": []},
        {"token": '"a"', "logprob": math.log(0.25), "top_logprobs": [
            {"token": '"a"', "logprob": math.log(0.25)},
            {"token": '"b"', "logprob": math.log(0.75)},
        ]},
    ]
    result = _logprob_distribution(text, entries, "q", ["a", "b"])
    assert result == {"a": 0.25, "b": 0.75}


async def test_openai_malformed_choice_response(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.llm import OpenAICompatibleProvider

    cfg = ProviderConfig(
        name="openai",
        type="openai",
        base_url="https://example.test/v1",
        model="test",
        api_key_env="OPENAI_API_KEY",
        requires_key=True,
    )
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    provider = OpenAICompatibleProvider(cfg, timeout=1)
    provider.transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": []})
    )
    with pytest.raises(ProviderError, match="unexpected response"):
        await provider.decide(
            model="test",
            state="x",
            questions={"q": {"type": "noul", "instructions": "?"}},
            images=[],
        )


async def test_anthropic_malformed_content(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.llm import AnthropicProvider

    cfg = ProviderConfig(
        name="anthropic",
        type="anthropic",
        base_url="https://example.test",
        model="test",
        api_key_env="ANTHROPIC_API_KEY",
        requires_key=True,
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    provider = AnthropicProvider(cfg, timeout=1)
    provider.transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"content": None})
    )
    with pytest.raises(ProviderError, match="unexpected response"):
        await provider.decide(
            model="test",
            state="x",
            questions={"q": {"type": "noul", "instructions": "?"}},
            images=[],
        )


async def test_systemone_malformed_answers(monkeypatch):
    from decider.config import ProviderConfig
    from decider.providers.systemone import SystemOneProvider

    cfg = ProviderConfig(
        name="systemone",
        type="systemone",
        base_url="https://example.test",
        model="test",
        requires_key=False,
    )
    provider = SystemOneProvider(cfg, timeout=1)
    provider.transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"model": "test", "usage": {}})
    )
    with pytest.raises(ProviderError, match="no 'answers'"):
        await provider.decide(
            model="test",
            state="x",
            questions={"q": {"type": "noul", "instructions": "?"}},
            images=[],
        )
