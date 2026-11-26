import base64
import json

import httpx
import pytest

from decider.config import load_settings
from decider.providers import ProviderError
from decider.schema import DeciderValidationError, normalize_questions
from tests.conftest import systemone_echo

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


# ------------------------------------------------------------------ defaults

def test_default_is_ollama_cloud_clef():
    s = load_settings()
    assert s.default_provider == "ollama-cloud"
    p = s.provider(None)
    assert (p.base_url, p.model, p.type) == ("https://ollama.com", "clef", "systemone")


async def test_cloud_request_shape(make_decider, tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(PNG)
    d, rec = make_decider({"ollama-cloud": systemone_echo}, OLLAMA_API_KEY="k123")
    out = await d.decide("Checkout 500s since 9am", {"outage": {"type": "noul", "instructions": "Outage?"}},
                         images=[str(img)])
    req = rec["ollama-cloud"].requests[0]
    assert str(req.url) == "https://ollama.com/v1/systemone"
    assert req.headers["authorization"] == "Bearer k123"
    body = rec["ollama-cloud"].body()
    assert body["model"] == "clef"
    assert body["images"] == [base64.b64encode(PNG).decode()]
    assert out["provider"] == "ollama-cloud" and out["method"] == "systemone"
    assert out["answers"]["outage"]["noul"] == 0.93


async def test_missing_key_is_reported(make_decider):
    d, _ = make_decider({"ollama-cloud": systemone_echo})
    with pytest.raises(ProviderError, match="OLLAMA_API_KEY"):
        await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})


async def test_local_ollama_no_auth_and_model_override(make_decider):
    d, rec = make_decider({"ollama": systemone_echo}, OLLAMA_HOST="0.0.0.0")
    await d.decide("x", {"q": {"type": "noul", "instructions": "?"}}, provider="ollama", model="clef:cloud")
    req = rec["ollama"].requests[0]
    assert str(req.url) == "http://localhost:11434/v1/systemone"
    assert "authorization" not in req.headers
    assert rec["ollama"].body()["model"] == "clef:cloud"


async def test_systemone_error_message_surfaces(make_decider):
    def deny(_):
        return httpx.Response(402, json={"error": "cloud model not included in the Free plan"})
    d, rec = make_decider({"ollama-cloud": deny}, OLLAMA_API_KEY="k")
    with pytest.raises(ProviderError, match="402.*Free plan"):
        await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})
    assert len(rec["ollama-cloud"].requests) == 1


async def test_systemone_retries_503_then_succeeds(make_decider, monkeypatch):
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("decider.providers.base.asyncio.sleep", fake_sleep)
    attempts = 0

    def flaky(_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, json={"error": "temporarily busy"})
        return httpx.Response(200, json={
            "model": "clef",
            "answers": {"q": {"type": "noul", "noul": 0.93}},
            "usage": {"input_tokens": 10, "output_tokens": 1},
        })

    d, rec = make_decider({"ollama-cloud": flaky}, OLLAMA_API_KEY="k")
    out = await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})
    assert out["provider"] == "ollama-cloud"
    assert len(rec["ollama-cloud"].requests) == 2
    assert delays == [0.25]


async def test_systemone_retries_429_respects_retry_after(make_decider, monkeypatch):
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("decider.providers.base.asyncio.sleep", fake_sleep)
    attempts = 0

    def rate_limited(_):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, json={"error": "rate limited"})
        return httpx.Response(200, json={
            "model": "clef",
            "answers": {"q": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 10, "output_tokens": 1},
        })

    d, rec = make_decider({"ollama-cloud": rate_limited}, OLLAMA_API_KEY="k")
    await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})
    assert len(rec["ollama-cloud"].requests) == 2
    assert delays == [7.0]


# ------------------------------------------------------------------ fallback

async def test_fallback_chain(make_decider):
    d, rec = make_decider(
        {"ollama-cloud": lambda r: httpx.Response(503, json={"error": "busy"}), "ollama": systemone_echo},
        OLLAMA_API_KEY="k", DECIDER_FALLBACK="ollama",
    )
    out = await d.decide("x", {"q": {"type": "noul", "instructions": "?"}}, model="clef-special")
    assert out["provider"] == "ollama"
    assert "503" in out["fallback_errors"][0]
    # model override applies to the primary only; fallback uses its own default
    assert rec["ollama-cloud"].body()["model"] == "clef-special"
    assert rec["ollama"].body()["model"] == "clef"


async def test_explicit_provider_does_not_fall_back(make_decider):
    d, rec = make_decider(
        {"ollama-cloud": lambda r: httpx.Response(500, json={"error": "boom"}), "ollama": systemone_echo},
        OLLAMA_API_KEY="k", DECIDER_FALLBACK="ollama",
    )
    with pytest.raises(ProviderError):
        await d.decide("x", {"q": {"type": "noul", "instructions": "?"}}, provider="ollama-cloud")
    assert rec["ollama"].requests == []


# ------------------------------------------------------- LLM-emulated providers

def openai_reply(content: str):
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30},
        })
    return handler


async def test_openai_emulation_all_types(make_decider):
    reply = json.dumps({"answers": {
        "outage": {"true": 0.8, "false": 0.2},
        "team": {"billing": 1, "infra": 8, "account": 1},        # unnormalised on purpose
        "urgency": {"0": 0.0, "1": 0.25, "2": 0.75},
    }})
    d, rec = make_decider({"openai": openai_reply(reply)}, OPENAI_API_KEY="sk",
                          DECIDER_PROVIDER="openai", DECIDER_MODEL="gpt-test")
    out = await d.decide("Checkout 500s", {
        "outage": {"type": "noul", "instructions": "Outage?"},
        "team": {"type": "choice", "instructions": "Team?",
                 "criteria": {"billing": "Payments", "infra": "Servers", "account": "Login"}},
        "urgency": {"type": "score", "instructions": "Urgency?", "criteria": ["low", "mid", "high"]},
    })
    body = rec["openai"].body()
    assert body["model"] == "gpt-test" and body["response_format"] == {"type": "json_object"}
    assert "temperature" not in body
    assert rec["openai"].requests[0].headers["authorization"] == "Bearer sk"
    a = out["answers"]
    assert out["method"] == "llm-estimated"
    assert a["outage"] == {"type": "noul", "noul": 0.8}
    assert a["team"]["choice"] == "infra" and a["team"]["probabilities"]["infra"] == 0.8
    assert 0 < a["team"]["confidence"] < 1
    assert a["urgency"]["score"] == 1.75 and a["urgency"]["legend"]["2"] == "high"
    assert out["usage"] == {"input_tokens": 120, "output_tokens": 30}


async def test_openai_images_and_garbage_answer(make_decider):
    d, rec = make_decider({"openai": openai_reply('{"answers": {}}')}, OPENAI_API_KEY="sk")
    out = await d.decide("x", {"q": {"type": "choice", "instructions": "?", "criteria": ["a", "b"]}},
                         images=[base64.b64encode(PNG).decode()], provider="openai")
    parts = rec["openai"].body()["messages"][1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    ans = out["answers"]["q"]
    assert ans["probabilities"] == {"a": 0.5, "b": 0.5} and ans["choice"] == "a"  # tie -> first
    assert ans["confidence"] == 0 and "warning" in ans


async def test_openai_logprobs_emulation(make_decider, tmp_path, monkeypatch):
    cfg = tmp_path / "decider.toml"
    cfg.write_text("""
[providers.router]
type = "openai"
base_url = "http://router.local/v1"
model = "test-model"
api_key_env = "ROUTER_API_KEY"
logprobs = true
""")
    monkeypatch.setenv("ROUTER_API_KEY", "rk")
    text = '{"answers":{"q":{"a":0.2,"b":0.8}}}'

    def handler(request):
        body = json.loads(request.content)
        assert body["logprobs"] is True
        assert body["top_logprobs"] == 20
        entries = [
            {"token": '{', "logprob": 0.0, "top_logprobs": []},
            {"token": '"', "logprob": 0.0, "top_logprobs": []},
            {"token": '"answers":', "logprob": 0.0, "top_logprobs": []},
            {"token": '{"', "logprob": 0.0, "top_logprobs": []},
            {"token": '"q":', "logprob": 0.0, "top_logprobs": []},
            {"token": '{"', "logprob": 0.0, "top_logprobs": []},
            {
                "token": '"a"',
                "logprob": -1.386294,
                "top_logprobs": [
                    {"token": '"a"', "logprob": -1.386294},
                    {"token": '"b"', "logprob": 0.0},
                ],
            },
            {"token": ':0.2,', "logprob": 0.0, "top_logprobs": []},
            {
                "token": '"b"',
                "logprob": 0.0,
                "top_logprobs": [
                    {"token": '"a"', "logprob": -1.386294},
                    {"token": '"b"', "logprob": 0.0},
                ],
            },
            {"token": ':0.8}', "logprob": 0.0, "top_logprobs": []},
        ]
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": text},
                "logprobs": {"content": entries},
            }],
            "usage": {"prompt_tokens": 25, "completion_tokens": 10},
        })

    d, rec = make_decider({"router": handler})
    out = await d.decide(
        "x",
        {"q": {"type": "choice", "instructions": "?", "criteria": ["a", "b"]}},
        provider="router",
    )
    assert out["method"] == "llm-logprobs"
    assert 0 < out["answers"]["q"]["probabilities"]["b"] <= 1
    assert rec["router"].requests


async def test_anthropic_fenced_json(make_decider):
    def handler(request):
        assert request.headers["x-api-key"] == "ak"
        assert request.headers["anthropic-version"]
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": 'Sure:\n```json\n{"answers":{"q":{"true":0.1,"false":0.9}}}\n```'}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
    d, rec = make_decider({"anthropic": handler}, ANTHROPIC_API_KEY="ak")
    out = await d.decide("x", {"q": {"type": "noul", "instructions": "?"}}, provider="anthropic")
    assert out["answers"]["q"]["noul"] == 0.1
    assert rec["anthropic"].body()["model"] == "claude-haiku-4-5"


async def test_llm_non_json_raises(make_decider):
    d, _ = make_decider({"openai": openai_reply("I think yes.")}, OPENAI_API_KEY="sk")
    with pytest.raises(ProviderError, match="did not return JSON"):
        await d.decide("x", {"q": {"type": "noul", "instructions": "?"}}, provider="openai")


# -------------------------------------------------------------------- config

async def test_toml_config_custom_provider(make_decider, tmp_path, monkeypatch):
    cfg = tmp_path / "decider.toml"
    cfg.write_text("""
[defaults]
provider = "router"
fallback = ["ollama"]

[providers.router]
type = "openai"
base_url = "http://zidan:20128/v1/"
model = "kimi"
json_mode = false
temperature = 0

[providers.ollama]
model = "clef-flash"
""")
    d, rec = make_decider({"router": openai_reply('{"answers":{"q":{"true":1}}}')})
    assert d.settings.config_path.endswith("decider.toml")
    assert d.settings.provider("ollama").model == "clef-flash"
    out = await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})
    req = rec["router"].requests[0]
    assert str(req.url) == "http://zidan:20128/v1/chat/completions"
    assert "authorization" not in req.headers  # no key configured -> no header, not required
    body = rec["router"].body()
    assert "response_format" not in body and body["temperature"] == 0
    assert out["answers"]["q"]["noul"] == 1.0


def test_bad_config_rejected(tmp_path, monkeypatch):
    (tmp_path / "decider.toml").write_text('[providers.x]\ntype = "weird"\nbase_url="a"\nmodel="m"\n')
    with pytest.raises(ValueError, match="type must be"):
        load_settings()
    (tmp_path / "decider.toml").write_text('[providers.y]\ntype = "openai"\n')
    with pytest.raises(ValueError, match="needs"):
        load_settings()
    (tmp_path / "decider.toml").unlink()
    monkeypatch.setenv("DECIDER_PROVIDER", "nope")
    with pytest.raises(ValueError, match="not configured"):
        load_settings()


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("questions, msg", [
    ({}, "non-empty"),
    ({"bad name!": {"type": "noul", "instructions": "?"}}, "question name"),
    ({"q": {"type": "maybe", "instructions": "?"}}, "use 'noul'"),
    ({"q": {"type": "choice", "instructions": "?", "criteria": {"only": "one"}}}, "2-255"),
    ({"q": {"type": "score", "instructions": "?", "criteria": {"0": "a", "1": "b"}}}, "list of 2-10"),
    ({"q": {"type": "noul", "instructions": "?", "criteria": {"maybe": "x"}}}, "'true' and 'false'"),
    ({"q": {"type": "noul", "instructions": " "}}, "instructions"),
])
def test_validation(questions, msg):
    with pytest.raises(DeciderValidationError, match=msg):
        normalize_questions(questions)


async def test_image_validation(make_decider):
    d, _ = make_decider({"ollama-cloud": systemone_echo}, OLLAMA_API_KEY="k")
    q = {"q": {"type": "noul", "instructions": "?"}}
    with pytest.raises(DeciderValidationError, match="URLs"):
        await d.decide("x", q, images=["https://example.com/a.png"])
    with pytest.raises(DeciderValidationError, match="neither"):
        await d.decide("x", q, images=["/no/such/file.png"])
    with pytest.raises(DeciderValidationError, match="at most 4"):
        await d.decide("x", q, images=[base64.b64encode(PNG).decode()] * 5)
    gif = base64.b64encode(b"GIF89a" + b"\x00" * 32).decode()
    with pytest.raises(DeciderValidationError, match="unsupported image type 'image/gif'"):
        await d.decide("x", q, images=[gif])


async def test_object_state_is_serialised(make_decider):
    d, rec = make_decider({"ollama-cloud": systemone_echo}, OLLAMA_API_KEY="k")
    await d.decide({"title": "Refund", "body": "please"}, {"q": {"type": "noul", "instructions": "?"}})
    assert json.loads(rec["ollama-cloud"].body()["state"]) == {"title": "Refund", "body": "please"}
