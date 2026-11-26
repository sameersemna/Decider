import httpx
import pytest

from decider.engine import Decider, summarize_yes_no, yes_no_question
from decider.providers import ProviderError
from decider.schema import DeciderValidationError


def test_yes_no_question_optional_criteria():
    assert yes_no_question("Proceed?", None, None) == {
        "type": "noul",
        "instructions": "Proceed?",
    }
    assert yes_no_question("Proceed?", "approved", "rejected")["criteria"] == {
        "true": "approved",
        "false": "rejected",
    }


def test_summarize_yes_no_threshold_and_metadata():
    result = {
        "provider": "ollama",
        "model": "clef",
        "method": "systemone",
        "latency_ms": 12,
        "fallback_errors": ["[ollama-cloud] busy"],
        "answers": {"answer": {"type": "noul", "noul": 0.51}},
    }
    assert summarize_yes_no(result, 0.5)["answer"] is True
    assert summarize_yes_no(result, 0.5)["fallback_errors"] == ["[ollama-cloud] busy"]
    with pytest.raises(DeciderValidationError, match="threshold"):
        summarize_yes_no(result, 0)
    with pytest.raises(DeciderValidationError, match="threshold"):
        summarize_yes_no(result, 1)


def test_engine_chain_deduplicates_and_explicit_provider_is_single():
    d = Decider()
    d.settings.default_provider = "ollama"
    d.settings.fallback = ["ollama", "openai"]
    assert d.chain(None) == ["ollama", "openai"]
    assert d.chain("openai") == ["openai"]
    with pytest.raises(KeyError, match="Unknown provider"):
        d.chain("missing")


async def test_engine_validation_fails_before_provider(make_decider):
    d, rec = make_decider({"ollama": lambda _: pytest.fail("network should not run")})
    with pytest.raises(DeciderValidationError):
        await d.decide("x", {})
    assert rec["ollama"].requests == []


async def test_engine_all_providers_failed(make_decider):
    d, _ = make_decider(
        {
            "ollama-cloud": lambda _: httpx.Response(503, json={"error": "cloud down"}),
            "ollama": lambda _: httpx.Response(502, json={"error": "local down"}),
        },
        DECIDER_FALLBACK="ollama",
        OLLAMA_API_KEY="k",
    )
    with pytest.raises(ProviderError, match="all providers failed.*503.*502"):
        await d.decide("x", {"q": {"type": "noul", "instructions": "?"}})
