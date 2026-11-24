"""Provider selection, fallback chain and convenience helpers."""

from __future__ import annotations

import time
from typing import Any

from decider.config import Settings, load_settings
from decider.providers import Provider, ProviderError, make_provider
from decider.schema import DeciderValidationError, load_images, normalize_questions, normalize_state


class Decider:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self._providers: dict[str, Provider] = {}

    def provider(self, name: str) -> Provider:
        if name not in self._providers:
            self._providers[name] = make_provider(self.settings.provider(name), self.settings.timeout)
        return self._providers[name]

    def chain(self, provider: str | None) -> list[str]:
        if provider:  # explicit choice: no silent fallback
            self.settings.provider(provider)  # raises on unknown
            return [provider]
        seen: list[str] = []
        for p in [self.settings.default_provider, *self.settings.fallback]:
            if p not in seen:
                seen.append(p)
        return seen

    async def decide(
        self,
        state: Any,
        questions: Any,
        images: list[str] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        q = normalize_questions(questions)
        s = normalize_state(state)
        imgs = load_images(images)

        errors: list[str] = []
        for i, name in enumerate(self.chain(provider)):
            p = self.provider(name)
            use_model = model if (model and i == 0) else p.cfg.model
            t0 = time.perf_counter()
            try:
                result = await p.decide(model=use_model, state=s, questions=q, images=imgs)
            except ProviderError as e:
                errors.append(str(e))
                continue
            result = {"provider": name, **result,
                      "latency_ms": round((time.perf_counter() - t0) * 1000)}
            if errors:
                result["fallback_errors"] = errors
            return result
        raise ProviderError("decider", "all providers failed: " + " | ".join(errors))


# --------------------------------------------------------- convenience shapes

def yes_no_question(question: str, true_means: str | None, false_means: str | None) -> dict[str, Any]:
    q: dict[str, Any] = {"type": "noul", "instructions": question}
    crit = {}
    if true_means:
        crit["true"] = true_means
    if false_means:
        crit["false"] = false_means
    if crit:
        q["criteria"] = crit
    return q


def summarize_yes_no(result: dict[str, Any], threshold: float) -> dict[str, Any]:
    if not 0 < threshold < 1:
        raise DeciderValidationError("threshold must be between 0 and 1")
    p = float(result["answers"]["answer"]["noul"])
    return {
        "answer": p >= threshold,
        "probability_true": p,
        "threshold": threshold,
        "provider": result["provider"],
        "model": result["model"],
        "method": result["method"],
        "latency_ms": result.get("latency_ms"),
        **({"fallback_errors": result["fallback_errors"]} if "fallback_errors" in result else {}),
    }
