"""Ollama System One decision API (local Ollama or ollama.com cloud)."""

from __future__ import annotations

from typing import Any

from decider.providers.base import Provider, ProviderError


class SystemOneProvider(Provider):
    method = "systemone"

    async def decide(self, *, model, state, questions, images) -> dict[str, Any]:
        key = self._require_key()
        body: dict[str, Any] = {"model": model, "state": state, "questions": questions}
        if images:
            body["images"] = [b64 for b64, _mime in images]
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        data = await self._post(f"{self.cfg.base_url}/v1/systemone", body, headers)
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise ProviderError(self.cfg.name, f"response has no 'answers': {str(data)[:200]}")
        return {
            "model": data.get("model", model),
            "answers": answers,
            "usage": data.get("usage", {}),
            "method": self.method,
        }
