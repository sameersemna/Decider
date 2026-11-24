from __future__ import annotations

from typing import Any

import httpx

from decider.config import ProviderConfig


class ProviderError(RuntimeError):
    def __init__(self, provider: str, message: str, status: int | None = None):
        self.provider = provider
        self.status = status
        prefix = f"[{provider}{' ' + str(status) if status else ''}] "
        super().__init__(prefix + message)


class Provider:
    """Base class. Subclasses implement ``decide`` and return the canonical shape:

    {"model": str, "answers": {...}, "usage": {"input_tokens": int, "output_tokens": int},
     "method": "systemone" | "llm-estimated"}
    """

    method = "unknown"

    def __init__(self, cfg: ProviderConfig, timeout: float):
        self.cfg = cfg
        self.timeout = timeout
        # Allows tests to inject httpx.MockTransport
        self.transport: httpx.AsyncBaseTransport | None = None

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self.transport)

    def _require_key(self) -> str | None:
        key = self.cfg.resolved_key()
        if self.cfg.requires_key and not key:
            hint = f"set {self.cfg.api_key_env}" if self.cfg.api_key_env else "set api_key in config"
            raise ProviderError(self.cfg.name, f"no API key configured ({hint})", status=401)
        return key

    async def _post(self, url: str, json_body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        try:
            async with self._client() as client:
                r = await client.post(url, json=json_body, headers={**self.cfg.headers, **headers})
        except httpx.TimeoutException:
            raise ProviderError(self.cfg.name, f"timed out after {self.timeout}s calling {url}") from None
        except httpx.HTTPError as e:
            raise ProviderError(self.cfg.name, f"could not reach {url}: {e}") from None
        if r.status_code >= 400:
            msg = r.text[:500]
            try:
                body = r.json()
                err = body.get("error")
                if isinstance(err, dict):
                    err = err.get("message") or err
                msg = str(err or body)[:500]
                if isinstance(body, dict) and body.get("signin_url"):
                    msg += f" (sign in: {body['signin_url']})"
            except ValueError:
                pass
            raise ProviderError(self.cfg.name, msg, status=r.status_code)
        try:
            return r.json()
        except ValueError:
            raise ProviderError(self.cfg.name, f"non-JSON response: {r.text[:200]}") from None

    async def decide(
        self,
        *,
        model: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        images: list[tuple[str, str]],
    ) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError
