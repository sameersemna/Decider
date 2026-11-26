"""Provider configuration.

Resolution order (later wins):
  1. Built-in providers (ollama-cloud is the default, model ``clef``)
  2. TOML config file: $DECIDER_CONFIG, ./decider.toml, or ~/.config/decider/config.toml
  3. Environment variables: DECIDER_PROVIDER, DECIDER_MODEL, DECIDER_FALLBACK, DECIDER_TIMEOUT
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

# "systemone" = Ollama's native decision API (/v1/systemone): real decision models.
# "openai"    = any OpenAI-compatible /chat/completions endpoint, decisions emulated by an LLM.
# "anthropic" = Anthropic Messages API, decisions emulated by an LLM.
PROVIDER_TYPES = ("systemone", "openai", "anthropic")


@dataclass
class ProviderConfig:
    name: str
    type: str
    base_url: str
    model: str
    api_key_env: str | None = None
    fallback_api_key_env: str | None = None
    api_key: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float | None = None
    # openai-type only: send response_format={"type":"json_object"}
    json_mode: bool = True
    # openai-type only: request token logprobs and derive candidate probabilities
    logprobs: bool = False
    # LLM-type only: sampling temperature (None = provider default; some reasoning models reject it)
    temperature: float | None = None
    max_tokens: int = 1024
    requires_key: bool = False

    def resolved_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                return key
        if self.fallback_api_key_env:
            return os.environ.get(self.fallback_api_key_env) or None
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "base_url": self.base_url,
            "default_model": self.model,
            "api_key_env": self.api_key_env,
            "api_key_present": bool(self.resolved_key()),
            "ready": bool(self.resolved_key()) or not self.requires_key,
            "native_decisions": self.type == "systemone",
            "images": True,
        }


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip() or "http://localhost:11434"
    if "://" not in host:
        host = "http://" + host
    host = host.replace("://0.0.0.0", "://localhost")
    parsed = host.split("://", 1)[1]
    authority = parsed.split("/", 1)[0]
    if ":" not in authority:
        suffix = "/" + parsed.split("/", 1)[1] if "/" in parsed else ""
        host = host.split("://", 1)[0] + "://" + authority + ":11434" + suffix
    return host.rstrip("/")


def builtin_providers() -> dict[str, ProviderConfig]:
    env = os.environ
    systemone_api_url = env.get("SYSTEMONE_API_URL", "").strip()
    openai_api_url = env.get("OPENAI_API_URL", "").strip()
    return {
        "ollama-cloud": ProviderConfig(
            name="ollama-cloud",
            type="systemone",
            base_url=systemone_api_url.rstrip("/") or "https://ollama.com",
            model="clef",
            api_key_env="SYSTEMONE_API_KEY",
            fallback_api_key_env="OLLAMA_API_KEY",
            requires_key=True,
        ),
        "ollama": ProviderConfig(
            name="ollama",
            type="systemone",
            base_url=_ollama_host(),
            model="clef",  # use "clef:cloud" to route through a signed-in local server
        ),
        "openai": ProviderConfig(
            name="openai",
            type="openai",
            base_url=openai_api_url.rstrip("/") or "https://api.openai.com/v1",
            model="gpt-5-mini",
            api_key_env="OPENAI_API_KEY",
            requires_key=True,
        ),
        "openrouter": ProviderConfig(
            name="openrouter",
            type="openai",
            base_url="https://openrouter.ai/api/v1",
            model="openai/gpt-5-mini",
            api_key_env="OPENROUTER_API_KEY",
            requires_key=True,
        ),
        "anthropic": ProviderConfig(
            name="anthropic",
            type="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-haiku-4-5",
            api_key_env="ANTHROPIC_API_KEY",
            requires_key=True,
        ),
    }


@dataclass
class Settings:
    providers: dict[str, ProviderConfig]
    default_provider: str = "ollama-cloud"
    fallback: list[str] = field(default_factory=list)
    timeout: float = 60.0
    config_path: str | None = None

    def provider(self, name: str | None) -> ProviderConfig:
        key = name or self.default_provider
        if key not in self.providers:
            known = ", ".join(sorted(self.providers))
            raise KeyError(f"Unknown provider '{key}'. Configured providers: {known}")
        return self.providers[key]


def _find_config_file() -> Path | None:
    explicit = os.environ.get("DECIDER_CONFIG")
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"DECIDER_CONFIG points to a missing file: {p}")
        return p
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()
    for p in (Path.cwd() / "decider.toml", xdg / "decider" / "config.toml"):
        if p.is_file():
            return p
    return None


_PROVIDER_KEYS = {
    "type", "base_url", "model", "api_key_env", "fallback_api_key_env", "api_key", "headers",
    "timeout", "json_mode", "logprobs", "temperature", "max_tokens", "requires_key",
}


def _apply_provider(existing: ProviderConfig | None, name: str, raw: dict[str, Any]) -> ProviderConfig:
    unknown = set(raw) - _PROVIDER_KEYS
    if unknown:
        raise ValueError(f"[providers.{name}] has unknown keys: {', '.join(sorted(unknown))}")
    if existing is None:
        missing = [k for k in ("type", "base_url", "model") if k not in raw]
        if missing:
            raise ValueError(f"[providers.{name}] is new and needs: {', '.join(missing)}")
        cfg = ProviderConfig(name=name, type=raw["type"], base_url=raw["base_url"], model=raw["model"])
    else:
        cfg = replace(existing)
    for k, v in raw.items():
        setattr(cfg, k, v)
    if cfg.type not in PROVIDER_TYPES:
        raise ValueError(f"[providers.{name}] type must be one of {PROVIDER_TYPES}, got '{cfg.type}'")
    if "requires_key" not in raw and existing is None:
        cfg.requires_key = bool(cfg.api_key_env or cfg.api_key)
    cfg.base_url = cfg.base_url.rstrip("/")
    return cfg


def load_settings() -> Settings:
    providers = builtin_providers()
    settings = Settings(providers=providers)

    path = _find_config_file()
    if path:
        settings.config_path = str(path)
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        defaults = data.get("defaults", {})
        for name, raw in data.get("providers", {}).items():
            providers[name] = _apply_provider(providers.get(name), name, raw)
        if "provider" in defaults:
            settings.default_provider = defaults["provider"]
        if "fallback" in defaults:
            settings.fallback = list(defaults["fallback"])
        if "timeout" in defaults:
            settings.timeout = float(defaults["timeout"])
        if "model" in defaults:
            dp = settings.default_provider
            if dp in providers:
                providers[dp] = replace(providers[dp], model=defaults["model"])

    env = os.environ
    if env.get("DECIDER_PROVIDER"):
        settings.default_provider = env["DECIDER_PROVIDER"].strip()
    if "DECIDER_FALLBACK" in env:  # empty string clears the fallback chain
        settings.fallback = [s.strip() for s in env["DECIDER_FALLBACK"].split(",") if s.strip()]
    if env.get("DECIDER_TIMEOUT"):
        settings.timeout = float(env["DECIDER_TIMEOUT"])

    if settings.default_provider not in providers:
        raise ValueError(
            f"Default provider '{settings.default_provider}' is not configured. "
            f"Known: {', '.join(sorted(providers))}"
        )
    if env.get("DECIDER_MODEL"):
        dp = settings.default_provider
        providers[dp] = replace(providers[dp], model=env["DECIDER_MODEL"].strip())
    for fb in settings.fallback:
        if fb not in providers:
            raise ValueError(f"Fallback provider '{fb}' is not configured.")
    return settings
