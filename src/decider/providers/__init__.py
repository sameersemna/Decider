from decider.config import ProviderConfig
from decider.providers.base import Provider, ProviderError
from decider.providers.llm import AnthropicProvider, OpenAICompatibleProvider
from decider.providers.systemone import SystemOneProvider


def make_provider(cfg: ProviderConfig, default_timeout: float) -> Provider:
    cls = {
        "systemone": SystemOneProvider,
        "openai": OpenAICompatibleProvider,
        "anthropic": AnthropicProvider,
    }[cfg.type]
    return cls(cfg, timeout=cfg.timeout or default_timeout)


__all__ = ["Provider", "ProviderError", "make_provider"]
