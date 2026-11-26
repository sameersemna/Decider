from dataclasses import replace

import pytest

from decider.config import (
    ProviderConfig,
    builtin_providers,
    load_settings,
)


def test_builtin_provider_defaults_and_key_resolution(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_KEY", "cloud-key")
    settings = load_settings()
    cloud = settings.provider("ollama-cloud")
    assert cloud.base_url == "https://ollama.com"
    assert cloud.model == "clef"
    assert cloud.requires_key is True
    assert cloud.resolved_key() == "cloud-key"
    assert cloud.describe()["api_key_present"] is True


def test_systemone_aliases_override_legacy_values(monkeypatch):
    monkeypatch.setenv("SYSTEMONE_API_KEY", "systemone-key")
    monkeypatch.setenv("OLLAMA_API_KEY", "legacy-key")
    monkeypatch.setenv("SYSTEMONE_API_URL", "https://jev.example/v1/")
    cloud = load_settings().provider("ollama-cloud")
    assert cloud.resolved_key() == "systemone-key"
    assert cloud.base_url == "https://jev.example/v1"
    assert cloud.describe()["api_key_env"] == "SYSTEMONE_API_KEY"


def test_systemone_alias_falls_back_to_ollama_key(monkeypatch):
    monkeypatch.delenv("SYSTEMONE_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_API_KEY", "legacy-key")
    cloud = load_settings().provider("ollama-cloud")
    assert cloud.resolved_key() == "legacy-key"


def test_openai_alias_url_and_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_API_URL", "http://router.local/v1/")
    openai = load_settings().provider("openai")
    assert openai.resolved_key() == "openai-key"
    assert openai.base_url == "http://router.local/v1"


def test_ollama_host_normalization(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    settings = load_settings()
    assert settings.provider("ollama").base_url == "http://localhost:11434"

    monkeypatch.setenv("OLLAMA_HOST", "gb10.local")
    assert load_settings().provider("ollama").base_url == "http://gb10.local:11434"

    monkeypatch.setenv("OLLAMA_HOST", "https://gb10.local/custom/")
    assert load_settings().provider("ollama").base_url == "https://gb10.local:11434/custom"


def test_environment_precedence(monkeypatch):
    monkeypatch.setenv("DECIDER_PROVIDER", "ollama")
    monkeypatch.setenv("DECIDER_MODEL", "clef-test")
    monkeypatch.setenv("DECIDER_FALLBACK", "openai, ollama,")
    monkeypatch.setenv("DECIDER_TIMEOUT", "12.5")
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    settings = load_settings()
    assert settings.default_provider == "ollama"
    assert settings.provider("ollama").model == "clef-test"
    assert settings.fallback == ["openai", "ollama"]
    assert settings.timeout == 12.5


def test_empty_fallback_environment_clears_chain(monkeypatch):
    monkeypatch.setenv("DECIDER_FALLBACK", "")
    settings = load_settings()
    assert settings.fallback == []


def test_explicit_config_file_is_required(monkeypatch, tmp_path):
    missing = tmp_path / "missing.toml"
    monkeypatch.setenv("DECIDER_CONFIG", str(missing))
    with pytest.raises(FileNotFoundError, match="DECIDER_CONFIG"):
        load_settings()


def test_toml_defaults_patch_builtin(monkeypatch, tmp_path):
    cfg = tmp_path / "decider.toml"
    cfg.write_text("""
[defaults]
provider = "ollama"
model = "clef-toml"
fallback = ["openai"]
timeout = 42

[providers.openai]
model = "gpt-test"
""")
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    monkeypatch.setenv("DECIDER_MODEL", "clef-env")
    monkeypatch.setenv("DECIDER_PROVIDER", "ollama")
    monkeypatch.setenv("DECIDER_FALLBACK", "")
    settings = load_settings()
    assert settings.config_path == str(cfg)
    assert settings.default_provider == "ollama"
    assert settings.provider("ollama").model == "clef-env"
    assert settings.provider("openai").model == "gpt-test"
    assert settings.fallback == []
    assert settings.timeout == 42


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        ('[providers.x]\ntype="weird"\nbase_url="x"\nmodel="m"\n', "type must be"),
        ('[providers.x]\ntype="openai"\nbase_url="x"\n', "needs"),
        ('[providers.x]\ntype="openai"\nmodel="m"\n', "needs"),
        ('[providers.x]\ntype="openai"\nbase_url="x"\nmodel="m"\nunknown=1\n', "unknown keys"),
    ],
)
def test_toml_invalid_provider_rejected(monkeypatch, tmp_path, config_text, message):
    cfg = tmp_path / "decider.toml"
    cfg.write_text(config_text)
    with pytest.raises(ValueError, match=message):
        load_settings()


def test_xdg_config_lookup(monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    cfg = xdg / "decider" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("""
[defaults]
provider = "ollama"
""")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    settings = load_settings()
    assert settings.config_path == str(cfg)


def test_unknown_default_and_fallback(monkeypatch):
    monkeypatch.setenv("DECIDER_PROVIDER", "missing")
    with pytest.raises(ValueError, match="not configured"):
        load_settings()
    monkeypatch.delenv("DECIDER_PROVIDER")
    monkeypatch.setenv("DECIDER_FALLBACK", "missing")
    with pytest.raises(ValueError, match="Fallback provider"):
        load_settings()


def test_provider_config_replace_and_resolved_key(monkeypatch):
    cfg = ProviderConfig(
        name="test",
        type="openai",
        base_url="https://example.test/v1",
        model="test-model",
        api_key_env="TEST_KEY",
    )
    monkeypatch.setenv("TEST_KEY", "resolved")
    assert cfg.resolved_key() == "resolved"
    copied = replace(cfg, model="other")
    assert cfg.model == "test-model"
    assert copied.model == "other"


def test_builtin_providers_do_not_share_mutable_objects():
    first = builtin_providers()
    second = builtin_providers()
    assert first is not second
    assert first["ollama"] is not second["ollama"]
