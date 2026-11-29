import pytest

from privacy_router import ModelRegistry, ModelSpec, Route, Settings
from privacy_router.config import DEFAULT_PRICES_AS_OF


def test_default_registry_has_all_routes_and_a_price_date():
    reg = ModelRegistry.default()
    assert set(reg.models) == set(Route)
    assert reg.prices_as_of == DEFAULT_PRICES_AS_OF
    assert reg.spec(Route.LOCAL).input_per_mtok == 0 and reg.spec(Route.LOCAL).output_per_mtok == 0


def test_cost_arithmetic():
    spec = ModelSpec("m", Route.CLOUD_CHEAP, input_per_mtok=2.0, output_per_mtok=8.0)
    assert spec.cost(1_000_000, 500_000) == pytest.approx(2.0 + 4.0)
    assert spec.cost(0, 0) == 0


def test_registry_requires_every_route():
    with pytest.raises(ValueError):
        ModelRegistry(models={Route.LOCAL: ModelSpec("m", Route.LOCAL, 0, 0)})


def test_settings_from_env_overrides():
    env = {
        "PRIVACY_ROUTER_LOCAL_MODEL": "qwen2.5:7b",
        "PRIVACY_ROUTER_CHEAP_MODEL": "cheap-x",
        "PRIVACY_ROUTER_STRONG_MODEL": "strong-y",
        "PRIVACY_ROUTER_CHEAP_INPUT_PER_MTOK": "0.5",
        "PRIVACY_ROUTER_PRICES_AS_OF": "2026-11-01",
        "PRIVACY_ROUTER_CLOUD_BASE_URL": "http://keyswap:9000",
        "PRIVACY_ROUTER_CLOUD_API_KEY": "k",
        "PRIVACY_ROUTER_FAKE": "yes",
        "PRIVACY_ROUTER_BREAKER_FAILURES": "5",
        "PRIVACY_ROUTER_STRONG_THRESHOLD": "0.6",
        "PRIVACY_ROUTER_API_KEY": "inbound",
        "PRIVACY_ROUTER_PORT": "9999",
    }
    s = Settings.from_env(env)
    assert s.registry.spec(Route.LOCAL).id == "qwen2.5:7b"
    assert s.registry.spec(Route.CLOUD_CHEAP).id == "cheap-x"
    assert s.registry.spec(Route.CLOUD_CHEAP).input_per_mtok == 0.5
    assert s.registry.prices_as_of == "2026-11-01"
    assert s.cloud_base_url == "http://keyswap:9000" and s.cloud_api_key == "k"
    assert s.use_fake_backends and s.breaker_failure_threshold == 5
    assert s.strong_threshold == 0.6 and s.server_api_key == "inbound" and s.port == 9999


def test_settings_defaults_with_empty_env():
    s = Settings.from_env({})
    assert not s.use_fake_backends and s.cloud_api_key is None and s.server_api_key is None
    assert s.ollama_base_url == "http://localhost:11434"


def test_bad_number_is_a_clear_error():
    with pytest.raises(ValueError, match="PRIVACY_ROUTER_STRONG_THRESHOLD"):
        Settings.from_env({"PRIVACY_ROUTER_STRONG_THRESHOLD": "high"})
