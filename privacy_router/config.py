"""Model registry, pricing, and environment-driven settings.

Prices are *configuration*, not facts baked into the code. The defaults below
are illustrative reference prices (USD per 1M tokens) with the date they were
recorded in ``prices_as_of``. Override them with the environment variables
below or by building your own ``ModelRegistry`` before relying on any cost
figure.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

from .types import Route

DEFAULT_PRICES_AS_OF = "2024-12-01"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    route: Route
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_per_mtok + completion_tokens * self.output_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class ModelRegistry:
    models: Mapping[Route, ModelSpec]
    prices_as_of: str = DEFAULT_PRICES_AS_OF
    currency: str = "USD"

    def __post_init__(self) -> None:
        missing = [r.value for r in Route if r not in self.models]
        if missing:
            raise ValueError(f"registry is missing routes: {', '.join(missing)}")

    def spec(self, route: Route) -> ModelSpec:
        return self.models[route]

    def cost(self, route: Route, prompt_tokens: int, completion_tokens: int) -> float:
        return self.models[route].cost(prompt_tokens, completion_tokens)

    @classmethod
    def default(
        cls,
        *,
        local_model: str = "llama3.1:8b",
        cheap_model: str = "gpt-4o-mini",
        strong_model: str = "gpt-4o",
        prices_as_of: str = DEFAULT_PRICES_AS_OF,
        cheap_prices: tuple = (0.15, 0.60),
        strong_prices: tuple = (2.50, 10.00),
    ) -> "ModelRegistry":
        return cls(
            models={
                # Local inference has no per-token fee; hardware/energy cost is out of scope.
                Route.LOCAL: ModelSpec(local_model, Route.LOCAL, 0.0, 0.0),
                Route.CLOUD_CHEAP: ModelSpec(cheap_model, Route.CLOUD_CHEAP, *cheap_prices),
                Route.CLOUD_STRONG: ModelSpec(strong_model, Route.CLOUD_STRONG, *strong_prices),
            },
            prices_as_of=prices_as_of,
        )


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a number") from exc


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    return int(_env_float(env, key, float(default)))


def _env_bool(env: Mapping[str, str], key: str, default: bool = False) -> bool:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    registry: ModelRegistry = field(default_factory=ModelRegistry.default)

    # Backends
    use_fake_backends: bool = False
    ollama_base_url: str = "http://localhost:11434"
    cloud_base_url: str = "https://api.openai.com"
    cloud_api_key: Optional[str] = None
    local_timeout_s: float = 120.0
    cloud_timeout_s: float = 60.0

    # Circuit breakers
    breaker_failure_threshold: int = 3
    breaker_recovery_timeout_s: float = 30.0

    # Router policy
    strong_threshold: float = 0.5

    # Limits
    max_input_chars: int = 1_000_000

    # Server
    server_api_key: Optional[str] = None
    audit_path: Optional[str] = None
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, *, load_dotenv: bool = True) -> "Settings":
        if env is None:
            if load_dotenv:
                try:
                    from dotenv import load_dotenv as _load

                    _load()
                except ImportError:  # pragma: no cover - python-dotenv is a hard dependency
                    pass
            env = os.environ

        registry = ModelRegistry.default(
            local_model=env.get("PRIVACY_ROUTER_LOCAL_MODEL", "llama3.1:8b"),
            cheap_model=env.get("PRIVACY_ROUTER_CHEAP_MODEL", "gpt-4o-mini"),
            strong_model=env.get("PRIVACY_ROUTER_STRONG_MODEL", "gpt-4o"),
            prices_as_of=env.get("PRIVACY_ROUTER_PRICES_AS_OF", DEFAULT_PRICES_AS_OF),
            cheap_prices=(
                _env_float(env, "PRIVACY_ROUTER_CHEAP_INPUT_PER_MTOK", 0.15),
                _env_float(env, "PRIVACY_ROUTER_CHEAP_OUTPUT_PER_MTOK", 0.60),
            ),
            strong_prices=(
                _env_float(env, "PRIVACY_ROUTER_STRONG_INPUT_PER_MTOK", 2.50),
                _env_float(env, "PRIVACY_ROUTER_STRONG_OUTPUT_PER_MTOK", 10.00),
            ),
        )
        return cls(
            registry=registry,
            use_fake_backends=_env_bool(env, "PRIVACY_ROUTER_FAKE"),
            ollama_base_url=env.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            cloud_base_url=env.get("PRIVACY_ROUTER_CLOUD_BASE_URL", "https://api.openai.com"),
            cloud_api_key=env.get("PRIVACY_ROUTER_CLOUD_API_KEY") or None,
            local_timeout_s=_env_float(env, "PRIVACY_ROUTER_LOCAL_TIMEOUT_S", 120.0),
            cloud_timeout_s=_env_float(env, "PRIVACY_ROUTER_CLOUD_TIMEOUT_S", 60.0),
            breaker_failure_threshold=_env_int(env, "PRIVACY_ROUTER_BREAKER_FAILURES", 3),
            breaker_recovery_timeout_s=_env_float(env, "PRIVACY_ROUTER_BREAKER_RECOVERY_S", 30.0),
            strong_threshold=_env_float(env, "PRIVACY_ROUTER_STRONG_THRESHOLD", 0.5),
            max_input_chars=_env_int(env, "PRIVACY_ROUTER_MAX_INPUT_CHARS", 1_000_000),
            server_api_key=env.get("PRIVACY_ROUTER_API_KEY") or None,
            audit_path=env.get("PRIVACY_ROUTER_AUDIT_PATH") or None,
            host=env.get("PRIVACY_ROUTER_HOST", "127.0.0.1"),
            port=_env_int(env, "PRIVACY_ROUTER_PORT", 8000),
        )
