"""Cloud backend for any OpenAI-compatible endpoint, including key-swapper /
gateway proxies that inject the real provider key server-side.

Set ``api_key`` to send ``Authorization: Bearer <key>``; leave it ``None`` when
the proxy holds the credentials. ``extra_headers`` can carry a tenant id or
gateway token.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import httpx

from ..errors import BackendRequestError, BackendUnavailable
from .base import Backend, CompletionRequest, CompletionResult

_FORWARDED_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
)


class CloudKeyswapBackend(Backend):
    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: Optional[str] = None,
        extra_headers: Optional[Mapping[str, str]] = None,
        path: str = "/v1/chat/completions",
        timeout_s: float = 60.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.model = model
        self._url = base_url.rstrip("/") + path
        self._headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            self._headers.update(extra_headers)
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload: Dict[str, Any] = {"model": self.model, "messages": request.messages}
        for key in _FORWARDED_PARAMS:
            if request.params.get(key) is not None:
                payload[key] = request.params[key]

        try:
            resp = await self._client.post(self._url, json=payload, headers=self._headers)
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"cloud transport error: {type(exc).__name__}") from None

        if resp.status_code >= 500 or resp.status_code in (401, 403, 408, 429):
            raise BackendUnavailable(f"cloud returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise BackendRequestError(f"cloud rejected the request (HTTP {resp.status_code})")

        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError
        except (ValueError, KeyError, IndexError, TypeError):
            raise BackendUnavailable("cloud returned a malformed response") from None

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return CompletionResult(
            text=text,
            model=self.model,
            prompt_tokens=_opt_int(usage.get("prompt_tokens")),
            completion_tokens=_opt_int(usage.get("completion_tokens")),
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _opt_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
