"""Local backend: Ollama's native ``/api/chat``.

Nothing here talks to anything except the configured Ollama URL.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

import httpx

from ..errors import BackendRequestError, BackendUnavailable
from ..messages import message_text
from .base import Backend, CompletionRequest, CompletionResult

_DATA_URL = re.compile(r"^data:[^;,]+;base64,(.+)$", re.DOTALL)
_OPTION_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "max_tokens": "num_predict",
    "seed": "seed",
    "stop": "stop",
    "frequency_penalty": "frequency_penalty",
    "presence_penalty": "presence_penalty",
}


def _to_ollama_message(message: Mapping[str, Any]) -> Dict[str, Any]:
    role = message.get("role", "user")
    if role == "function":
        role = "tool"
    out: Dict[str, Any] = {"role": role, "content": message_text(message)}
    images: List[str] = []
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "image_url":
                url = part.get("image_url")
                url = url.get("url") if isinstance(url, Mapping) else url
                m = _DATA_URL.match(url) if isinstance(url, str) else None
                if not m:
                    # Ollama needs inline base64; a remote URL would have to be
                    # fetched by us, which we do not do.
                    raise BackendRequestError("image must be a base64 data URL for the local backend")
                images.append(m.group(1))
    if images:
        out["images"] = images
    return out


class OllamaBackend(Backend):
    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None

    async def complete(self, request: CompletionRequest) -> CompletionResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [_to_ollama_message(m) for m in request.messages],
            "stream": False,
        }
        options = {
            dst: request.params[src] for src, dst in _OPTION_MAP.items() if request.params.get(src) is not None
        }
        if options:
            payload["options"] = options

        try:
            resp = await self._client.post(f"{self._base_url}/api/chat", json=payload)
        except httpx.HTTPError as exc:
            # Exception text can echo the URL or body; keep only its type.
            raise BackendUnavailable(f"ollama transport error: {type(exc).__name__}") from None

        if resp.status_code >= 500 or resp.status_code in (401, 403, 408, 429):
            raise BackendUnavailable(f"ollama returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise BackendRequestError(f"ollama rejected the request (HTTP {resp.status_code})")

        try:
            data = resp.json()
            text = data["message"]["content"]
            if not isinstance(text, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            raise BackendUnavailable("ollama returned a malformed response") from None

        return CompletionResult(
            text=text,
            model=self.model,
            prompt_tokens=_opt_int(data.get("prompt_eval_count")),
            completion_tokens=_opt_int(data.get("eval_count")),
            finish_reason="length" if data.get("done_reason") == "length" else "stop",
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _opt_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
