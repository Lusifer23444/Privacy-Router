"""OpenAI-compatible reverse proxy: ``POST /v1/chat/completions``.

Point any OpenAI SDK at ``http://host:8000/v1`` and the router decides, per
request, whether it goes to the local model, a cheap cloud model or a strong
cloud model. The ``model`` field in the request is ignored: choosing the model
is the router's job.

Supported: ``messages`` (string or text-part content, any roles), the sampling
parameters ``temperature``, ``top_p``, ``max_tokens``, ``stop``, ``seed``,
``frequency_penalty``, ``presence_penalty``, and ``stream`` (buffered: the full
answer is returned as a single SSE chunk). Rejected with HTTP 400: ``tools``,
``functions``, ``tool_choice``, ``function_call``, ``response_format``,
``logprobs`` and ``n`` > 1.

Error bodies never echo request content.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .client import ChatResult, PrivacyRouter
from .config import Settings
from .errors import (
    BackendRequestError,
    InputTooLargeError,
    InvalidRequestError,
    LocalBackendUnavailable,
    NoBackendAvailable,
)

_UNSUPPORTED_FIELDS = ("tools", "functions", "tool_choice", "function_call", "response_format", "logprobs")


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: List[Dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[Any] = None
    seed: Optional[int] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    n: Optional[int] = None


def _error(status: int, message: str, err_type: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": err_type, "code": code}},
    )


def _completion_body(result: ChatResult, created: int) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{result.request_id}",
        "object": "chat.completion",
        "created": created,
        "model": result.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": result.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
    }


async def _sse(result: ChatResult, created: int) -> AsyncIterator[str]:
    base = {
        "id": f"chatcmpl-{result.request_id}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": result.model,
    }
    first = dict(base, choices=[{"index": 0, "delta": {"role": "assistant", "content": result.text}, "finish_reason": None}])
    last = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": result.finish_reason}])
    yield f"data: {json.dumps(first)}\n\n"
    yield f"data: {json.dumps(last)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(router: Optional[PrivacyRouter] = None, settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    router = router or PrivacyRouter.from_settings(settings)
    api_key = settings.server_api_key

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await router.aclose()

    app = FastAPI(title="privacy-router", version=__version__, lifespan=lifespan)
    app.state.router = router

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default body echoes the offending input; ours does not.
        locs = ".".join(str(p) for p in (exc.errors()[0].get("loc", ()) if exc.errors() else ()))
        return _error(400, f"invalid request body (at: {locs or 'body'})", "invalid_request_error", "invalid_body")

    def _authorised(request: Request) -> bool:
        if not api_key:
            return True
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip(), api_key)

    @app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        return {"status": "ok", "version": __version__, "breakers": router.breaker_states()}

    @app.get("/v1/models")
    async def models(request: Request):
        if not _authorised(request):
            return _error(401, "invalid or missing API key", "authentication_error", "invalid_api_key")
        return {
            "object": "list",
            "data": [{"id": "privacy-router-auto", "object": "model", "created": 0, "owned_by": "privacy-router"}],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request):
        if not _authorised(request):
            return _error(401, "invalid or missing API key", "authentication_error", "invalid_api_key")

        extras = body.model_extra or {}
        for name in _UNSUPPORTED_FIELDS:
            if extras.get(name) not in (None, False):
                return _error(
                    400, f"parameter '{name}' is not supported by privacy-router", "invalid_request_error", "unsupported_parameter"
                )
        if body.n not in (None, 1):
            return _error(400, "parameter 'n' must be 1", "invalid_request_error", "unsupported_parameter")

        params = {
            "temperature": body.temperature,
            "top_p": body.top_p,
            "max_tokens": body.max_tokens,
            "stop": body.stop,
            "seed": body.seed,
            "frequency_penalty": body.frequency_penalty,
            "presence_penalty": body.presence_penalty,
        }
        try:
            result = await router.chat(body.messages, **params)
        except InputTooLargeError:
            return _error(413, "request is too large", "invalid_request_error", "input_too_large")
        except InvalidRequestError as exc:
            return _error(400, str(exc), "invalid_request_error", "invalid_messages")
        except LocalBackendUnavailable:
            return _error(
                503,
                "this request must stay local and the local model is unavailable; it was not sent anywhere else",
                "service_unavailable",
                "local_backend_unavailable",
            )
        except NoBackendAvailable:
            return _error(503, "no cloud backend is currently available", "service_unavailable", "no_backend_available")
        except BackendRequestError:
            return _error(502, "the selected backend rejected the request", "upstream_error", "backend_rejected_request")

        created = int(time.time())
        headers = {
            "x-privacy-router-route": result.route.value,
            "x-privacy-router-request-id": result.request_id,
        }
        if body.stream:
            return StreamingResponse(_sse(result, created), media_type="text/event-stream", headers=headers)
        return JSONResponse(_completion_body(result, created), headers=headers)

    return app


def main() -> None:  # pragma: no cover - thin CLI wrapper
    import uvicorn

    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="privacy-router", description="OpenAI-compatible privacy router")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    args = parser.parse_args()
    uvicorn.run(create_app(settings=settings), host=args.host, port=args.port, log_level="info")


def __getattr__(name: str) -> Any:
    # `uvicorn privacy_router.server:app` works without building an app at import time.
    if name == "app":
        app = create_app()
        globals()["app"] = app
        return app
    raise AttributeError(name)


if __name__ == "__main__":  # pragma: no cover
    main()
