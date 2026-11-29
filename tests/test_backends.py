import json

import httpx
import pytest

from conftest import run
from privacy_router import (
    BackendRequestError,
    BackendUnavailable,
    CloudKeyswapBackend,
    FakeBackend,
    OllamaBackend,
)
from privacy_router.backends import CompletionRequest

CANARY = "quokka-canary-4411"


def req(content="hello", **params):
    return CompletionRequest(messages=[{"role": "user", "content": content}], params=params)


def client_for(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestOllama:
    def test_request_shape_and_response_mapping(self):
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "hi there"}, "prompt_eval_count": 7, "eval_count": 3, "done_reason": "stop"},
            )

        backend = OllamaBackend("llama3.1:8b", base_url="http://ollama:11434/", client=client_for(handler))
        result = run(backend.complete(req(temperature=0.3, max_tokens=64)))
        assert seen["url"] == "http://ollama:11434/api/chat"
        assert seen["body"]["model"] == "llama3.1:8b"
        assert seen["body"]["stream"] is False
        assert seen["body"]["options"] == {"temperature": 0.3, "num_predict": 64}
        assert (result.text, result.prompt_tokens, result.completion_tokens) == ("hi there", 7, 3)

    def test_multimodal_content_flattened_and_data_url_image_forwarded(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"message": {"content": "ok"}})

        backend = OllamaBackend("llava", client=client_for(handler))
        content = [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]
        run(backend.complete(CompletionRequest(messages=[{"role": "user", "content": content}])))
        msg = seen["body"]["messages"][0]
        assert msg["content"] == "describe" and msg["images"] == ["QUJD"]

    def test_remote_image_url_is_rejected_rather_than_fetched(self):
        backend = OllamaBackend("llava", client=client_for(lambda r: httpx.Response(200, json={})))
        content = [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
        with pytest.raises(BackendRequestError):
            run(backend.complete(CompletionRequest(messages=[{"role": "user", "content": content}])))

    @pytest.mark.parametrize("status", [500, 502, 503, 429, 401, 403])
    def test_unavailable_statuses(self, status):
        backend = OllamaBackend("m", client=client_for(lambda r: httpx.Response(status, text=CANARY)))
        with pytest.raises(BackendUnavailable) as err:
            run(backend.complete(req(CANARY)))
        assert CANARY not in str(err.value)

    def test_client_error_is_a_request_error(self):
        backend = OllamaBackend("m", client=client_for(lambda r: httpx.Response(400, text="bad")))
        with pytest.raises(BackendRequestError):
            run(backend.complete(req()))

    def test_connection_error_is_unavailable_and_message_has_no_url_or_body(self):
        def handler(request):
            raise httpx.ConnectError(f"cannot connect to {request.url} with {CANARY}")

        backend = OllamaBackend("m", client=client_for(handler))
        with pytest.raises(BackendUnavailable) as err:
            run(backend.complete(req(CANARY)))
        assert CANARY not in str(err.value) and "ConnectError" in str(err.value)

    @pytest.mark.parametrize("payload", [{}, {"message": {}}, {"message": {"content": 5}}])
    def test_malformed_response_is_unavailable(self, payload):
        backend = OllamaBackend("m", client=client_for(lambda r: httpx.Response(200, json=payload)))
        with pytest.raises(BackendUnavailable):
            run(backend.complete(req()))


class TestCloudKeyswap:
    def test_request_shape_auth_and_usage(self):
        seen = {}

        def handler(request):
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("authorization")
            seen["tenant"] = request.headers.get("x-tenant")
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 5},
                },
            )

        backend = CloudKeyswapBackend(
            "gpt-4o-mini",
            base_url="https://gateway.internal/",
            api_key="proxy-token",
            extra_headers={"x-tenant": "acme"},
            client=client_for(handler),
        )
        result = run(backend.complete(req(temperature=0.1, seed=3, junk=1)))
        assert seen["url"] == "https://gateway.internal/v1/chat/completions"
        assert seen["auth"] == "Bearer proxy-token" and seen["tenant"] == "acme"
        assert seen["body"] == {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.1,
            "seed": 3,
        }
        assert (result.text, result.prompt_tokens, result.completion_tokens, result.finish_reason) == ("done", 11, 5, "length")

    def test_no_authorization_header_when_proxy_holds_the_key(self):
        seen = {}

        def handler(request):
            seen["auth"] = request.headers.get("authorization")
            return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

        backend = CloudKeyswapBackend("m", base_url="http://swap", client=client_for(handler))
        result = run(backend.complete(req()))
        assert seen["auth"] is None
        assert result.prompt_tokens is None  # usage absent -> pipeline estimates

    @pytest.mark.parametrize("status,exc", [(429, BackendUnavailable), (503, BackendUnavailable), (401, BackendUnavailable), (422, BackendRequestError)])
    def test_status_mapping(self, status, exc):
        backend = CloudKeyswapBackend("m", base_url="http://x", client=client_for(lambda r: httpx.Response(status)))
        with pytest.raises(exc):
            run(backend.complete(req()))

    def test_timeout_is_unavailable(self):
        def handler(request):
            raise httpx.ReadTimeout(f"timed out {CANARY}")

        backend = CloudKeyswapBackend("m", base_url="http://x", client=client_for(handler))
        with pytest.raises(BackendUnavailable) as err:
            run(backend.complete(req(CANARY)))
        assert CANARY not in str(err.value)

    @pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {"content": None}}]}])
    def test_malformed_response(self, payload):
        backend = CloudKeyswapBackend("m", base_url="http://x", client=client_for(lambda r: httpx.Response(200, json=payload)))
        with pytest.raises(BackendUnavailable):
            run(backend.complete(req()))


class TestFakeBackend:
    def test_records_calls_and_recovers_after_fail_next(self):
        fake = FakeBackend("m")
        fake.fail_next(2)
        for _ in range(2):
            with pytest.raises(BackendUnavailable):
                run(fake.complete(req()))
        assert run(fake.complete(req())).text.startswith("[fake:m]")
        assert len(fake.calls) == 3
