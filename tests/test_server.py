import json

import pytest
from fastapi.testclient import TestClient

from conftest import Rig
from privacy_router import Route, Settings
from privacy_router import testing as T
from privacy_router.server import create_app

CANARY = "narwhal-canary-9001"


def make_client(rig=None, **settings_kwargs):
    rig = rig or Rig()
    app = create_app(router=rig.router, settings=Settings(**settings_kwargs))
    return TestClient(app), rig


def post(client, content, **extra):
    body = {"model": "anything-the-client-says", "messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body)


def test_openai_response_shape_and_route_header():
    client, rig = make_client()
    r = post(client, "What is the capital of France?")
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == rig.registry.spec(Route.CLOUD_CHEAP).id  # client's model field is ignored
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
    assert r.headers["x-privacy-router-route"] == "CLOUD_CHEAP"


def test_sensitive_request_stays_local_over_http():
    client, rig = make_client()
    r = post(client, f"my pan is {T.pan(1)}")
    assert r.status_code == 200
    assert r.headers["x-privacy-router-route"] == "LOCAL"
    assert rig.cheap.calls == [] and rig.strong.calls == []


def test_local_down_returns_503_and_nothing_goes_to_cloud():
    client, rig = make_client()
    rig.local.set_failing()
    r = post(client, f"card {T.card('4', 16, 1, ' ')}")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "local_backend_unavailable"
    assert rig.cheap.calls == [] and rig.strong.calls == []


def test_all_cloud_down_returns_503():
    client, rig = make_client()
    rig.cheap.set_failing(); rig.strong.set_failing()
    r = post(client, "hello")
    assert r.status_code == 503 and r.json()["error"]["code"] == "no_backend_available"


def test_buffered_streaming():
    client, _ = make_client()
    r = post(client, "hello", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = [line[len("data: "):] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"]["content"].startswith("[fake:")
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "extra",
    [{"tools": [{"type": "function"}]}, {"functions": [{}]}, {"tool_choice": "auto"}, {"response_format": {"type": "json_object"}}, {"n": 2}],
)
def test_unsupported_parameters_are_rejected_not_silently_dropped(extra):
    client, rig = make_client()
    r = post(client, "hello", **extra)
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_parameter"
    assert not any(b.calls for b in rig.backends.values())


def test_validation_errors_do_not_echo_the_request():
    client, _ = make_client()
    r = client.post("/v1/chat/completions", json={"messages": f"{CANARY} not a list"})
    assert r.status_code == 400
    assert CANARY not in r.text


def test_invalid_role_is_400_without_echo():
    client, _ = make_client()
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "wizard", "content": CANARY}]})
    assert r.status_code == 400 and CANARY not in r.text


def test_oversized_input_is_413():
    rig = Rig(max_input_chars=50)
    client, _ = make_client(rig)
    assert post(client, "x" * 51).status_code == 413


def test_api_key_enforced_when_configured():
    client, _ = make_client(server_api_key="s3cret")
    assert post(client, "hi").status_code == 401
    body = {"messages": [{"role": "user", "content": "hi"}]}
    ok = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    bad = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401
    assert client.get("/v1/models").status_code == 401
    assert client.get("/healthz").status_code == 200


def test_healthz_reports_breaker_states():
    client, rig = make_client()
    data = client.get("/healthz").json()
    assert data["status"] == "ok"
    assert data["breakers"] == {"LOCAL": "CLOSED", "CLOUD_CHEAP": "CLOSED", "CLOUD_STRONG": "CLOSED"}


def test_models_endpoint():
    client, _ = make_client()
    assert client.get("/v1/models").json()["data"][0]["id"] == "privacy-router-auto"


def test_request_with_content_parts_and_image_goes_local():
    client, rig = make_client()
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]}]}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200 and r.headers["x-privacy-router-route"] == "LOCAL"
    assert rig.cheap.calls == []


def test_audit_written_for_http_requests_without_prompt_text():
    client, rig = make_client()
    post(client, f"{CANARY} what is the capital of France?")
    assert len(rig.sink.lines) == 1
    assert CANARY not in rig.sink.lines[0]


def test_fake_mode_app_builds_from_settings():
    app = create_app(settings=Settings(use_fake_backends=True))
    client = TestClient(app)
    r = post(client, "hello")
    assert r.status_code == 200
