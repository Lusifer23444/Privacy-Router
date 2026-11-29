import pytest

from conftest import Rig, run
from privacy_router import (
    Attachment,
    BackendRequestError,
    BackendUnavailable,
    BreakerState,
    InvalidRequestError,
    LocalBackendUnavailable,
    NoBackendAvailable,
    Route,
)
from privacy_router import testing as T

SENSITIVE = f"My Aadhaar is {T.aadhaar(1, ' ')}, summarise my KYC status"
SIMPLE = "What is the capital of France?"
COMPLEX = "Implement an LRU cache in Python with unit tests"


class TestRouting:
    def test_sensitive_goes_local_and_cloud_is_untouched(self, rig):
        result = rig.chat(SENSITIVE)
        assert result.route is Route.LOCAL
        assert len(rig.local.calls) == 1
        assert rig.cheap.calls == [] and rig.strong.calls == []

    def test_simple_clean_goes_cheap(self, rig):
        result = rig.chat(SIMPLE)
        assert result.route is Route.CLOUD_CHEAP and result.model == rig.registry.spec(Route.CLOUD_CHEAP).id
        assert rig.local.calls == [] and rig.strong.calls == []

    def test_complex_clean_goes_strong(self, rig):
        assert rig.chat(COMPLEX).route is Route.CLOUD_STRONG

    def test_result_carries_reasons_usage_and_cost(self, rig):
        r = rig.chat(COMPLEX)
        assert "COMPLEX" in r.reasons
        assert r.prompt_tokens > 0 and r.completion_tokens > 0
        assert r.cost_usd > 0
        assert rig.chat(SENSITIVE).cost_usd == 0.0  # local has no per-token fee

    def test_plan_is_a_dry_run(self, rig):
        plan = rig.router.plan([{"role": "user", "content": SENSITIVE}])
        assert plan.decision.route is Route.LOCAL
        assert plan.detector_ms >= 0
        assert not any(b.calls for b in rig.backends.values())

    def test_sync_wrapper(self, rig):
        r = rig.router.chat_sync([{"role": "user", "content": SIMPLE}])
        assert r.route is Route.CLOUD_CHEAP

    def test_params_are_passed_through_and_unknown_dropped(self, rig):
        rig.chat(SIMPLE, temperature=0.2, max_tokens=50, bogus="x")
        assert dict(rig.cheap.calls[0].params) == {"temperature": 0.2, "max_tokens": 50}


class TestFullContextScanning:
    def test_pii_in_earlier_turn_keeps_request_local(self, rig):
        messages = [
            {"role": "user", "content": f"my card is {T.card('4', 16, 1, ' ')}"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": SIMPLE},
        ]
        r = run(rig.router.chat(messages))
        assert r.route is Route.LOCAL and rig.cheap.calls == []

    def test_pii_in_system_prompt(self, rig):
        r = run(rig.router.chat([
            {"role": "system", "content": f"admin key {T.github_token()}"},
            {"role": "user", "content": SIMPLE},
        ]))
        assert r.route is Route.LOCAL

    def test_pii_in_attachment(self, rig):
        r = rig.chat(SIMPLE, attachments=[Attachment(f"PAN {T.pan(1)}", name="kyc.txt")])
        assert r.route is Route.LOCAL

    def test_pii_in_attachment_filename(self, rig):
        r = rig.chat(SIMPLE, attachments=[Attachment("hello", name=f"{T.aadhaar(2)}.pdf")])
        assert r.route is Route.LOCAL

    def test_pii_in_retrieved_context(self, rig):
        r = rig.chat(SIMPLE, context=["doc 1: fine", f"doc 2: mail ravi.k@example.com"])
        assert r.route is Route.LOCAL and rig.cheap.calls == []

    def test_clean_attachment_and_context_are_sent_to_the_model(self, rig):
        rig.chat(SIMPLE, attachments=["alpha text"], context=["beta text"])
        sent = rig.cheap.calls[0].messages
        flat = " ".join(m["content"] for m in sent)
        assert "alpha text" in flat and "beta text" in flat

    def test_pii_in_tool_call_arguments(self, rig):
        r = run(rig.router.chat([
            {"role": "user", "content": SIMPLE},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": f'{{"pan": "{T.pan(3)}"}}'}}
            ]},
        ]))
        assert r.route is Route.LOCAL

    def test_image_content_is_uninspectable_so_local(self, rig):
        r = run(rig.router.chat([{"role": "user", "content": [
            {"type": "text", "text": "what is in this picture?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ]}]))
        assert r.route is Route.LOCAL
        assert "UNINSPECTABLE_CONTENT" in r.reasons
        assert rig.cheap.calls == [] and rig.strong.calls == []

    def test_unknown_message_field_with_non_string_value_fails_closed(self, rig):
        r = run(rig.router.chat([{"role": "user", "content": SIMPLE, "audio": {"id": "a1"}}]))
        assert r.route is Route.LOCAL


class TestFailClosed:
    def test_detector_crash_routes_local(self):
        class Boom:
            name = "boom"

            def scan(self, i, text):
                raise RuntimeError("kaboom")

        rig = Rig(detectors=[Boom()])
        r = rig.chat(SIMPLE)
        assert r.route is Route.LOCAL and "DETECTOR_ERROR" in r.reasons
        assert rig.cheap.calls == []

    def test_scoring_crash_routes_local(self, monkeypatch):
        import privacy_router.client as client

        def boom(_):
            raise RuntimeError("scorer exploded")

        monkeypatch.setattr(client, "score_complexity", boom)
        rig = Rig()
        r = rig.chat(SIMPLE)
        assert r.route is Route.LOCAL and "UNCERTAIN_STATE" in r.reasons

    def test_local_down_is_a_hard_error_and_cloud_is_never_used(self, rig):
        rig.local.set_failing()
        with pytest.raises(LocalBackendUnavailable):
            rig.chat(SENSITIVE)
        assert rig.cheap.calls == [] and rig.strong.calls == []

    def test_local_breaker_open_is_a_hard_error_and_cloud_is_never_used(self, rig):
        rig.local.set_failing()
        for _ in range(2):  # threshold is 2 in the rig
            with pytest.raises(LocalBackendUnavailable):
                rig.chat(SENSITIVE)
        assert rig.breakers[Route.LOCAL].state is BreakerState.OPEN
        calls_before = len(rig.local.calls)
        with pytest.raises(LocalBackendUnavailable):
            rig.chat(SENSITIVE)
        assert len(rig.local.calls) == calls_before  # breaker short-circuited
        assert rig.cheap.calls == [] and rig.strong.calls == []

    def test_local_recovers_after_probe(self, rig):
        rig.local.set_failing()
        for _ in range(2):
            with pytest.raises(LocalBackendUnavailable):
                rig.chat(SENSITIVE)
        rig.local.set_failing(None)
        rig.clock[0] = 10.0
        assert rig.chat(SENSITIVE).route is Route.LOCAL
        assert rig.breakers[Route.LOCAL].state is BreakerState.CLOSED


class TestFallback:
    def test_cheap_breaker_open_falls_back_to_strong(self, rig):
        rig.cheap.set_failing()
        # Trip the cheap breaker (threshold 2); each failing call falls back successfully.
        for _ in range(2):
            r = rig.chat(SIMPLE)
            assert r.route is Route.CLOUD_STRONG and r.fallback_used
        assert rig.breakers[Route.CLOUD_CHEAP].state is BreakerState.OPEN
        cheap_calls = len(rig.cheap.calls)
        r = rig.chat(SIMPLE)
        assert r.route is Route.CLOUD_STRONG and "FALLBACK_USED" in r.reasons
        assert len(rig.cheap.calls) == cheap_calls  # skipped entirely
        assert rig.local.calls == []

    def test_strong_down_falls_back_to_cheap(self, rig):
        rig.strong.set_failing()
        r = rig.chat(COMPLEX)
        assert r.route is Route.CLOUD_CHEAP and r.fallback_used
        assert rig.local.calls == []

    def test_all_cloud_down_raises_no_backend_and_never_uses_local(self, rig):
        rig.cheap.set_failing()
        rig.strong.set_failing()
        with pytest.raises(NoBackendAvailable):
            rig.chat(SIMPLE)
        assert rig.local.calls == []

    def test_request_error_does_not_trip_breaker_or_fall_back(self, rig):
        rig.cheap.set_failing(BackendRequestError)
        for _ in range(5):
            with pytest.raises(BackendRequestError):
                rig.chat(SIMPLE)
        assert rig.breakers[Route.CLOUD_CHEAP].state is BreakerState.CLOSED
        assert rig.strong.calls == []

    def test_cheap_recovers_after_half_open_probe(self, rig):
        rig.cheap.fail_next(2)
        rig.chat(SIMPLE); rig.chat(SIMPLE)
        assert rig.breakers[Route.CLOUD_CHEAP].state is BreakerState.OPEN
        rig.clock[0] = 10.0
        r = rig.chat(SIMPLE)
        assert r.route is Route.CLOUD_CHEAP and not r.fallback_used
        assert rig.breakers[Route.CLOUD_CHEAP].state is BreakerState.CLOSED


class TestValidation:
    @pytest.mark.parametrize(
        "messages",
        [[], None, "hi", [{"role": "user"}, "x"], [{"role": "wizard", "content": "x"}]],
    )
    def test_bad_messages(self, rig, messages):
        with pytest.raises(InvalidRequestError):
            run(rig.router.chat(messages))

    def test_oversized_input_rejected(self):
        rig = Rig(max_input_chars=100)
        from privacy_router import InputTooLargeError

        with pytest.raises(InputTooLargeError):
            rig.chat("x" * 101)
        assert not any(b.calls for b in rig.backends.values())

    def test_missing_backend_route_rejected(self):
        from privacy_router import FakeBackend, PrivacyRouter

        with pytest.raises(ValueError):
            PrivacyRouter({Route.LOCAL: FakeBackend("m")})

    def test_developer_role_is_mapped_to_system(self, rig):
        run(rig.router.chat([{"role": "developer", "content": "be brief"}, {"role": "user", "content": SIMPLE}]))
        assert [m["role"] for m in rig.cheap.calls[0].messages] == ["system", "user"]


class TestLargeInput:
    def test_large_input_is_scanned_off_loop_and_still_routed_local(self, rig):
        text = ("filler words " * 6000) + f" Aadhaar {T.aadhaar(5, ' ')}"
        assert len(text) > 50_000
        r = rig.chat(text)
        assert r.route is Route.LOCAL and rig.cheap.calls == []
