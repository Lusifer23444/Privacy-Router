import pytest

from privacy_router import (
    Category,
    Complexity,
    Finding,
    Route,
    RouterPolicy,
    Segment,
    SegmentKind,
    decide,
    score_complexity,
)
from privacy_router.detect import DETECTOR_ERROR, UNINSPECTABLE_CONTENT

SIMPLE = Complexity(score=0.1)
COMPLEX = Complexity(score=0.9)


def finding(code="AADHAAR", category=Category.GOV_ID):
    return Finding(code, category, "rules", 0)


class TestDecide:
    def test_sensitive_goes_local_only(self):
        d = decide([finding()], SIMPLE)
        assert d.route is Route.LOCAL
        assert d.candidates == (Route.LOCAL,)
        assert "SENSITIVE_CONTENT" in d.reasons and "FOUND_AADHAAR" in d.reasons
        assert not d.fail_closed

    def test_sensitive_beats_complexity(self):
        assert decide([finding()], COMPLEX).route is Route.LOCAL

    @pytest.mark.parametrize("code", [DETECTOR_ERROR, UNINSPECTABLE_CONTENT])
    def test_scan_failures_fail_closed(self, code):
        d = decide([Finding(code, Category.SYSTEM, "x", 0)], COMPLEX)
        assert d.route is Route.LOCAL and d.fail_closed
        assert d.candidates == (Route.LOCAL,)
        assert code in d.reasons

    def test_missing_findings_is_uncertain_state(self):
        d = decide(None, SIMPLE)
        assert d.route is Route.LOCAL and d.fail_closed
        assert "UNCERTAIN_STATE" in d.reasons

    def test_missing_complexity_is_uncertain_state(self):
        d = decide([], None)
        assert d.route is Route.LOCAL and d.fail_closed
        assert d.complexity is None

    def test_clean_simple_goes_cheap_with_strong_fallback(self):
        d = decide([], SIMPLE)
        assert d.route is Route.CLOUD_CHEAP
        assert d.candidates == (Route.CLOUD_CHEAP, Route.CLOUD_STRONG)
        assert Route.LOCAL not in d.candidates

    def test_clean_complex_goes_strong_with_cheap_fallback(self):
        d = decide([], COMPLEX)
        assert d.route is Route.CLOUD_STRONG
        assert d.candidates == (Route.CLOUD_STRONG, Route.CLOUD_CHEAP)
        assert Route.LOCAL not in d.candidates

    def test_threshold_is_inclusive(self):
        assert decide([], Complexity(0.5)).route is Route.CLOUD_STRONG
        assert decide([], Complexity(0.4999)).route is Route.CLOUD_CHEAP

    def test_policy_can_disable_fallbacks(self):
        policy = RouterPolicy(cheap_may_fall_back_to_strong=False, strong_may_fall_back_to_cheap=False)
        assert decide([], SIMPLE, policy).candidates == (Route.CLOUD_CHEAP,)
        assert decide([], COMPLEX, policy).candidates == (Route.CLOUD_STRONG,)

    def test_accepts_any_iterable_and_is_deterministic(self):
        gen = (f for f in [finding("PAN"), finding("AADHAAR")])
        d1 = decide(gen, SIMPLE)
        d2 = decide([finding("AADHAAR"), finding("PAN")], SIMPLE)
        assert d1 == d2

    def test_cloud_routes_never_candidates_for_any_sensitive_input(self):
        for score in (0.0, 0.49, 0.5, 1.0):
            d = decide([finding()], Complexity(score))
            assert d.candidates == (Route.LOCAL,)


def score(text):
    return score_complexity([Segment(SegmentKind.MESSAGE, text)])


class TestComplexity:
    @pytest.mark.parametrize(
        "text",
        [
            "What's the capital of France?",
            "Write a haiku about monsoon rain",
            "Bhai ek joke suna",
            "Translate 'good morning' to Spanish",
            "What is a microservice?",
            "",
        ],
    )
    def test_simple_prompts_stay_below_threshold(self, text):
        assert score(text).score < 0.5

    @pytest.mark.parametrize(
        "text",
        [
            "Implement an LRU cache in Python with unit tests",
            "Design a distributed rate limiter for 1M requests per second",
            "```python\ndef f(x):\n    return x\n```\nwhy is this slow?",
            "Prove that sqrt(2) is irrational, step by step",
            "Traceback (most recent call last):\n  File 'a.py', line 1\nValueError: boom\nfix this bug in my Django app",
            "ek microservices architecture design karo jo scalable ho",
        ],
    )
    def test_complex_prompts_reach_threshold(self, text):
        assert score(text).score >= 0.5

    def test_long_input_adds_signal(self):
        long_text = "word " * 2500
        assert "very_long_input" in score(long_text).signals

    def test_signals_are_names_only(self):
        c = score("Implement a parser in Rust. canary-text-123")
        assert all(s.isidentifier() for s in c.signals)
        assert "canary" not in repr(c)

    def test_score_bounded_and_monotone_with_more_signals(self):
        base = score("Implement a parser")
        more = score("Implement a parser in Rust, design the architecture, prove it terminates, step by step")
        assert 0.0 <= base.score <= more.score <= 1.0

    def test_non_inspectable_segments_are_ignored(self):
        c = score_complexity([Segment(SegmentKind.MESSAGE, "", inspectable=False)])
        assert c.score == 0.0
