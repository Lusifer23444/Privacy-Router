"""The zero-prompt-logging guarantee, tested from the outside."""

import json
import logging

import pytest

from conftest import Rig, run
from privacy_router import (
    AuditLogger,
    AuditRecord,
    BackendRequestError,
    JsonlFileSink,
    LocalBackendUnavailable,
    LoggingSink,
    NoBackendAvailable,
    Route,
)
from privacy_router import testing as T
from privacy_router.audit import AUDIT_FIELDS, INVALID

CANARY = "zebra-canary-7731-quokka"


def all_output(rig, caplog, path=None):
    parts = list(rig.sink.lines) + [r.getMessage() for r in caplog.records] + [r.message for r in caplog.records]
    if path is not None:
        parts.append(path.read_text())
    return "\n".join(parts)


def assert_clean(blob, *needles):
    for needle in needles:
        assert needle not in blob, f"leaked {needle!r}"


def test_no_prompt_text_or_spans_in_audit_for_every_route(caplog, tmp_path):
    caplog.set_level(logging.DEBUG)
    aadhaar = T.aadhaar(1, " ")
    token = T.github_token()
    path = tmp_path / "audit.jsonl"
    rig = Rig()
    rig.router._audit = AuditLogger([rig.sink, JsonlFileSink(str(path)), LoggingSink()])

    run(rig.router.chat([{"role": "user", "content": f"{CANARY} my aadhaar {aadhaar}"}]))          # LOCAL
    run(rig.router.chat([{"role": "user", "content": f"{CANARY} what is the capital of France"}]))  # CHEAP
    run(rig.router.chat([{"role": "user", "content": f"{CANARY} implement a parser in Rust, token {token}"}]))  # LOCAL (secret)
    run(rig.router.chat([{"role": "user", "content": f"{CANARY} implement an LRU cache in Python"}]))  # STRONG
    run(rig.router.chat([{"role": "user", "content": CANARY}], attachments=[f"{CANARY}-att"], context=[f"{CANARY}-ctx"]))

    blob = all_output(rig, caplog, path)
    assert blob.strip()
    assert_clean(blob, CANARY, aadhaar, aadhaar.replace(" ", ""), token, "capital of France", "LRU", "parser")
    assert len(rig.sink.lines) == 5


def test_no_leak_on_failure_paths(caplog):
    caplog.set_level(logging.DEBUG)
    rig = Rig()
    rig.router._audit = AuditLogger([rig.sink, LoggingSink()])
    aadhaar = T.aadhaar(2)

    rig.local.set_failing()
    with pytest.raises(LocalBackendUnavailable) as local_err:
        run(rig.router.chat([{"role": "user", "content": f"{CANARY} {aadhaar}"}]))
    rig.cheap.set_failing(); rig.strong.set_failing()
    with pytest.raises(NoBackendAvailable) as none_err:
        run(rig.router.chat([{"role": "user", "content": f"{CANARY} hello"}]))
    rig.cheap.set_failing(BackendRequestError)
    rig.strong.set_failing(None)
    with pytest.raises(BackendRequestError) as req_err:
        run(rig.router.chat([{"role": "user", "content": f"{CANARY} hello"}]))

    blob = all_output(rig, caplog)
    assert_clean(blob, CANARY, aadhaar)
    # Exceptions carry no prompt text either (they end up in tracebacks/logs).
    for err in (local_err, none_err, req_err):
        assert_clean(str(err.value) + repr(err.value), CANARY, aadhaar)

    outcomes = [r["outcome"] for r in rig.sink.records()]
    assert outcomes == ["LOCAL_UNAVAILABLE", "NO_BACKEND_AVAILABLE", "REQUEST_REJECTED"]


def test_no_leak_when_a_detector_crashes_with_text_in_its_message(caplog):
    caplog.set_level(logging.DEBUG)

    class Boom:
        name = "boom"

        def scan(self, i, text):
            raise RuntimeError(f"failed on: {text}")

    rig = Rig(detectors=[Boom()])
    rig.router._audit = AuditLogger([rig.sink, LoggingSink()])
    run(rig.router.chat([{"role": "user", "content": f"{CANARY} hi"}]))
    assert_clean(all_output(rig, caplog), CANARY)


def test_record_has_exactly_the_allowlisted_fields(rig):
    rig.chat("What is the capital of France?")
    (record,) = rig.sink.records()
    assert tuple(sorted(record)) == tuple(sorted(AUDIT_FIELDS))
    assert record["route"] == "CLOUD_CHEAP"
    assert record["outcome"] == "OK"
    assert record["model"] == rig.registry.spec(Route.CLOUD_CHEAP).id
    assert record["prompt_tokens"] > 0 and record["latency_ms"] >= 0
    assert "SIMPLE" in record["reasons"]
    assert record["attempted_routes"] == ["CLOUD_CHEAP"]


def test_reason_codes_for_sensitive_request_name_the_category_not_the_value(rig):
    rig.chat(f"id {T.aadhaar(3, ' ')}")
    (record,) = rig.sink.records()
    assert record["route"] == "LOCAL"
    assert "FOUND_AADHAAR" in record["reasons"]
    assert record["finding_count"] >= 1


def test_fallback_is_recorded(rig):
    rig.cheap.set_failing()
    rig.chat("What is the capital of France?")
    (record,) = rig.sink.records()
    assert record["fallback_used"] is True
    assert record["attempted_routes"] == ["CLOUD_CHEAP", "CLOUD_STRONG"]
    assert "BACKEND_FAILED_CLOUD_CHEAP" in record["reasons"]


def test_free_text_cannot_enter_a_record():
    record = AuditRecord.build(
        request_id="ab" * 8,
        route="LOCAL",
        model="my secret prompt text",
        outcome="OK",
        reasons=["FOUND_AADHAAR", "this is free text with spaces", "lowercase"],
        attempted_routes=["not a route!"],
    )
    line = record.to_json()
    assert "secret prompt" not in line and "free text" not in line
    assert record.model == INVALID
    assert record.reasons == ("FOUND_AADHAAR", INVALID, INVALID)
    assert record.attempted_routes == (INVALID,)


def test_request_id_must_be_hex():
    assert AuditRecord.build(request_id="not hex!", route="LOCAL", model="m", outcome="OK", reasons=[]).request_id == INVALID


def test_broken_sink_does_not_break_requests_or_leak(rig):
    class Broken:
        def write(self, line):
            raise OSError(f"disk full while writing {line}")

    rig.router._audit = AuditLogger([Broken(), rig.sink])
    result = rig.chat("What is the capital of France?")
    assert result.text
    assert rig.router._audit.emit_failures == 1
    assert len(rig.sink.lines) == 1  # later sinks still receive the record


def test_jsonl_sink_writes_one_json_object_per_line(tmp_path):
    path = tmp_path / "a.jsonl"
    rig = Rig()
    rig.router._audit = AuditLogger([JsonlFileSink(str(path))])
    rig.chat("hello there")
    rig.chat("another one")
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert all(isinstance(json.loads(line), dict) for line in lines)
