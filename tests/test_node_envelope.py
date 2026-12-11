"""Envelope-layer tests for UnitreeG1Node (Task 2.4).

Covers spec §6.1 target filter, §7.1 spec_version major check + request_id
dedup, and §9 VERB_UNSUPPORTED. Two cmd_request envelopes with identical
request_ids inside the 5-minute window MUST yield byte-for-byte identical
responses (including the original `ts`), without re-invoking the verb
handler.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict

import pyarrow as pa
import pytest

from tests.fakes import FakeLocoClient, FakeMotionSwitcherClient

from unitree_g1_node.node import UnitreeG1Node


# ---- helpers ----


class _RecordingDora:
    """Minimal dora Node stand-in. Records send_output calls per port."""

    def __init__(self) -> None:
        self.outputs: dict[str, list[dict]] = defaultdict(list)

    def send_output(self, name: str, pa_array, metadata=None) -> None:
        for raw in pa_array.to_pylist():
            self.outputs[name].append(json.loads(raw))


def _request_envelope(
    verb: str,
    target: str = "unitree-g1-001",
    *,
    params: dict | None = None,
    request_id: str | None = None,
    cmd_token: str | None = None,
    spec_version: str = "1.0.0",
    trace_id: str | None = None,
) -> dict:
    env: dict = {
        "envelope_version": "1.0",
        "spec_version": spec_version,
        "verb": verb,
        "target": target,
        "request_id": request_id if request_id is not None else f"req-{uuid.uuid4()}",
        "ts": "2026-05-21T00:00:00Z",
        "auth": {"cmd_token": cmd_token} if cmd_token else {},
        "params": params or {},
    }
    if trace_id is not None:
        env["trace_id"] = trace_id
    return env


def _input_event(envelope: dict) -> dict:
    return {
        "type": "INPUT",
        "id": "cmd_request",
        "value": pa.array([json.dumps(envelope)]),
    }


@pytest.fixture
def node_factory(monkeypatch):
    """Factory that builds a UnitreeG1Node wired to FakeLocoClient + FakeMotionSwitcherClient."""
    monkeypatch.setenv("ROBOT_ID", "unitree-g1-001")
    monkeypatch.setenv("HEARTBEAT_TIMEOUT_MS", "500")

    def _build(**kw):
        loco = FakeLocoClient()
        ms = FakeMotionSwitcherClient()
        n = UnitreeG1Node(
            loco_client=loco,
            motion_switcher=ms,
            controller_guard=None,
            **kw,
        )
        return n, loco, ms

    return _build


# ---- spec §7.1 dedup ----


def test_request_id_dedup_returns_cached_response(node_factory):
    """Spec §7.1: second send with same request_id MUST return identical response."""
    node, _, _ = node_factory()
    fake = _RecordingDora()
    env = _request_envelope("robot.heartbeat", request_id="dup-001")

    node.on_event(_input_event(env), fake)
    node.on_event(_input_event(env), fake)

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 2
    # Byte-for-byte equal (including `ts`) — the second call MUST return the
    # cached response from the first, not re-execute the handler.
    assert responses[0] == responses[1]


def test_request_id_dedup_does_not_reinvoke_handler(node_factory):
    """Duplicate request_id MUST NOT trigger another handler call."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    call_count = {"n": 0}
    original = node._handlers["robot.heartbeat"]

    def counted(params, envelope, dora_node):
        call_count["n"] += 1
        return original(params, envelope, dora_node)

    node._handlers["robot.heartbeat"] = counted

    env = _request_envelope("robot.heartbeat", request_id="dup-002")
    node.on_event(_input_event(env), fake)
    node.on_event(_input_event(env), fake)

    assert call_count["n"] == 1, (
        f"handler re-invoked on duplicate request_id (call_count={call_count['n']})"
    )


def test_distinct_request_ids_both_run(node_factory):
    """Two requests with distinct request_ids both reach the handler."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.heartbeat", request_id="r-a")), fake)
    node.on_event(_input_event(_request_envelope("robot.heartbeat", request_id="r-b")), fake)

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 2
    assert responses[0]["request_id"] == "r-a"
    assert responses[1]["request_id"] == "r-b"


def test_empty_request_id_skips_dedup(node_factory):
    """Empty request_id MUST NOT collapse into a single cached response."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    call_count = {"n": 0}
    original = node._handlers["robot.heartbeat"]

    def counted(params, envelope, dora_node):
        call_count["n"] += 1
        return original(params, envelope, dora_node)

    node._handlers["robot.heartbeat"] = counted

    node.on_event(_input_event(_request_envelope("robot.heartbeat", request_id="")), fake)
    node.on_event(_input_event(_request_envelope("robot.heartbeat", request_id="")), fake)

    assert call_count["n"] == 2, (
        "empty request_id was treated as duplicate; spec §7.1 requires a "
        "caller-generated UUID v4 — empty IDs are caller bugs, not dedup keys"
    )


# ---- spec §6.1 target filter ----


def test_foreign_target_silently_dropped(node_factory):
    """Envelope with foreign target produces NO cmd_response (silent drop per spec §6.1)."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(
        _input_event(_request_envelope("robot.heartbeat", target="some-other-robot")),
        fake,
    )

    assert fake.outputs.get("cmd_response", []) == []


# ---- spec §7.1 spec_version major check ----


def test_spec_major_mismatch_returns_error(node_factory):
    """spec_version != 1.x.x returns SPEC_MAJOR_MISMATCH."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(
        _input_event(_request_envelope("robot.heartbeat", spec_version="2.0.0")),
        fake,
    )

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["code"] == "SPEC_MAJOR_MISMATCH"


# ---- spec §9 VERB_UNSUPPORTED ----


def test_unknown_verb_returns_verb_unsupported(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.unknown")), fake)

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["code"] == "VERB_UNSUPPORTED"


# ---- envelope hygiene ----


def test_non_input_events_ignored(node_factory):
    """STOP / ERROR events don't produce responses."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event({"type": "STOP"}, fake)

    assert fake.outputs.get("cmd_response", []) == []


def test_trace_id_echoed(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(
        _input_event(_request_envelope("robot.heartbeat", trace_id="tr-99")),
        fake,
    )

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 1
    assert responses[0].get("trace_id") == "tr-99"
