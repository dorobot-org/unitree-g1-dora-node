"""Conformance-suite adapter for UnitreeG1Node.

Bridges the real `UnitreeG1Node` (driven via synthesised dora INPUT events
and a recording fake dora_node) to the
`arp_sdk.conformance.transport.Transport` Protocol used by the Phase 1A
conformance suites.

This adapter is intentionally:
  * test/conformance-only — NOT registered in pyproject.toml as a runtime
    dependency; arp_sdk.conformance pulls it dynamically via --plugin.
  * faithful to wire shape — does NOT unwrap stream envelopes to satisfy
    spec-deviant assertions. Real shape mismatches surface as conformance
    findings, which is the whole point of running the suite against a real
    node.

Usage:
    python -m arp_sdk.conformance.runner --node inproc \\
        --plugin unitree_g1_node.conformance_adapter \\
        --target unitree-g1-001
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterator

import pyarrow as pa

from unitree_g1_node._watchdog import HeartbeatWatchdog  # noqa: F401 — kept for clarity / future use
from unitree_g1_node.node import UnitreeG1Node


# ---- module helpers ----


def _now_iso() -> str:
    """ISO-8601 timestamp with millisecond precision and 'Z' suffix."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


# ---- import fakes from tests/fakes.py without making it a package dep ----


def _import_test_fakes():
    """Locate the in-memory unitree_sdk2 fakes in the sibling tests/ dir.

    tests/fakes.py is not exported as part of the unitree_g1_node
    distribution; it lives in tests/ for the package's own unit tests.
    The adapter pulls them in by adding the tests dir to sys.path on
    first import — same trick conftest.py uses to make
    `from fakes import ...` work.
    """
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    tests_dir = os.path.normpath(os.path.join(pkg_dir, "..", "tests"))
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from fakes import (  # type: ignore  # noqa: PLC0415
        FakeLocoClient,
        FakeLowStateSub,
        FakeMotionSwitcherClient,
    )
    return FakeLocoClient, FakeMotionSwitcherClient, FakeLowStateSub


# ---- recording dora node ----


class _RecordingDoraNode:
    """In-memory dora.Node stand-in.

    Mirrors `_RecordingDora` in tests/test_node_lifecycle.py.
    send_output() is documented thread-safe; here it is just a
    list-append.
    """

    def __init__(self) -> None:
        # outputs: name -> list[dict]   (each dict already JSON-decoded)
        self.outputs: dict[str, list[dict]] = {}
        self.raw: list[tuple[str, list]] = []

    def send_output(self, port: str, payload: Any, metadata: Any = None) -> None:
        if hasattr(payload, "to_pylist"):
            decoded = payload.to_pylist()
        else:
            decoded = list(payload)
        self.raw.append((port, decoded))
        # Each entry should be a JSON string; decode and store. Non-JSON
        # entries are stored as-is so the adapter does not silently drop
        # weird shapes (which would mask findings).
        parsed: list[dict] = []
        for item in decoded:
            if isinstance(item, str):
                try:
                    parsed.append(json.loads(item))
                except json.JSONDecodeError:
                    parsed.append({"__raw__": item})
            elif isinstance(item, dict):
                parsed.append(item)
            else:
                parsed.append({"__raw__": item})
        self.outputs.setdefault(port, []).extend(parsed)


# ---- adapter Transport ----


# Map subscribe() stream names → dora output port names.
# Capabilities advert is published on the "capabilities" port; safety
# events on "safety_event"; state on "state".
_STREAM_TO_PORT = {
    "robot.capabilities": "capabilities",
    "robot.safety_event": "safety_event",
    "robot.state": "state",
}


class _NodeTransport:
    """Transport that drives a real UnitreeG1Node + in-memory G1 SDK fakes."""

    def __init__(self, target: str) -> None:
        self._target = target

        # Establish a deterministic env BEFORE constructing the node — node
        # reads os.environ at __init__. HEARTBEAT_TIMEOUT_MS=500 matches
        # the G1 default; the deadman test backdates _last_beat by 10s so
        # the actual value doesn't matter for snappiness.
        os.environ["ROBOT_ID"] = target  # force override — must equal target
        os.environ.setdefault("HEARTBEAT_TIMEOUT_MS", "500")
        os.environ.setdefault("DDS_DOMAIN_ID", "0")
        os.environ.setdefault("STATE_DOWNSAMPLE_HZ", "50")
        os.environ.setdefault("FSM_POLL_HZ", "5")

        FakeLocoClient, FakeMotionSwitcherClient, FakeLowStateSub = _import_test_fakes()

        # Build the node with all-in-memory dependencies. controller_guard=None
        # skips the production motion_switcher pre-flight check that refuses
        # to start while another controller holds the mode lock — irrelevant
        # in conformance mode.
        self._fake_loco = FakeLocoClient()
        self._fake_switcher = FakeMotionSwitcherClient()
        self._fake_lowstate = FakeLowStateSub()
        self._node = UnitreeG1Node(
            loco_client=self._fake_loco,
            motion_switcher=self._fake_switcher,
            lowstate_sub=self._fake_lowstate,
            controller_guard=None,
        )
        self._dora = _RecordingDoraNode()

        # Lifecycle: spec §12.1 — capabilities advert published on init.
        # node.start() also spawns daemon worker threads (50 Hz state poll,
        # 5 Hz fsm poll, 10 Hz watchdog tick). They are harmless for the
        # suite — the adapter's deterministic seams
        # (publish_state_once, tick_watchdog_once) are what the
        # LifecycleSuite drives via simulate_*().
        self._node.start(self._dora)

        # lifecycle_state is part of the LifecycleSuite fixture API.
        self.lifecycle_state: dict[str, Any] = {"shutdown_applied": False}

        # EnvelopeSuite uses transport.invalid_params_probe() (when present)
        # to discover a verb+params pair that MUST yield INVALID_PARAMS. The
        # G1 loco.move handler raises _InvalidParamsError when vx/vy/vyaw
        # are missing — a real vendor verb, not a fictional probe.
        self.invalid_params_probe = lambda: (
            "vendor.unitree.g1.loco.move",
            {},
        )

    # ---- Transport Protocol ----

    def send(self, envelope: dict[str, Any]) -> dict[str, Any]:
        """Push `envelope` through the node's on_event path; return cmd_response.

        Per spec §6.1 / §9: the node MAY silently drop foreign-target
        requests, but transports that always return a response (in-process
        / RPC-style) MUST surface code=TARGET_MISMATCH. This adapter is
        RPC-style — when the node silently drops because the envelope's
        target doesn't match `_robot_id`, we synthesize the §9
        TARGET_MISMATCH response so the conformance suite sees the
        spec-canonical shape.
        """
        # Snapshot the cmd_response buffer length BEFORE dispatching so we
        # can identify the response produced by this call.
        before = len(self._dora.outputs.get("cmd_response", []))
        input_event = {
            "type": "INPUT",
            "id": "cmd_request",
            "value": pa.array([json.dumps(envelope)]),
        }
        self._node.on_event(input_event, self._dora)
        responses = self._dora.outputs.get("cmd_response", [])
        if len(responses) <= before:
            # Node produced no response. The only legitimate reason for
            # this under spec §6.1 is a foreign-target silent drop.
            # Synthesize the §9 TARGET_MISMATCH response (mirrors
            # transport_inproc._error).
            if envelope.get("target") != self._node._robot_id:
                return {
                    "envelope_version": "1.0",
                    "spec_version": envelope.get("spec_version", "1.0.0"),
                    "request_id": envelope.get("request_id", ""),
                    "ok": False,
                    "code": "TARGET_MISMATCH",
                    "msg": (
                        f"envelope target {envelope.get('target')!r} does not "
                        f"match node {self._node._robot_id!r}"
                    ),
                    "ts": _now_iso(),
                    "data": {},
                }
            # Any other no-response case is a real adapter / node bug — surface
            # it so the conformance suite reports a failure rather than masking.
            return {
                "envelope_version": "1.0",
                "spec_version": envelope.get("spec_version", "1.0.0"),
                "request_id": envelope.get("request_id", ""),
                "ok": False,
                "code": "INTERNAL",
                "msg": "node produced no cmd_response (and target matched — unexpected)",
                "ts": _now_iso(),
                "data": {},
            }
        return responses[-1]

    def subscribe(self, stream: str) -> Iterator[dict[str, Any]]:
        """Yield buffered messages on the named stream once, then stop.

        Stream names follow spec §10 / §11 (e.g. "robot.capabilities",
        "robot.safety_event"). They map to dora output ports declared by
        UnitreeG1Node.start()/publish_state_once()/_publish_safety_event().

        IMPORTANT: messages are returned in their on-the-wire shape.
        Safety events are §7.3 stream envelopes with `payload.event` —
        NOT the flat fixture shape used by
        `build_fake_conformant_transport`. If the suite checks the wrong
        layer, that is a SUITE/FIXTURE finding, not an adapter bug.
        """
        port = _STREAM_TO_PORT.get(stream, stream)
        for msg in list(self._dora.outputs.get(port, [])):
            yield msg

    # ---- lifecycle simulate hooks (not part of Transport Protocol) ----

    def simulate_pre_heartbeat_tick(self) -> None:
        """Drive one watchdog tick before any motion claim.

        Spec §12.2: watchdog only arms after the first motion command sets
        _motion_active=True. A pre-motion tick MUST be a no-op. We invoke
        the real tick_watchdog_once seam to verify this.
        """
        self._node.tick_watchdog_once(self._dora)

    def simulate_deadman_timeout(self) -> None:
        """Force the heartbeat watchdog past its timeout and tick it.

        Heartbeat alone does NOT arm the watchdog — motion_active must be
        True (spec §12.2). For the conformance suite, the prior
        `transport.send(heartbeat)` registers a beat but does NOT claim
        the motion slot; the adapter explicitly sends a valid loco.move
        to arm the watchdog via _claim_motion_slot, then backdates
        _last_beat so the next tick fires deterministically.
        """
        wd = self._node._watchdog
        if wd is None:
            return
        # Arm motion by sending a valid loco.move (claims the slot, which
        # in turn calls watchdog.set_motion_active(True) + watchdog.beat()).
        # Without this, a heartbeat-only flow never fires — by design.
        self.send({
            "envelope_version": "1.0",
            "spec_version": "1.0.0",
            "verb": "vendor.unitree.g1.loco.move",
            "target": self._target,
            "request_id": "adapter-deadman-arm",
            "ts": _now_iso(),
            "auth": {},
            "params": {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
        })
        # Backdate beyond the timeout. Use a large delta so any value of
        # HEARTBEAT_TIMEOUT_MS (default 500 ms) is satisfied.
        wd._last_beat = time.monotonic() - 10.0
        self._node.tick_watchdog_once(self._dora)

    def simulate_shutdown(self) -> None:
        """Drive the node's graceful-shutdown path."""
        self._node.stop()
        self.lifecycle_state["shutdown_applied"] = True


# ---- public factory ----


def build_transport(target: str) -> Any:
    """Construct a Transport-conforming adapter wrapping UnitreeG1Node.

    Returns an object that satisfies the
    ``arp_sdk.conformance.transport.Transport`` Protocol (structurally —
    no abc inheritance), plus the LifecycleSuite fixture extensions
    (simulate_pre_heartbeat_tick, simulate_deadman_timeout,
    simulate_shutdown, lifecycle_state).
    """
    return _NodeTransport(target=target)


# ---- dora:// factory ----


def build_dora_transport(target: str):
    """Build a DoraTransport that boots a real dora dataflow containing
    a ConformanceDriverNode + the unitree-g1-dora-node.

    Used by ``python -m arp_sdk.conformance.runner --node dora:// --plugin
    unitree_g1_node.conformance_adapter``. Boots ``dora run <yaml>`` as
    a subprocess; the YAML wires the driver_node's cmd_request output
    to the G1 node's cmd_request input, and the G1 node's four output
    ports back to the driver_node. The DoraTransport speaks the socket
    protocol from there.

    Vendor-specific:
      - UNITREE_G1_DISABLE_DDS=1: makes the G1 node tolerate no DDS
        backend; state stream may publish state_read_failed
        (intentional — exercises the §11 safety event path offline).
      - heartbeat_timeout_ms=500: matches the G1 default (tighter than
        Navi's 1000ms).
      - simulate_deadman_timeout override: sends a
        vendor.unitree.g1.loco.move envelope to claim the motion slot +
        arm the watchdog, then waits ~1.5x the heartbeat_timeout (500ms
        → ~800ms) for the natural deadman_timeout safety event to fire.
    """
    import tempfile
    import uuid
    from pathlib import Path

    # Local imports keep the in-process adapter import path lean.
    from arp_sdk.conformance.transports.dataflow_template import (  # noqa: PLC0415
        generate_dataflow_yaml,
    )
    from arp_sdk.conformance.transports.dora_transport import (  # noqa: PLC0415
        DoraTransport,
    )

    # Resolve the G1 node __main__.py
    pkg_root = Path(__file__).resolve().parent  # .../unitree_g1_node/
    g1_main = str(pkg_root / "__main__.py")

    # Per-vendor offline env
    vendor_env = {
        "ROBOT_ID": target,
        "HEARTBEAT_TIMEOUT_MS": "500",
        "DDS_DOMAIN_ID": "0",
        "STATE_DOWNSAMPLE_HZ": "50",
        "FSM_POLL_HZ": "5",
        "UNITREE_G1_DISABLE_DDS": "1",
        "LOG_LEVEL": "WARNING",
    }

    # Unique socket path per build (so concurrent conformance runs don't
    # collide). mkdtemp keeps the path well under the UDS length limit.
    sock_dir = tempfile.mkdtemp(prefix="arp-conf-g1-")
    control_socket_path = os.path.join(sock_dir, "control.sock")

    # Write the dataflow YAML
    yaml_path = generate_dataflow_yaml(
        vendor_node_main_path=g1_main,
        vendor_env=vendor_env,
        control_socket_path=control_socket_path,
        python_executable=sys.executable,
        out_path=os.path.join(sock_dir, "dataflow.yml"),
    )

    transport = DoraTransport(
        dataflow_yaml_path=yaml_path,
        control_socket_path=control_socket_path,
        target=target,
        heartbeat_timeout_ms=500,
    )

    # Per-vendor simulate_deadman_timeout: claim slot + wait for natural fire.
    # The motion-claim envelope is a valid loco.move (within bounds).
    def simulate_deadman_timeout():
        envelope = {
            "envelope_version": "1.0",
            "spec_version":     "1.0.0",
            "verb":             "vendor.unitree.g1.loco.move",
            "target":           target,
            "request_id":       f"deadman-arm-{uuid.uuid4()}",
            "ts":               _now_iso(),
            "auth":             {"cmd_token": "arp-conformance-deadman"},
            "params":           {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
        }
        transport.send(envelope)
        # The slot is now claimed and the watchdog is armed; the node's
        # watchdog_loop will tick at 10 Hz and fire the deadman after
        # heartbeat_timeout_ms (500) elapses without another heartbeat.
        # Wait long enough for: heartbeat_timeout (500 ms) + watchdog tick
        # jitter (≤100 ms) + safety_event traversal through dora bus →
        # driver_node → socket → DoraTransport buffer. The first three are
        # bounded; IPC traversal has the same overhead regardless of
        # heartbeat_timeout, so the right budget is heartbeat + IPC slack,
        # NOT a ratio of heartbeat. 1.5 s matches Navi's working value
        # (1.0 s heartbeat + 0.5 s slack).
        time.sleep(1.5)

    transport.simulate_deadman_timeout = simulate_deadman_timeout

    # Pre-heartbeat tick: just a brief wait; assert no deadman occurred.
    def simulate_pre_heartbeat_tick():
        # Give the watchdog_loop time to tick (~100ms is enough for 10 Hz)
        time.sleep(0.2)

    transport.simulate_pre_heartbeat_tick = simulate_pre_heartbeat_tick

    # Shutdown is handled by DoraTransport.__exit__; expose a no-op stub
    # that just sets the lifecycle_state flag so the suite is happy.
    transport.lifecycle_state = {}

    def simulate_shutdown():
        transport.lifecycle_state["shutdown_applied"] = True
        # DON'T tear down the dora subprocess yet — the LifecycleSuite
        # still needs to subscribe to streams after this. Cleanup happens
        # in DoraTransport.__exit__ when the CLI finishes.

    transport.simulate_shutdown = simulate_shutdown

    # invalid_params_probe — same verb as the inproc adapter
    transport.invalid_params_probe = lambda: (
        "vendor.unitree.g1.loco.move",
        {},
    )

    return transport


# ---- zenoh:// factory ----


def build_zenoh_transport(target: str):
    """Build a ZenohTransport that boots a real dora dataflow containing
    a zenoh_bridge_node + the unitree-g1-dora-node.

    Used by ``python -m arp_sdk.conformance.runner --node zenoh:// --plugin
    unitree_g1_node.conformance_adapter``. Same vendor-side configuration
    as :func:`build_dora_transport` (offline DDS-disabled mode, 500 ms
    heartbeat, motion-claim via ``vendor.unitree.g1.loco.move``) — only
    the wire changes: harness ↔ bridge over Zenoh keyexpressions instead
    of a Unix-domain socket.

    Pattern A wiring: factory picks a free loopback port first and feeds
    it to BOTH the YAML's bridge env (ZENOH_CONNECT_ENDPOINTS) AND the
    ZenohTransport listener.

    Vendor-specific:
      - ``UNITREE_G1_DISABLE_DDS=1``: makes the G1 node tolerate no DDS
        backend; state stream may publish state_read_failed (intentional
        — exercises the §11 safety event path offline).
      - heartbeat_timeout_ms=500: matches the G1 default (tighter than
        Navi/A2's 1000 ms).
      - ``simulate_deadman_timeout`` override: sends a
        ``vendor.unitree.g1.loco.move`` envelope to claim the motion
        slot + arm the watchdog, then waits 1.5 s for the natural
        deadman_timeout safety event to arrive on the zenoh safety_event
        keyexpression. The 1.5 s budget matches Navi/A2: heartbeat is
        only ~500 ms here but the IPC traversal (dora bus → bridge node
        → zenoh PUB/SUB → harness buffer) dominates and is not
        proportional to heartbeat_timeout (see Task 3.5 commit e5e4d37).
    """
    import tempfile
    import uuid
    from pathlib import Path

    # Local imports keep the in-process adapter import path lean.
    from arp_sdk.conformance.transports.dataflow_template import (  # noqa: PLC0415
        generate_zenoh_dataflow_yaml,
    )
    from arp_sdk.conformance.transports.zenoh_transport import (  # noqa: PLC0415
        ZenohTransport,
        _free_loopback_port,
    )

    # Resolve the G1 node __main__.py
    pkg_root = Path(__file__).resolve().parent  # .../unitree_g1_node/
    g1_main = str(pkg_root / "__main__.py")

    # Per-vendor offline env (parallel to build_dora_transport)
    vendor_env = {
        "ROBOT_ID": target,
        "HEARTBEAT_TIMEOUT_MS": "500",
        "DDS_DOMAIN_ID": "0",
        "STATE_DOWNSAMPLE_HZ": "50",
        "FSM_POLL_HZ": "5",
        "UNITREE_G1_DISABLE_DDS": "1",
        "LOG_LEVEL": "WARNING",
    }

    # Unique workdir per build (concurrent runs don't collide on the YAML).
    workdir = tempfile.mkdtemp(prefix="arp-conf-zenoh-g1-")

    # Pattern A: pick harness port FIRST, then write the YAML referencing it.
    harness_port = _free_loopback_port()
    harness_endpoint = f"tcp/127.0.0.1:{harness_port}"

    yaml_path = generate_zenoh_dataflow_yaml(
        vendor_node_main_path=g1_main,
        vendor_env=vendor_env,
        robot_id=target,
        harness_listen_endpoint=harness_endpoint,
        python_executable=sys.executable,
        out_path=os.path.join(workdir, "dataflow.yml"),
    )

    transport = ZenohTransport(
        dataflow_yaml_path=yaml_path,
        target=target,
        heartbeat_timeout_ms=500,
        harness_listen_port=harness_port,
    )

    # Per-vendor simulate_deadman_timeout: claim slot + wait for natural fire.
    # The motion-claim envelope is a valid loco.move (within bounds).
    def simulate_deadman_timeout():
        envelope = {
            "envelope_version": "1.0",
            "spec_version":     "1.0.0",
            "verb":             "vendor.unitree.g1.loco.move",
            "target":           target,
            "request_id":       f"deadman-arm-{uuid.uuid4()}",
            "ts":               _now_iso(),
            "auth":             {"cmd_token": "arp-conformance-zenoh-deadman"},
            "params":           {"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
        }
        transport.send(envelope)
        # 1.5 s budget: matches Navi/A2 dora:// factories. The IPC traversal
        # (dora bus → bridge → zenoh PUB/SUB → harness) has roughly the same
        # overhead regardless of heartbeat_timeout_ms, so the right budget is
        # heartbeat + IPC slack rather than a ratio of heartbeat (Task 3.5
        # commit e5e4d37).
        time.sleep(1.5)

    transport.simulate_deadman_timeout = simulate_deadman_timeout

    # Pre-heartbeat tick: brief wait so the watchdog_loop ticks at least once.
    def simulate_pre_heartbeat_tick():
        time.sleep(0.2)

    transport.simulate_pre_heartbeat_tick = simulate_pre_heartbeat_tick

    # Shutdown is handled by ZenohTransport.__exit__; expose a stub that
    # flips lifecycle_state so the LifecycleSuite sees the marker.
    transport.lifecycle_state = {}

    def simulate_shutdown():
        transport.lifecycle_state["shutdown_applied"] = True
        # DON'T tear down the dora subprocess yet — the LifecycleSuite
        # still needs to subscribe to streams after this. Cleanup happens
        # in ZenohTransport.__exit__ when the CLI finishes.

    transport.simulate_shutdown = simulate_shutdown

    # invalid_params_probe — same verb as the inproc / dora:// adapters
    transport.invalid_params_probe = lambda: (
        "vendor.unitree.g1.loco.move",
        {},
    )

    return transport
