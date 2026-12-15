"""RNC/1 mode of the G1 driver: inputs, ``robot_status``, required backend, device id.

Selected with ``UNITREE_G1_RNC1=1``. Control epochs, grants and stop/fault
semantics are layered onto :class:`Rnc1G1Node` by later tasks.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Callable, NamedTuple

import numpy as np
import pyarrow as pa

from ._identity import device_identity

logger = logging.getLogger("unitree_g1_node.rnc1")

_STATUS_INTERVAL_NS = 200_000_000
_IDENTITY_INTERVAL_NS = 1_000_000_000
_MAX_DELTA_CEILING = 0.08
_VOLATILE_KEYS = frozenset({"ts_ns", "device_age_ms"})
_IGNORED_PORTS = frozenset({"cmd_request", "xr_gesture"})
_HANDLED_PORTS = frozenset(
    {"tick", "action_joint", "estop", "release", "mode", "revoke", "claim"}
)


class FsmSample(NamedTuple):
    fsm_id: int | None
    ts_ns: int


def _json_object(event: dict) -> dict | None:
    """Decode the gate's wire form: one JSON object string in a length-1 array."""
    try:
        value = event.get("value")
        raw = value[0].as_py() if value is not None and len(value) else None
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except Exception:  # noqa: BLE001
        return None
    return parsed if isinstance(parsed, dict) else None


def _valid_id(message: dict | None) -> str | None:
    item = None if message is None else message.get("id")
    return item if isinstance(item, str) and item.strip() else None


class Rnc1G1Node:
    def __init__(
        self,
        *,
        controller,
        backend_kind: str | None,
        identity: Callable[[], str | None],
        fsm_sample: Callable[[], FsmSample | None] | None,
        fsm_allowlist: frozenset[int],
        max_delta_rad: float = _MAX_DELTA_CEILING,
        init_fault: str | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        utc: Callable[[], int] = time.time_ns,
    ):
        self._controller = controller
        self._backend = backend_kind
        self._identity = identity
        self._fsm_sample = fsm_sample
        self._fsm_allowlist = frozenset(fsm_allowlist)
        self._max_delta_rad = max_delta_rad
        self._clock = clock
        self._utc = utc
        self._boot_id = str(uuid.uuid4())
        self._now_ns = clock()

        self._fault = init_fault
        self._estopped = False
        self._estop_id: str | None = None
        self._estop_reason: str | None = None
        self._release_id: str | None = None
        self._epoch = 0
        self._clamp_ticks = 0

        self._device_id: str | None = None
        self._device_seen_ns: int | None = None
        self._next_identity_ns: int | None = None

        self._last_telemetry_ns = 0
        self._last_status_key: str | None = None
        self._next_status_ns: int | None = None

    # -- status -----------------------------------------------------------

    @property
    def state(self) -> str:
        if self._fault is not None:
            return "FAULT"
        if self._estopped:
            return "ESTOPPED"
        return "HOLDING"

    def status(self) -> dict:
        age_ms = (
            None if self._device_seen_ns is None
            else max(0, (self._now_ns - self._device_seen_ns) // 1_000_000)
        )
        return {
            "state": self.state,
            "mode": None,
            "mode_id": None,
            "mode_reject": None,
            "grant_id": None,
            "epoch": self._epoch,
            "claim_id": None,
            "recover_token": None,
            "estop_id": self._estop_id,
            "release_id": self._release_id,
            "estop_reason": self._estop_reason,
            "fault": self._fault,
            "recoverable": False,
            "freeze": None,
            "backend": self._backend,
            "device_id": self._device_id,
            "device_age_ms": age_ms,
            "boot_id": self._boot_id,
            "limits": {
                "max_delta_rad": self._max_delta_rad,
                "fsm_allowlist": sorted(self._fsm_allowlist),
                "clamp_ticks": self._clamp_ticks,
            },
            "ts_ns": self._utc(),
        }

    def _publish_status(self, send_output, now_ns: int, *, force: bool = False) -> None:
        status = self.status()
        key_view = {k: v for k, v in status.items() if k not in _VOLATILE_KEYS}
        key_view["limits"] = {k: v for k, v in status["limits"].items() if k != "clamp_ticks"}
        key = json.dumps(key_view, sort_keys=True)
        due = self._next_status_ns is None or now_ns >= self._next_status_ns
        if not (force or due or key != self._last_status_key):
            return
        self._last_status_key = key
        self._next_status_ns = now_ns + _STATUS_INTERVAL_NS
        send_output("robot_status", pa.array([json.dumps(status)]), None)

    # -- events -----------------------------------------------------------

    def on_event(self, event: dict, send_output) -> None:
        if event.get("type") != "INPUT":
            return
        port = event.get("id")
        if port in _IGNORED_PORTS or port not in _HANDLED_PORTS:
            return
        if port == "tick":
            self.tick(self._clock(), send_output)
            return
        now_ns = self._clock()
        self._now_ns = now_ns
        if port == "estop":
            # A stop always takes effect, even when its payload is malformed.
            message = _json_object(event)
            self._estopped = True
            self._estop_id = _valid_id(message)
            if self._estop_id is None:
                logger.warning("estop payload has no usable id; latched without one")
            reason = None if message is None else message.get("reason")
            self._estop_reason = reason if isinstance(reason, str) else None
        elif port == "release":
            release_id = _valid_id(_json_object(event))
            if release_id is None:
                logger.warning("ignoring release without a JSON object string id")
            else:
                self._release_id = release_id
        # action_joint, mode, revoke and claim are handled by later tasks.
        self._publish_status(send_output, now_ns)

    def tick(self, now_ns: int, send_output) -> None:
        self._now_ns = now_ns
        self._read_identity(now_ns)
        self._publish_telemetry(send_output)
        self._publish_status(send_output, now_ns)

    def _read_identity(self, now_ns: int) -> None:
        if self._next_identity_ns is not None and now_ns < self._next_identity_ns:
            return
        self._next_identity_ns = now_ns + _IDENTITY_INTERVAL_NS
        try:
            seen = self._identity()
        except Exception:  # noqa: BLE001
            logger.exception("device identity read failed")
            seen = None
        if seen is None:
            return
        if self._device_id is None or seen == self._device_id:
            self._device_id = seen
            self._device_seen_ns = now_ns
            return
        self._device_id = seen
        self._device_seen_ns = now_ns
        self._on_device_changed()

    def _on_device_changed(self) -> None:
        # Task 3 adds the grant revoke and epoch bump to fault entry.
        self._fault = "device_changed"

    def _publish_telemetry(self, send_output) -> None:
        if self._controller is None:
            return
        try:
            telemetry = self._controller.telemetry()
        except Exception:  # noqa: BLE001
            logger.exception("telemetry read failed")
            return
        if telemetry is None or telemetry.capture_monotonic_ns <= self._last_telemetry_ns:
            return
        self._last_telemetry_ns = telemetry.capture_monotonic_ns
        metadata = {
            "source_id": self._device_id or "unidentified",
            "capture_monotonic_ns": telemetry.capture_monotonic_ns,
            "capture_utc_ns": telemetry.capture_utc_ns,
        }
        send_output("joint_state", pa.array(telemetry.joints, type=pa.float32()), metadata)
        imu = telemetry.imu
        if len(imu) == 10 and np.isfinite(imu).all():
            send_output("imu_state", pa.array(imu, type=pa.float32()), metadata)


def build_node(environ=None) -> Rnc1G1Node:
    """Build the RNC/1 node from environment variables.

    A missing or invalid backend constructs nothing and the node reports FAULT.
    """
    env = os.environ if environ is None else environ
    backend = env.get("UNITREE_G1_BACKEND")
    init_fault: str | None = None
    controller = None
    backend_kind: str | None = None
    iface = env.get("DDS_NETWORK_INTERFACE", "")
    body_ip = env.get("UNITREE_G1_BODY_IP", "192.168.123.161")

    max_delta = _MAX_DELTA_CEILING
    try:
        max_delta = float(env.get("UNITREE_G1_MAX_DELTA_RAD", str(_MAX_DELTA_CEILING)))
        if not 0.0 < max_delta <= _MAX_DELTA_CEILING:
            raise ValueError(max_delta)
    except ValueError:
        max_delta = _MAX_DELTA_CEILING
        init_fault = init_fault or f"max_delta_invalid:{env.get('UNITREE_G1_MAX_DELTA_RAD')}"
    allowlist: frozenset[int] = frozenset()
    raw_allow = env.get("UNITREE_G1_FSM_ALLOWLIST", "")
    try:
        allowlist = frozenset(int(p) for p in raw_allow.split(",") if p.strip())
    except ValueError:
        init_fault = init_fault or f"fsm_allowlist_invalid:{raw_allow}"

    if backend is None:
        init_fault = "backend_unset"
        identity: Callable[[], str | None] = lambda: None  # noqa: E731
    elif backend == "fake":
        backend_kind = "fake"
        fake_id = f"fake:{env.get('UNITREE_G1_FAKE_DEVICE', 'g1-r0')}"
        identity = lambda: fake_id  # noqa: E731
    elif backend == "hardware":
        backend_kind = "hardware"
        identity = lambda: device_identity(iface, body_ip)  # noqa: E731
        try:
            from ._arm_sdk import ArmSdkDex1Controller, DdsArmSdkBackend
            from ._lowstate_sub import make_lowstate_subscriber
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: PLC0415

            ChannelFactoryInitialize(int(env.get("DDS_DOMAIN_ID", "0")), iface)
            lowstate_sub = make_lowstate_subscriber()
            controller = ArmSdkDex1Controller(arm_sdk=DdsArmSdkBackend(lowstate_sub))
        except Exception as exc:  # noqa: BLE001
            logger.exception("hardware backend init failed")
            controller = None
            init_fault = f"backend_init_failed: {exc}"
    else:
        init_fault = f"backend_invalid:{backend}"
        identity = lambda: None  # noqa: E731

    return Rnc1G1Node(
        controller=controller,
        backend_kind=backend_kind,
        identity=identity,
        fsm_sample=None,
        fsm_allowlist=allowlist,
        max_delta_rad=max_delta,
        init_fault=init_fault,
    )


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    node_impl = build_node()
    from dora import Node  # noqa: PLC0415

    dora_node = Node()
    for event in dora_node:
        node_impl.on_event(event, dora_node.send_output)
