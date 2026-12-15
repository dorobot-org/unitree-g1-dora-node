"""A read-only DDS self-check for the G1 driver.

    python -m unitree_g1_node.doctor --iface <nic> --seconds 5 --json

It only listens and asks:
- subscribes to ``rt/lowstate``, ``rt/dex1/left/state`` and ``rt/dex1/right/state``
  for ``--seconds`` and reports each stream's rate, the oldest its latest sample
  got (``max_age_ms``) and whether every sample was well formed;
- reads the FSM id once through ``FsmReader`` (GetFsmId, the only API it registers);
- reads the device identity from the ARP table, as the driver reports it.

It never creates a publisher, never calls a motion RPC and registers no API
other than GetFsmId. ``ok`` needs all three streams valid and never older than
100 ms (the age the driver accepts), an FSM id and a device id; otherwise the
exit code is 1. The G1 driver environment is Python 3.11.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from typing import Callable

from ._identity import device_identity
from .g1_23dof_dex1 import BODY_MOTOR_INDICES

_STREAMS = (
    ("lowstate", "rt/lowstate"),
    ("dex1_left", "rt/dex1/left/state"),
    ("dex1_right", "rt/dex1/right/state"),
)
_MAX_AGE_MS = 100.0
_POLL_S = 0.01
_DEFAULT_BODY_IP = "192.168.123.161"


def _finite(values) -> bool:
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (TypeError, ValueError):
        return False


def _lowstate_valid(msg) -> bool:
    try:
        motors = msg.motor_state
        imu = msg.imu_state
        return _finite([motors[i].q for i in BODY_MOTOR_INDICES]) and _finite(imu.quaternion)
    except (AttributeError, IndexError, TypeError):
        return False


def _dex1_valid(msg) -> bool:
    try:
        return bool(msg.states) and _finite([msg.states[0].q])
    except (AttributeError, IndexError, TypeError):
        return False


class _Stream:
    """Arrival times and validity of one topic; the handler may run on a DDS thread."""

    def __init__(self, valid: Callable, clock: Callable[[], int]):
        self._valid = valid
        self._clock = clock
        self._lock = threading.Lock()
        self._count = 0
        self._invalid = 0
        self._first_ns: int | None = None
        self._last_ns: int | None = None
        self._max_gap_ns = 0

    def on_message(self, msg) -> None:
        now_ns = self._clock()
        valid = self._valid(msg)
        with self._lock:
            self._count += 1
            self._invalid += not valid
            if self._last_ns is None:
                self._first_ns = now_ns
            else:
                self._max_gap_ns = max(self._max_gap_ns, now_ns - self._last_ns)
            self._last_ns = now_ns

    def report(self, start_ns: int, end_ns: int) -> dict:
        with self._lock:
            window_s = max(end_ns - start_ns, 1) / 1e9
            if self._count == 0:
                return {"rate_hz": 0.0, "max_age_ms": None, "valid": False}
            oldest_ns = max(self._max_gap_ns, self._first_ns - start_ns, end_ns - self._last_ns)
            return {
                "rate_hz": round(self._count / window_s, 2),
                "max_age_ms": round(oldest_ns / 1e6, 1),
                "valid": self._invalid == 0,
            }


def _read_fsm_id() -> int | None:
    try:
        from ._fsm_reader import FsmReader  # noqa: PLC0415

        return FsmReader().read()
    except Exception:  # noqa: BLE001
        return None


def run(args, *, clock: Callable[[], int], sleep: Callable[[float], None]) -> dict:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber  # noqa: PLC0415
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_  # noqa: PLC0415
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # noqa: PLC0415

    ChannelFactoryInitialize(args.domain_id, args.iface)
    streams, subscribers = {}, []
    try:
        for key, topic in _STREAMS:
            is_body = key == "lowstate"
            stream = streams[key] = _Stream(_lowstate_valid if is_body else _dex1_valid, clock)
            subscriber = ChannelSubscriber(topic, LowState_ if is_body else MotorStates_)
            subscribers.append(subscriber)
            subscriber.Init(stream.on_message, 10)
        start_ns = clock()
        end_ns = start_ns + int(args.seconds * 1e9)
        while (now_ns := clock()) < end_ns:
            sleep(min(_POLL_S, (end_ns - now_ns) / 1e9))
        end_ns = clock()
        report = {key: stream.report(start_ns, end_ns) for key, stream in streams.items()}
    finally:
        for subscriber in subscribers:
            try:
                subscriber.Close()
            except Exception:  # noqa: BLE001
                pass
    report["fsm_id"] = _read_fsm_id()
    report["device_id"] = device_identity(args.iface, args.body_ip, args.arp_path)
    report["ok"] = (
        all(
            report[key]["valid"] and report[key]["max_age_ms"] is not None
            and report[key]["max_age_ms"] <= _MAX_AGE_MS
            for key, _ in _STREAMS
        )
        and report["fsm_id"] is not None
        and report["device_id"] is not None
    )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m unitree_g1_node.doctor", description=__doc__.splitlines()[0])
    parser.add_argument("--iface", required=True, help="the NIC wired to the G1 body")
    parser.add_argument("--seconds", type=float, default=5.0, help="how long to listen (default 5)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument(
        "--body-ip", default=os.environ.get("UNITREE_G1_BODY_IP", _DEFAULT_BODY_IP),
        help="the body's IP in the ARP table (default $UNITREE_G1_BODY_IP or %(default)s)",
    )
    parser.add_argument("--arp-path", default="/proc/net/arp", help="the ARP table to read")
    parser.add_argument("--domain-id", type=int, default=int(os.environ.get("DDS_DOMAIN_ID", "0")))
    return parser


def _print_text(report: dict) -> None:
    for key, topic in _STREAMS:
        stream = report[key]
        age = "never" if stream["max_age_ms"] is None else f"{stream['max_age_ms']} ms"
        state = "valid" if stream["valid"] else "INVALID"
        print(f"{topic:22} {stream['rate_hz']:8.2f} Hz  max age {age:>10}  {state}")
    print(f"fsm_id     {report['fsm_id']}")
    print(f"device_id  {report['device_id']}")
    print(f"ok         {report['ok']}")


def main(
    argv=None, *, clock: Callable[[], int] = time.monotonic_ns, sleep: Callable[[float], None] = time.sleep,
) -> int:
    args = _parser().parse_args(argv)
    report = run(args, clock=clock, sleep=sleep)
    if args.json:
        print(json.dumps(report))
    else:
        _print_text(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
