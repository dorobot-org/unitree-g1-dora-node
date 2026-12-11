#!/usr/bin/env python3
"""Mode B example driver — emits one robot.heartbeat envelope per tick.

For demo + smoke purposes only. Real apps construct envelopes per
SPEC-VENDOR-NODE-V1 §7.1 and route them through the dora dataflow.
"""
import json
import uuid
from datetime import datetime, timezone

import pyarrow as pa
from dora import Node


def _now_iso() -> str:
    return (datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"))


def _heartbeat_envelope() -> dict:
    return {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "verb": "robot.heartbeat",
        "target": "unitree-g1-001",
        "request_id": str(uuid.uuid4()),
        "ts": _now_iso(),
        "auth": {"cmd_token": "mode-b-demo"},
        "params": {},
    }


def main() -> None:
    node = Node()
    for event in node:
        if event.get("type") == "INPUT" and event.get("id") == "tick":
            envelope = _heartbeat_envelope()
            node.send_output("cmd_request", pa.array([json.dumps(envelope)]))


if __name__ == "__main__":
    main()
