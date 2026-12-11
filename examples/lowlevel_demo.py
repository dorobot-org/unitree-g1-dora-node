#!/usr/bin/env python3
"""Mode B low-level demo driver — exercises vendor.unitree.g1.lowcmd.* verbs.

Emits one SPEC §7.1 envelope per tick (drive with `dora/timer/secs/1`):

  t=0   vendor.unitree.g1.lowcmd.stand_ready    ← bent-knee stable standing pose (3s)
  t=5   vendor.unitree.g1.lowcmd.swing_ankles   ← oscillate ankles
  t=15  vendor.unitree.g1.lowcmd.stand_ready    ← settle back to standing

Prerequisite: the MuJoCo scene's `<keyframe name="home">` qpos must
match :func:`unitree_g1_node._lowcmd.stand_ready_keyframe_qpos`
(pelvis at z=0.74 + STAND_READY_POSE joints). The dora node's
StandReady routine holds the same pose, so sim + dora agree from
t=0 onward and the robot stays upright. Without the keyframe the
sim starts in T-pose and falls before the dora node can catch it —
see docs/sim-setup-mujoco.md for the patch.

After t=15 the driver goes idle. Restart `dora start` to replay.

Use printer.py downstream to watch cmd_response / state / safety_event.

Mirrors the Unitree low-level example's Stage1+2+3 progression but
through SPEC-VENDOR-NODE-V1 verbs — i.e., over the dora dataflow,
exercising the externalized vendor adapter end-to-end against the sim.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pyarrow as pa
from dora import Node


TARGET = "unitree-g1-001"


def _now_iso() -> str:
    return (datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"))


def _envelope(verb: str, params: dict | None = None) -> dict:
    return {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "verb": verb,
        "target": TARGET,
        "request_id": str(uuid.uuid4()),
        "ts": _now_iso(),
        "auth": {"cmd_token": "lowlevel-demo"},
        "params": params or {},
    }


# Tick index → (verb, params) — missing ticks emit nothing.
SEQUENCE: dict[int, tuple[str, dict | None]] = {
    0:  ("vendor.unitree.g1.lowcmd.stand_ready", {"duration_s": 3.0}),
    5:  ("vendor.unitree.g1.lowcmd.swing_ankles", {"cycle_s": 1.0}),
    15: ("vendor.unitree.g1.lowcmd.stand_ready", {"duration_s": 2.0}),
}


def main() -> None:
    node = Node()
    tick = 0
    for event in node:
        if event.get("type") != "INPUT" or event.get("id") != "tick":
            continue
        step = SEQUENCE.get(tick)
        if step is not None:
            verb, params = step
            env = _envelope(verb, params)
            node.send_output("cmd_request", pa.array([json.dumps(env)]))
            print(f"[t={tick:02d}] → {verb} {params or '{}'}", flush=True)
        else:
            print(f"[t={tick:02d}] (idle)", flush=True)
        tick += 1


if __name__ == "__main__":
    main()
