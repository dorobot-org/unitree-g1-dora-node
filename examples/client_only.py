#!/usr/bin/env python3
"""Mode C — using unitree_g1_node.client types without dora-rs.

For Unitree G1, "Mode C" means consuming the shared state schema in plain
Python — apps that listen to a recorded lowstate dump or subscribe to
rt/lowstate via their own DDS stack (e.g., unitree_sdk2_python or
cyclonedds-python) can use these dataclasses + enums directly without
bringing in dora-rs.

(Unlike AgiBot A2, Unitree G1 has no separate HTTP client library; motion
control runs through unitree_sdk2_python.LocoClient wired in by
UnitreeG1Node in Mode A/B. Apps that want to drive G1 without dora must
use unitree_sdk2_python directly, which the user installs as a system
dep.)

Run from inside references/unitree-g1-dora-node/ in a venv where dora-rs
is NOT installed:

    python examples/client_only.py
"""
from __future__ import annotations

import json
import sys

from unitree_g1_node.client import (
    G1FsmId, G1BalanceMode, G1MotionMode,
    G1LowState, G1MotorState, G1Imu,
)


def main() -> int:
    # FSM round-trip sanity
    for fsm in G1FsmId:
        assert G1FsmId.safe_from_int(int(fsm)) is fsm
    assert G1FsmId.safe_from_int(999) is None

    # Build a sample lowstate (29-joint humanoid)
    lowstate = G1LowState(
        mode_machine=2,
        tick=12345,
        imu=G1Imu(quaternion=[1.0, 0.0, 0.0, 0.0]),
        motors=[G1MotorState() for _ in range(29)],
    )
    from dataclasses import asdict
    snap = asdict(lowstate)

    print(f"G1LowState has {len(snap)} top-level keys; motors len={len(snap['motors'])}")
    print(f"FSM ids:        {[m.value for m in G1FsmId]}")
    print(f"Balance modes:  {[m.value for m in G1BalanceMode]}")
    print(f"Motion modes:   {[m.value for m in G1MotionMode]}")
    print()
    print("First motor:")
    print(json.dumps(snap["motors"][0], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
