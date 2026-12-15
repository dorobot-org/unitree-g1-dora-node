"""The recorder behind the fake modules; ``install`` swaps in a fresh one per test."""

from __future__ import annotations

import json

from . import messages


class FakeSdk:
    def __init__(self):
        self.factory_init: list[tuple] = []
        self.publishers: list = []
        self.subscribers: list = []
        # topic -> what Write() returns (default True), or an exception to raise
        self.write_results: dict[str, object] = {}
        # The fake RPC side (see rpc.py).
        self.rpc_clients: list = []
        self.rpc_calls: list[tuple[int, str]] = []
        self.rpc_reply = (0, json.dumps({"data": 500}))  # (code, data) or an exception
        self.motion_constructed: list[str] = []
        self.motion_calls: list[str] = []

    # -- channels -----------------------------------------------------------------

    def published(self, topic: str) -> list:
        return [msg for pub in self.publishers if pub.name == topic for msg in pub.messages]

    def deliver(self, topic: str, message) -> int:
        """Hand ``message`` to every initialized subscriber of ``topic``; return how many."""
        handlers = [sub.handler for sub in self.subscribers if sub.name == topic and sub.handler]
        for handler in handlers:
            handler(message)
        return len(handlers)

    # -- message builders ---------------------------------------------------------

    @staticmethod
    def lowstate(joints_by_motor: dict[int, float] | None = None, *, mode_machine: int = 5):
        state = messages.unitree_hg_msg_dds__LowState_()
        state.mode_machine = mode_machine
        state.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        state.imu_state.accelerometer = [0.0, 0.0, 9.81]
        for index, q in (joints_by_motor or {}).items():
            state.motor_state[index].q = q
        return state

    @staticmethod
    def motor_states(q: float):
        state = messages.unitree_go_msg_dds__MotorState_()
        state.q = q
        return messages.MotorStates_(states=[state])


current = FakeSdk()
