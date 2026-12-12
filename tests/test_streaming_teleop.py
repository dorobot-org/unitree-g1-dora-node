import json
import time
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from unitree_g1_node._arm_sdk import StreamingState
from unitree_g1_node.client.mujoco_sim import MujocoG1Sim
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES, JOINT_NAMES_25

from test_node_vendor_verbs import _input_event, _request_envelope
from fakes import FakeLocoClient
from unitree_g1_node.node import UnitreeG1Node


class Output:
    def __init__(self):
        self.events = {}

    def send_output(self, name, value, metadata=None):
        self.events[name] = (value, metadata)

    def payload(self, name):
        return json.loads(self.events[name][0][0].as_py())


class StreamBackend:
    ramp_weight = True

    def __init__(self):
        self.writes = []
        self.pose = np.zeros(25, dtype=np.float32)

    def read(self):
        return StreamingState(
            self.pose.copy(), (1, 0, 0, 0, 0, 0, 0, 0, 0, 9.81),
            getattr(self, "capture_ns", time.monotonic_ns()),
            getattr(self, "capture_utc_ns", time.time_ns()),
        )

    def write(self, pose, weight):
        self.writes.append((pose.copy(), weight))
        if weight:
            self.pose = pose.copy()


@pytest.fixture
def setup(monkeypatch):
    from unitree_g1_node._arm_sdk import ArmSdkDex1Controller

    monkeypatch.setenv("ROBOT_ID", "unitree-g1-001")
    arm, sim = StreamBackend(), StreamBackend()
    controller = ArmSdkDex1Controller(arm_sdk=arm, lowcmd_sim=sim)
    node = UnitreeG1Node(loco_client=FakeLocoClient(), teleop_controller=controller)
    return node, Output(), arm, sim


def verb(node, output, name, *, owner="owner", **params):
    node.on_event(_input_event(_request_envelope(name, cmd_token=owner, params=params)), output)
    return output.payload("cmd_response")


def action(node, output, *, tracking="OK", age_ms=0, target=None):
    if target is None:
        target = [1.0] * 25
    node.on_event({
        "type": "INPUT",
        "id": "action_joint",
        "value": pa.array(target, type=pa.float32()),
        "metadata": {
            "source_id": "xr", "capture_monotonic_ns": time.monotonic_ns() - age_ms * 1_000_000,
            "capture_utc_ns": time.time_ns() - age_ms * 1_000_000,
            "tracking_state": tracking, "calibration_id": "room",
        },
    }, output)


def test_enable_requires_current_controller_and_unleased_action_is_audited(setup):
    node, out, arm, sim = setup
    action(node, out)
    assert not arm.writes and not sim.writes
    assert out.payload("safety_event")["payload"]["event"] == "teleop_unleased"
    assert not verb(node, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")["ok"]
    assert verb(node, out, "vendor.unitree.g1.loco.stand_up")["ok"]
    assert not verb(node, out, "vendor.unitree.g1.teleop.enable", owner="other", mode="arm_sdk")["ok"]


@pytest.mark.parametrize("mode", ["arm_sdk", "lowcmd_sim"])
def test_streaming_hold_and_frozen_wire_schema(setup, mode):
    node, out, arm, sim = setup
    backend = arm if mode == "arm_sdk" else sim
    assert verb(node, out, "vendor.unitree.g1.loco.stand_up")["ok"]
    assert verb(node, out, "vendor.unitree.g1.teleop.enable", mode=mode)["ok"]
    action(node, out)
    pose = backend.writes[-1][0]
    assert pose[13] == pytest.approx(0.08)
    assert out.payload("tracking_status")["safety_state"] == "CLAMPED"
    for name, size in (("joint_state", 25), ("imu_state", 10)):
        value, metadata = out.events[name]
        assert len(value) == size and value.type == pa.float32()
        assert set(metadata) == {"source_id", "capture_monotonic_ns", "capture_utc_ns"}
    action(node, out, tracking="LOST")
    np.testing.assert_array_equal(backend.writes[-1][0], pose)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_LOST"
    assert set(out.payload("tracking_status")) == {
        "source_id", "tracking_state", "calibrated", "calibration_id", "safety_state", "ts_ns",
    }
    assert verb(node, out, "vendor.unitree.g1.teleop.disable")["ok"]
    writes = len(backend.writes)
    action(node, out)
    assert len(backend.writes) == writes


@pytest.mark.parametrize("stop", ["robot.estop", "vendor.unitree.g1.loco.damp", "vendor.unitree.g1.loco.stop_move"])
def test_stop_disables_streaming(setup, stop):
    node, out, arm, _ = setup
    verb(node, out, "vendor.unitree.g1.loco.stand_up")
    verb(node, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")
    action(node, out)
    assert verb(node, out, stop)["ok"]
    assert arm.writes[-1][1] == 0.0
    last_write = len(arm.writes)
    action(node, out)
    assert len(arm.writes) == last_write
    assert out.payload("tracking_status")["safety_state"] == "ESTOPPED"


def test_timeout_without_another_action_and_release_disable(setup):
    node, out, arm, _ = setup
    verb(node, out, "vendor.unitree.g1.loco.stand_up")
    verb(node, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")
    action(node, out)
    pose = arm.writes[-1][0]
    node.tick_teleop_once(out, now_ns=time.monotonic_ns() + 101_000_000)
    np.testing.assert_array_equal(arm.writes[-1][0], pose)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_TIMEOUT"
    assert verb(node, out, "robot.release_control")["ok"]
    assert arm.writes[-1][1] == 0


def test_23dof_scene_maps_named_joints_and_simulates_grippers(tmp_path):
    pytest.importorskip("mujoco")
    # Small headless scene with the same named joints and compact actuator order.
    body = "".join(
        f'<body pos="0 {i} 0"><joint name="{name}_joint"/><geom type="sphere" size=".01"/></body>'
        for i, name in enumerate(JOINT_NAMES_25[:23])
    )
    motors = "".join(f'<motor joint="{name}_joint"/>' for name in JOINT_NAMES_25[:23])
    scene = tmp_path / "g1.xml"
    scene.write_text(f'<mujoco><worldbody>{body}</worldbody><actuator>{motors}</actuator></mujoco>')
    with MujocoG1Sim(scene, realtime=False) as sim:
        assert sim.lowstate_sub.latest().motor_state[BODY_MOTOR_INDICES[-1]].q == 0
        sim.set_dex1_target([0.75, 0.25])
        deadline = time.monotonic() + 1
        while sim.dex1_position()[0] < 0.7 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sim.dex1_position() == pytest.approx([0.75, 0.25], abs=0.05)


def test_timely_lost_frames_stay_frozen_lost(setup, monkeypatch):
    node, out, _, _ = setup
    base = time.monotonic_ns()
    wall = time.time_ns()
    elapsed = 0
    monkeypatch.setattr(time, "monotonic_ns", lambda: base + elapsed)
    monkeypatch.setattr(time, "time_ns", lambda: wall + elapsed)
    verb(node, out, "vendor.unitree.g1.loco.stand_up")
    verb(node, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")
    elapsed = 140_000_000
    action(node, out, tracking="LOST")
    node.tick_teleop_once(out)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_LOST"


def test_legacy_dataflow_with_backend_retains_original_capabilities(setup):
    robot, out, *_ = setup
    out.node_config = lambda: {"inputs": {"cmd_request": {}}, "outputs": ["capabilities"]}
    robot.start(out)
    try:
        assert len(out.payload("capabilities")["commands"]) == 25
        assert not verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")["ok"]
    finally:
        robot.stop()


@pytest.mark.parametrize("arm_accepts_stop", [True, False])
def test_hardware_estop_replaces_both_gripper_targets_even_if_arm_write_fails(arm_accepts_stop):
    from types import SimpleNamespace

    from unitree_g1_node._arm_sdk import ArmSdkDex1Controller, DdsArmSdkBackend
    from unitree_g1_node._offline_sdk import FakeLowCmd

    backend = object.__new__(DdsArmSdkBackend)
    backend._make_arm_cmd = lambda: FakeLowCmd(motor_cmd=FakeLowCmd().motor_cmd + [SimpleNamespace(q=0.0)])
    backend._body = SimpleNamespace(latest=lambda: SimpleNamespace(mode_machine=1))
    backend._crc = SimpleNamespace(Crc=lambda cmd: 0)
    backend._arm = SimpleNamespace(Write=lambda cmd: arm_accepts_stop)
    backend._grippers = []
    gripper_writes = [[], []]
    for measured, writes in zip([4.5, 2.3], gripper_writes):
        pub = SimpleNamespace(Write=lambda msg, writes=writes: writes.append(msg.cmds[0].q))
        sub = SimpleNamespace(
            latest=lambda measured=measured, **kwargs: SimpleNamespace(states=[SimpleNamespace(q=measured)]),
        )
        msg = SimpleNamespace(cmds=[SimpleNamespace(q=0.0, kp=5.0)])
        backend._grippers.append((pub, sub, msg))
    controller = ArmSdkDex1Controller(arm_sdk=backend)
    controller._backend = backend
    controller._command = np.ones(25, dtype=np.float32)
    if arm_accepts_stop:
        controller.stop()
    else:
        with pytest.raises(RuntimeError, match="arm_sdk"):
            controller.stop()
    assert gripper_writes == [[4.5], [2.3]]


def test_enable_without_guarded_frame_never_writes_to_actuators(setup):
    robot, out, arm, _ = setup
    verb(robot, out, "vendor.unitree.g1.loco.stand_up")
    verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")
    robot.tick_teleop_once(out, now_ns=time.monotonic_ns() + 200_000_000)
    assert not arm.writes
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_TIMEOUT"


def test_burst_coalesces_actuator_steps_and_duplicate_lost_freezes(setup, monkeypatch):
    robot, out, arm, _ = setup
    base = time.monotonic_ns()
    wall = time.time_ns()
    elapsed = 0
    monkeypatch.setattr(time, "monotonic_ns", lambda: base + elapsed)
    monkeypatch.setattr(time, "time_ns", lambda: wall + elapsed)
    verb(robot, out, "vendor.unitree.g1.loco.stand_up")
    verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")
    elapsed = 20_000_000
    action(robot, out)
    first = arm.writes[-1][0][13]
    for elapsed in (21_000_000, 22_000_000, 23_000_000):
        action(robot, out)
    assert arm.writes[-1][0][13] == first
    elapsed = 40_000_000
    robot.tick_teleop_once(out)
    assert arm.writes[-1][0][13] == pytest.approx(first + 0.08)
    action(robot, out, tracking="LOST", age_ms=17)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_LOST"
    elapsed = 60_000_000
    action(robot, out, target=[0.0] * 25)
    assert arm.writes[-1][0][13] == pytest.approx(first + 0.06)


def test_cached_telemetry_keeps_capture_time_and_is_only_emitted_once(setup):
    robot, out, arm, _ = setup
    arm.capture_ns = 42
    arm.capture_utc_ns = 123
    robot.tick_teleop_once(out)
    assert out.events["joint_state"][1]["capture_monotonic_ns"] == 42
    assert out.events["imu_state"][1]["capture_utc_ns"] == 123
    del out.events["joint_state"], out.events["imu_state"]
    robot.tick_teleop_once(out)
    assert "joint_state" not in out.events and "imu_state" not in out.events
