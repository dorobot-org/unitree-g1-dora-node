import json
import threading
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
        self.safety_events = []

    def send_output(self, name, value, metadata=None):
        self.events[name] = (value, metadata)
        if name == "safety_event":
            self.safety_events.append(self.payload(name)["payload"])

    def payload(self, name):
        return json.loads(self.events[name][0][0].as_py())


class StreamBackend:
    ramp_weight = True

    def __init__(self):
        self.writes = []
        self.pose = np.zeros(25, dtype=np.float32)
        self.connected = True

    def read(self):
        if not self.connected:
            return None
        return StreamingState(
            self.pose.copy(), (1, 0, 0, 0, 0, 0, 0, 0, 0, 9.81),
            getattr(self, "capture_ns", time.monotonic_ns()),
            getattr(self, "capture_utc_ns", time.time_ns()),
        )

    def write(self, pose, weight, *, hold_grippers=False):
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


@pytest.mark.parametrize("stop", ["robot.estop", "vendor.unitree.g1.loco.damp"])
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
        controller.stop(immediate=True)
    else:
        with pytest.raises(RuntimeError, match="arm_sdk"):
            controller.stop(immediate=True)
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


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(mono=1_000_000_000, utc=1_800_000_000_000_000_000)
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock.mono)
    monkeypatch.setattr(time, "time_ns", lambda: clock.utc + clock.mono)
    return clock


def enable_arm(robot, out, **params):
    assert verb(robot, out, "vendor.unitree.g1.loco.stand_up")["ok"]
    assert verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk", **params)["ok"]


@pytest.mark.parametrize("first_read", ["tick", "action"])
def test_telemetry_dropout_freezes_and_recovers_without_damp(setup, clock, first_read):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    held = arm.writes[-1][0].copy()
    arm.connected = False
    clock.mono += 20_000_000
    if first_read == "action":
        action(robot, out, target=[0.0] * 25)
    else:
        robot.tick_teleop_once(out)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_TIMEOUT"
    assert out.safety_events[-1]["event"] == "teleop_telemetry_dropout"
    clock.mono += 1_490_000_000
    robot.tick_teleop_once(out)
    assert robot._loco.fsm_id == 4
    assert [event["event"] for event in out.safety_events].count("teleop_telemetry_dropout") == 1
    assert len(arm.writes) >= 2 and arm.writes[-1][1] == arm.writes[0][1] > 0
    np.testing.assert_array_equal(arm.writes[-1][0], held)

    arm.connected = True
    clock.mono += 20_000_000
    action(robot, out, target=[0.0] * 25)
    assert arm.writes[-1][0][13] == pytest.approx(held[13] - 0.02)
    arm.connected = False
    clock.mono += 20_000_000
    robot.tick_teleop_once(out)
    assert robot._loco.fsm_id == 4
    clock.mono += 1_500_000_000
    robot.tick_teleop_once(out)
    assert robot._loco.fsm_id == 1
    assert out.payload("tracking_status")["safety_state"] == "ESTOPPED"
    assert out.safety_events[-1]["event"] == "teleop_backend_unreachable"


def test_dropout_after_disable_keeps_standing_and_preserves_lease(setup, clock):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    assert verb(robot, out, "vendor.unitree.g1.teleop.disable")["ok"]
    arm.connected = False
    for _ in range(100):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    assert robot._loco.fsm_id == 4
    assert all(event["event"] != "teleop_backend_unreachable" for event in out.safety_events)
    arm.connected = True
    assert verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")["ok"]


@pytest.mark.parametrize("params", [
    {"watchdog_timeout_ms": 9}, {"watchdog_timeout_ms": 251},
    {"watchdog_timeout_ms": 3_600_000}, {"unexpected": True},
])
def test_enable_rejects_out_of_range_watchdog_and_unknown_params(setup, params):
    robot, out, *_ = setup
    verb(robot, out, "vendor.unitree.g1.loco.stand_up")
    response = verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk", **params)
    assert response["code"] == "INVALID_PARAMS"


@pytest.mark.parametrize("timeout", [10, 250])
def test_enable_accepts_bounded_watchdog_endpoints(setup, timeout):
    robot, out, *_ = setup
    enable_arm(robot, out, watchdog_timeout_ms=timeout)


@pytest.mark.parametrize("stop", ["teleop.disable", "loco.stop_move"])
def test_standing_overlay_stop_ramps_weight_and_repeats_zero(setup, clock, stop):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    for _ in range(25):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    assert arm.writes[-1][1] == 1
    held = arm.writes[-1][0]
    writes = len(arm.writes)
    assert verb(robot, out, "vendor.unitree.g1." + stop)["ok"]
    action(robot, out, target=[0.0] * 25)
    for _ in range(30):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    release = arm.writes[writes:]
    weights = [weight for _, weight in release]
    assert len([weight for weight in weights if 0 < weight < 1]) >= 20
    assert weights == sorted(weights, reverse=True)
    assert weights[-3:] == [0.0] * 3
    for pose, _ in release:
        np.testing.assert_array_equal(pose, held)
    assert robot._loco.fsm_id == 4


def test_direct_lowcmd_waits_for_the_arm_overlay_to_disengage(setup, clock):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    started = []
    robot._lowcmd = SimpleNamespace(
        start=lambda: started.append(arm.writes[-1][1]),
        set_routine=lambda routine: None,
    )
    assert verb(robot, out, "vendor.unitree.g1.lowcmd.hold_zero")["code"] == "CONTROLLER_BUSY"
    assert not started
    for _ in range(27):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    assert verb(robot, out, "vendor.unitree.g1.lowcmd.hold_zero")["ok"]
    assert started == [0.0]


def test_overlay_retries_zero_weight_when_the_publisher_drops_it(setup, clock):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    assert verb(robot, out, "vendor.unitree.g1.teleop.disable")["ok"]
    write = arm.write
    drop_zero = True

    def unreliable_write(pose, weight, **kwargs):
        if weight == 0 and drop_zero:
            raise RuntimeError("DDS sample dropped")
        write(pose, weight, **kwargs)

    arm.write = unreliable_write
    for _ in range(30):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    assert verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")["code"] == "CONTROLLER_BUSY"
    assert robot._loco.fsm_id == 4
    drop_zero = False
    for _ in range(3):
        clock.mono += 20_000_000
        robot.tick_teleop_once(out)
    assert [weight for _, weight in arm.writes[-3:]] == [0.0, 0.0, 0.0]
    assert verb(robot, out, "vendor.unitree.g1.teleop.enable", mode="arm_sdk")["ok"]


def gesture(robot, out, clock, *, confidence=0.9, source="xr", name="BOTH_PALMS_STOP"):
    robot.on_event({
        "type": "INPUT", "id": "xr_gesture",
        "value": pa.array([json.dumps({
            "gesture": name, "confidence": confidence, "target_type": "stop",
            "target_payload": {}, "source_id": source, "capture_monotonic_ns": clock.mono,
        })]),
    }, out)


def test_stop_gesture_requires_consecutive_distinct_confident_frames(setup, clock):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    clock.mono += 20_000_000
    gesture(robot, out, clock)
    gesture(robot, out, clock)
    assert robot._loco.fsm_id == 4
    assert all(call[0] != "StopMove" for call in robot._loco.calls)
    clock.mono += 20_000_000
    action(robot, out)  # no stop in this frame
    clock.mono += 20_000_000
    gesture(robot, out, clock, confidence=0.79)
    for _ in range(2):
        clock.mono += 20_000_000
        gesture(robot, out, clock)
        action(robot, out)
    assert all(call[0] != "StopMove" for call in robot._loco.calls)
    clock.mono += 20_000_000
    gesture(robot, out, clock, source="other")
    assert all(call[0] != "StopMove" for call in robot._loco.calls)
    gesture(robot, out, clock)
    assert robot._loco.calls[-1][0] == "StopMove"
    assert robot._loco.fsm_id == 4
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_LOST"
    writes = len(arm.writes)
    action(robot, out)
    assert len(arm.writes) == writes
    assert verb(robot, out, "robot.estop")["ok"]
    assert robot._loco.fsm_id == 1 and arm.writes[-1][1] == 0


@pytest.mark.parametrize("slow_verb", ["loco.move", "motion_switcher.check"])
def test_deadman_and_stream_tick_can_run_while_a_verb_is_blocked(setup, clock, slow_verb):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out)
    entered = threading.Event()
    unblock = threading.Event()
    tick_done = threading.Event()
    deadman_done = threading.Event()

    def slow_rpc(*args, **kwargs):
        entered.set()
        unblock.wait(5)
        return "normal"

    params = {}
    if slow_verb == "loco.move":
        robot._loco.Move = slow_rpc
        params = dict(vx=0.1, vy=0.0, vyaw=0.0)
    else:
        robot._switcher = SimpleNamespace(CheckMode=slow_rpc)

    def run_tick():
        robot.tick_teleop_once(out)
        tick_done.set()

    def run_deadman():
        robot._watchdog._last_beat -= 10
        if robot.tick_watchdog_once(out):
            deadman_done.set()

    command = threading.Thread(target=verb, args=(robot, out, "vendor.unitree.g1." + slow_verb), kwargs=params)
    tick = threading.Thread(target=run_tick)
    deadman = threading.Thread(target=run_deadman)
    command.start()
    try:
        assert entered.wait(1)
        clock.mono += 20_000_000
        tick.start()
        assert tick_done.wait(0.5)
        deadman.start()
        assert deadman_done.wait(0.5)
        assert arm.writes[-1][1] == 0
        assert robot._loco.fsm_id == 1
        assert out.safety_events[-1]["event"] == "deadman_timeout"
    finally:
        unblock.set()
        command.join(2)
        for worker in (tick, deadman):
            if worker.ident is not None:
                worker.join(2)
    assert robot._last_velocity == (0.0, 0.0, 0.0)


def test_teleop_enable_rechecks_the_lease_after_stopping_lowcmd(setup):
    robot, out, arm, _ = setup
    assert verb(robot, out, "vendor.unitree.g1.loco.stand_up")["ok"]
    entered = threading.Event()
    unblock = threading.Event()
    deadman_done = threading.Event()

    def stop_lowcmd():
        entered.set()
        unblock.wait(5)

    def run_deadman():
        robot._on_deadman()
        deadman_done.set()

    robot._lowcmd = SimpleNamespace(current_routine_name="off", stop=stop_lowcmd)
    enable = threading.Thread(target=verb, args=(robot, out, "vendor.unitree.g1.teleop.enable"),
                              kwargs={"mode": "arm_sdk"})
    deadman = threading.Thread(target=run_deadman)
    enable.start()
    try:
        assert entered.wait(1)
        deadman.start()
        assert deadman_done.wait(0.5)
        assert robot._loco.fsm_id == 1
    finally:
        unblock.set()
        enable.join(2)
        if deadman.ident is not None:
            deadman.join(2)
    assert out.payload("cmd_response")["code"] == "CONTROLLER_BUSY"
    action(robot, out)
    assert not arm.writes


def test_deadman_reasserts_damp_after_late_stand_up_rpc(setup):
    robot, out, *_ = setup
    entered = threading.Event()
    unblock = threading.Event()
    stand_up = robot._loco.StandUp

    def late_stand_up():
        entered.set()
        unblock.wait(5)
        stand_up()

    robot._loco.StandUp = late_stand_up
    command = threading.Thread(target=verb, args=(robot, out, "vendor.unitree.g1.loco.stand_up"))
    command.start()
    try:
        assert entered.wait(1)
        robot._on_deadman()
        assert robot._loco.fsm_id == 1
        assert verb(robot, out, "vendor.unitree.g1.loco.move", owner="another",
                    vx=0, vy=0, vyaw=0)["code"] == "CONTROLLER_BUSY"
    finally:
        unblock.set()
        command.join(2)
    assert out.payload("cmd_response")["code"] == "CONTROLLER_BUSY"
    assert robot._loco.fsm_id == 1


def test_teleop_verbs_are_advertised_as_full_actuation(setup):
    robot, out, *_ = setup
    advert = verb(robot, out, "robot.get_capabilities")["data"]
    tiers = {command["verb"]: command["safety_tier"] for command in advert["commands"]}
    assert tiers["vendor.unitree.g1.teleop.enable"] == "full_actuation"
    assert tiers["vendor.unitree.g1.teleop.disable"] == "full_actuation"


def test_bounded_future_skew_cannot_extend_the_watchdog(setup, clock):
    robot, out, arm, _ = setup
    enable_arm(robot, out)
    action(robot, out, age_ms=-50)
    assert arm.writes and out.payload("tracking_status")["safety_state"] == "CLAMPED"
    clock.mono += 101_000_000
    robot.tick_teleop_once(out)
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_TIMEOUT"
    writes = len(arm.writes)
    action(robot, out, age_ms=-51)
    assert len(arm.writes) == writes
    assert out.payload("tracking_status")["safety_state"] == "FROZEN_TIMEOUT"


def test_tracking_status_uses_utc_ns(setup, clock):
    robot, out, *_ = setup
    enable_arm(robot, out)
    action(robot, out)
    assert out.payload("tracking_status")["ts_ns"] == time.time_ns()


def test_clamped_safety_events_are_rate_limited(setup, clock):
    robot, out, *_ = setup
    enable_arm(robot, out, max_delta_rad_per_tick=0.001)
    for _ in range(50):
        action(robot, out)
        clock.mono += 20_000_000
    assert out.payload("tracking_status")["safety_state"] == "CLAMPED"
    assert [event["event"] for event in out.safety_events] == ["teleop_clamped"] * 2
