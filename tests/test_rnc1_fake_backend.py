"""The in-process fake arm_sdk backend that RNC/1 R0 runs use (``UNITREE_G1_BACKEND=fake``)."""

import json
import sys
import types

import numpy as np
import pyarrow as pa
import pytest

from test_rnc1_mode import TARGET, action, request
from test_rnc1_status import Clock
from unitree_g1_node._fake_backend import STAND_POSE_25, FakeArmSdkBackend
from unitree_g1_node._lowcmd import STAND_READY_POSE
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES
from unitree_g1_node.rnc1 import build_node

MS = 1_000_000
TICK_MS = 20
TICK_EVENT = {"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}
FAKE_ENV = {"UNITREE_G1_RNC1": "1", "UNITREE_G1_BACKEND": "fake"}
# A larger arm move than TARGET (elbows +0.5 rad from the stand pose), inside the wrist workspace.
REACH = TARGET.copy()
REACH[[16, 21]] = 1.0
REACH[23:] = 0.8


class FakeRig:
    """A node built by ``build_node`` over the fake backend, on a test clock."""

    def __init__(self, **env):
        self.clock = Clock(10_000 * MS)
        self.node = build_node({**FAKE_ENV, **env}, clock=self.clock)
        self.sent = []
        self.tick()

    def out(self, name, value, metadata=None):
        self.sent.append((name, value, metadata))

    def send(self, port, obj):
        event = {"type": "INPUT", "id": port, "value": pa.array([json.dumps(obj)]), "metadata": {}}
        self.node.on_event(event, self.out)

    def tick(self, n=1):
        for _ in range(n):
            self.clock.advance(TICK_MS)
            self.node.on_event(TICK_EVENT, self.out)

    @property
    def status(self):
        return self.node.status()

    def joints(self):
        return next(v for n, v, _ in reversed(self.sent) if n == "joint_state").to_numpy()


class _BlockSdk:
    def __init__(self):
        self.attempts = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "unitree_sdk2py":
            self.attempts.append(name)
            raise ImportError(f"the fake backend imported {name}")
        return None


def test_fake_backend_never_imports_unitree_sdk2py(monkeypatch):
    import unitree_g1_node.node as node_mod

    for name in [n for n in sys.modules if n.split(".")[0] == "unitree_sdk2py"]:
        monkeypatch.delitem(sys.modules, name)
    block = _BlockSdk()
    monkeypatch.setattr(sys, "meta_path", [block, *sys.meta_path])
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)

    sent = []

    class Node:
        def __iter__(self):
            for _ in range(10):
                yield TICK_EVENT

        def send_output(self, name, value, metadata=None):
            sent.append((name, value, metadata))

    dora = types.ModuleType("dora")
    dora.Node = Node
    monkeypatch.setitem(sys.modules, "dora", dora)

    node_mod.main()  # UNITREE_G1_RNC1=1 dispatches to rnc1.main()

    status = json.loads([v for n, v, _ in sent if n == "robot_status"][-1][0].as_py())
    assert (status["backend"], status["state"], status["fault"]) == ("fake", "HOLDING", None)
    assert status["device_id"] == "fake:g1-r0"
    assert {"joint_state", "imu_state"} <= {n for n, _, _ in sent}
    assert block.attempts == []
    assert "unitree_sdk2py" not in sys.modules


def test_fake_node_holds_and_publishes_telemetry():
    rig = FakeRig()
    rig.tick(100)  # 2 s: well past the 1.5 s telemetry grace
    status = rig.status
    assert (status["state"], status["fault"], status["backend"]) == ("HOLDING", None, "fake")
    np.testing.assert_allclose(rig.joints(), STAND_POSE_25, atol=1e-6)
    imu = next(v for n, v, _ in reversed(rig.sent) if n == "imu_state").to_numpy()
    np.testing.assert_allclose(imu[:4], [1, 0, 0, 0])


def test_fake_backend_mode_follow_and_handback_end_to_end():
    rig = FakeRig()
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    assert rig.status["grant_id"] == "g-1" and rig.status["epoch"] == epoch + 1
    for _ in range(120):
        action(rig, "g-1", REACH)
        rig.tick()
    assert rig.status["state"] == "RUNNING"
    joints = rig.joints()
    np.testing.assert_allclose(joints[12:], REACH[12:], atol=0.01)  # arms and grippers reached the target
    np.testing.assert_allclose(joints[:12], STAND_POSE_25[:12], atol=1e-6)  # legs untouched

    rig.send("mode", request(rig, None, id="hb-1"))
    assert rig.status["mode"] == "releasing"  # ramp_weight: the stop only arms the ramp-out
    rig.tick(40)
    status = rig.status
    assert (status["mode"], status["mode_id"], status["state"]) == (None, "hb-1", "HOLDING")
    assert status["epoch"] == epoch + 3  # grant, hand-back accepted, hand-back complete
    rig.tick(25)  # the vendor controller holds the stand pose once the overlay is released
    joints = rig.joints()
    assert np.max(np.abs(joints[:23] - STAND_POSE_25[:23])) < 0.05
    np.testing.assert_allclose(joints[23:], REACH[23:], atol=1e-6)  # the hand-back holds the grippers


@pytest.mark.parametrize(
    "env, expected",
    [
        ({"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "0.5"}, "telemetry_lost"),
        ({"UNITREE_G1_FAKE_FAIL_WRITES_AFTER": "5"}, "write_failed"),
    ],
)
def test_fake_backend_fault_injection_paths(env, expected):
    rig = FakeRig(**env)
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    assert rig.status["grant_id"] == "g-1"
    for _ in range(150):
        action(rig, "g-1", TARGET)
        rig.tick()
        if rig.status["state"] == "FAULT":
            break
    status = rig.status
    assert (status["state"], status["fault"]) == ("FAULT", expected)
    assert status["grant_id"] is None


@pytest.mark.parametrize(
    "env",
    [
        {"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "soon"},
        {"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "inf"},
        {"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "1e300"},
        {"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "nan"},
        {"UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S": "-0.5"},
        {"UNITREE_G1_FAKE_FAIL_WRITES_AFTER": "-1"},
        {"UNITREE_G1_FAKE_FAIL_WRITES_AFTER": "2.5"},
    ],
    ids=lambda env: "=".join(*env.items()),
)
def test_fake_backend_invalid_fault_injection_faults_at_init(env):
    rig = FakeRig(**env)
    (key, value), = env.items()
    assert rig.status["fault"] == f"fake_config_invalid:{key}={value}"
    rig.tick(100)
    assert rig.status["fault"] == f"fake_config_invalid:{key}={value}"  # no controller, no other fault


def test_fake_backend_accepts_a_large_finite_drop_delay():
    rig = FakeRig(UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S="86400")
    rig.tick(100)
    assert (rig.status["state"], rig.status["fault"]) == ("HOLDING", None)


# -- the simulation itself -------------------------------------------------------------


def test_fake_backend_stand_pose_comes_from_the_lowcmd_stand_ready_pose():
    expected = [STAND_READY_POSE[motor] for motor in BODY_MOTOR_INDICES]
    np.testing.assert_allclose(STAND_POSE_25[:23], expected)
    np.testing.assert_array_equal(STAND_POSE_25[23:], [0.0, 0.0])  # grippers open


def test_fake_backend_first_order_arms_and_rate_limited_grippers():
    clock = Clock(5 * MS)
    backend = FakeArmSdkBackend(clock=clock)
    assert backend.ramp_weight is True
    state = backend.read()
    assert state.imu[:4] == (1.0, 0.0, 0.0, 0.0) and state.capture_monotonic_ns == 5 * MS
    pose = STAND_POSE_25.copy()
    pose[[16, 21]] += 0.5
    pose[:12] += 0.3  # arm_sdk never moves the legs
    pose[23:] = [1.0, 0.0]

    backend.write(pose, 0.5)
    joints = backend.read().joints
    blend = 0.5 * pose[16] + 0.5 * STAND_POSE_25[16]
    assert joints[16] == pytest.approx(STAND_POSE_25[16] + 0.2 * (blend - STAND_POSE_25[16]))
    np.testing.assert_allclose(joints[:12], STAND_POSE_25[:12])
    np.testing.assert_allclose(joints[23:], [0.18 / 5.4, 0.0])  # at most 0.18 rad of travel per tick

    backend.write(pose, 0.5, hold_grippers=True)
    np.testing.assert_allclose(backend.read().joints[23:], [0.18 / 5.4, 0.0])

    frozen = backend.read().joints.copy()
    frozen[23:] = [0.5, 0.0]
    backend.write_frozen(frozen, 0.0)  # weight 0: the arms go to the stand pose, grippers to the target
    np.testing.assert_allclose(backend.read().joints[23:], [2 * 0.18 / 5.4, 0.0])


def test_fake_backend_fault_injection_constructor():
    clock = Clock(0)
    backend = FakeArmSdkBackend(drop_telemetry_after_s=0.1, fail_writes_after=2, clock=clock)
    backend.write(STAND_POSE_25, 1.0)
    backend.write(STAND_POSE_25, 1.0)
    with pytest.raises(RuntimeError, match="injected"):
        backend.write(STAND_POSE_25, 1.0)
    with pytest.raises(RuntimeError, match="injected"):
        backend.write_frozen(STAND_POSE_25, 1.0)
    assert backend.read() is not None
    clock.advance(100)
    assert backend.read() is None
