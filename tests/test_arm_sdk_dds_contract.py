"""DdsArmSdkBackend publish-side contract, asserted on what the fake DDS publishers received."""

import numpy as np
import pytest

import fake_unitree_sdk2py
from unitree_g1_node._arm_sdk import ArmSdkDex1Controller, DdsArmSdkBackend
from unitree_g1_node._lowcmd import DEFAULT_KD, DEFAULT_KP
from unitree_g1_node._lowstate_sub import make_lowstate_subscriber
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES

MS = 1_000_000
ARM = "rt/arm_sdk"
DEX1 = ("rt/dex1/left/cmd", "rt/dex1/right/cmd")
DEX1_STATE = ("rt/dex1/left/state", "rt/dex1/right/state")
OPEN_RAD = 5.4
STEP_RAD = 0.18
ARM_MOTORS = BODY_MOTOR_INDICES[12:]
POSE = np.zeros(25, dtype=np.float32)
POSE[12:23] = np.linspace(-0.3, 0.5, 11)
POSE[23:] = 0.5


@pytest.fixture
def sdk(monkeypatch):
    return fake_unitree_sdk2py.install(monkeypatch)


def backend_over(sdk):
    backend = DdsArmSdkBackend(make_lowstate_subscriber())
    assert sdk.factory_init == []  # the backend itself never initializes a channel factory
    return backend


def feed(sdk, *, left=2.7, right=2.7, mode_machine=5):
    """Deliver one rt/lowstate and one sample per Dex1 (None leaves that gripper without feedback)."""
    joints = {motor: float(q) for motor, q in zip(BODY_MOTOR_INDICES, POSE[:23], strict=True)}
    assert sdk.deliver("rt/lowstate", sdk.lowstate(joints, mode_machine=mode_machine))
    for topic, q in zip(DEX1_STATE, (left, right), strict=True):
        if q is not None:
            assert sdk.deliver(topic, sdk.motor_states(q))


def dex1_q(sdk):
    return [(sdk.published(topic)[-1].cmds[0].q, sdk.published(topic)[-1].cmds[0].kp) for topic in DEX1]


def assert_arm_message(cmd, pose, weight, *, mode_machine=5):
    assert cmd.mode_machine == mode_machine
    assert cmd.motor_cmd[29].q == pytest.approx(weight)
    for motor in range(35):
        m = cmd.motor_cmd[motor]
        if weight and motor in ARM_MOTORS:
            stream = BODY_MOTOR_INDICES.index(motor)
            assert (m.mode, m.kp, m.kd) == (1, DEFAULT_KP[motor], DEFAULT_KD[motor])
            assert m.q == pytest.approx(pose[stream])
        elif motor != 29:
            # The 12 leg motors, the absent waist/wrist slots and everything at weight 0 stay zero.
            assert (m.mode, m.q, m.kp, m.kd) == (0, 0.0, 0.0, 0.0), motor
    assert cmd.crc != 0
    assert cmd.crc == fake_unitree_sdk2py.messages.CRC().Crc(cmd)


def test_dds_backend_writes_weight_at_index_29_arms_only_and_crc(sdk):
    backend = backend_over(sdk)
    assert {p.name for p in sdk.publishers} == {ARM, *DEX1}
    assert all(p.initialized for p in sdk.publishers)
    feed(sdk, mode_machine=7)
    backend.write(POSE, 0.6)
    (cmd,) = sdk.published(ARM)
    assert_arm_message(cmd, POSE, 0.6, mode_machine=7)

    sdk.write_results[ARM] = False
    with pytest.raises(RuntimeError, match="arm_sdk"):
        backend.write(POSE, 0.6)
    assert len(sdk.published(ARM)) == 1

    # A gripper without feedback cancels its position torque.
    del sdk.write_results[ARM]
    backend_without_left = backend_over(sdk)  # its left Dex1 subscriber never hears a sample
    feed(sdk, left=None, right=2.7)
    backend_without_left.write(POSE, 0.6)
    left = [p for p in sdk.publishers if p.name == DEX1[0]][-1].messages[-1].cmds[0]
    assert (left.q, left.kp) == (0.0, 0.0)


def test_write_frozen_publishes_fixed_gripper_target(sdk):
    backend = backend_over(sdk)
    controller = ArmSdkDex1Controller(arm_sdk=backend)
    feed(sdk)
    controller.enable("arm_sdk", 0)
    controller.apply(POSE, 0)
    controller.tick(200 * MS)  # weight 0.4
    assert sdk.published(ARM)[-1].motor_cmd[29].q == pytest.approx(0.4)

    sampled = POSE.copy()
    sampled[12:23] += 0.1
    sampled[23:] = 0.5  # (1 - 0.5) * 5.4 = 2.7 rad
    controller.freeze(sampled)
    arm_before = len(sdk.published(ARM))
    for feedback, expected in ((2.7, 2.7), (2.3, 2.48), (1.8, 1.98)):
        feed(sdk, left=feedback, right=feedback)
        controller.tick(0)
        for q, kp in dex1_q(sdk):
            assert kp == 5.0
            assert q == pytest.approx(expected)  # from the measured value toward 2.7 rad...
            assert abs(q - feedback) <= STEP_RAD + 1e-6
            assert np.sign(q - feedback) == np.sign(2.7 - feedback)
            if feedback != 2.7:
                assert q != pytest.approx(feedback)  # ...never following the feedback
        assert_arm_message(sdk.published(ARM)[-1], sampled, 0.4)
    assert len(sdk.published(ARM)) == arm_before + 3

    # The existing hold path is unchanged: it still follows the measured opening.
    feed(sdk, left=1.8, right=1.8)
    backend.write(sampled, 0.4, hold_grippers=True)
    assert dex1_q(sdk) == [(pytest.approx(1.8), 5.0)] * 2
    assert_arm_message(sdk.published(ARM)[-1], sampled, 0.4)


@pytest.mark.parametrize("case", ["left_write_fails", "right_without_feedback", "zero_weight"])
def test_write_frozen_partial_and_no_feedback_paths(sdk, case):
    backend = backend_over(sdk)
    if case == "left_write_fails":
        feed(sdk, left=2.3, right=2.3)
        sdk.write_results[DEX1[0]] = False
        with pytest.raises(RuntimeError, match="Dex1"):
            backend.write_frozen(POSE, 0.6)
        assert_arm_message(sdk.published(ARM)[-1], POSE, 0.6)
        assert sdk.published(DEX1[0]) == []
        (right,) = sdk.published(DEX1[1])
        assert (right.cmds[0].q, right.cmds[0].kp) == (pytest.approx(2.48), 5.0)
    elif case == "right_without_feedback":
        feed(sdk, left=2.3, right=None)
        backend.write_frozen(POSE, 0.6)
        assert dex1_q(sdk) == [(pytest.approx(2.48), 5.0), (0.0, 0.0)]
    else:
        feed(sdk, left=2.3, right=2.3)
        backend.write_frozen(POSE, 0.0)
        (cmd,) = sdk.published(ARM)
        assert_arm_message(cmd, POSE, 0.0)  # only the weight
        assert dex1_q(sdk) == [(pytest.approx(2.48), 5.0)] * 2  # the grippers still hold the target


def test_dds_backend_gripper_normalization(sdk):
    backend = backend_over(sdk)
    feed(sdk, left=0.0, right=OPEN_RAD)
    np.testing.assert_allclose(backend.read().joints[23:], [1.0, 0.0])  # 1.0 = closed
    feed(sdk, left=2.7, right=2.7)
    np.testing.assert_allclose(backend.read().joints[23:], [0.5, 0.5])

    pose = POSE.copy()
    pose[23:] = [1.0, 0.0]  # close left, open right
    trajectory = []
    for _ in range(20):
        backend.write(pose, 0.6)
        (lq, _), (rq, _) = dex1_q(sdk)
        trajectory.append((lq, rq))
        feed(sdk, left=lq, right=rq)  # the gripper reaches each command
    previous = (2.7, 2.7)
    for lq, rq in trajectory:
        assert previous[0] - STEP_RAD - 1e-6 <= lq <= previous[0]  # toward q = 0
        assert previous[1] <= rq <= previous[1] + STEP_RAD + 1e-6  # toward q = 5.4
        previous = (lq, rq)
    assert trajectory[0] == (pytest.approx(2.52), pytest.approx(2.88))
    assert trajectory[-1] == (pytest.approx(0.0), pytest.approx(OPEN_RAD))
