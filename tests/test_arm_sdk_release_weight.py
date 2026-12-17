"""ArmSdkDex1Controller: the ramp-out weight fix, last_written, freeze/resume/abandon, write_frozen."""

from types import SimpleNamespace

import numpy as np
import pytest

from unitree_g1_node._arm_sdk import (
    _RELEASE_RAMP_TICKS,
    _RELEASE_ZERO_TICKS,
    ArmSdkDex1Controller,
    DdsArmSdkBackend,
    LowCmdSimBackend,
    StreamingState,
)
from unitree_g1_node._offline_sdk import FakeLowCmd
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES

MS = 1_000_000
TICK_NS = 20 * MS
COMMAND = np.zeros(25, dtype=np.float32)
COMMAND[[16, 21]] = 0.6
COMMAND[23:] = 0.5
MEASURED = COMMAND.copy()
MEASURED[[16, 21]] = 0.4
MEASURED[23:] = 0.25


class RecBackend:
    """Records only the writes that returned; failures are injected per attempt number."""

    ramp_weight = True

    def __init__(self, clock=None):
        self.clock = clock
        self.pose = np.zeros(25, dtype=np.float32)
        self.connected = True
        self.track = True
        self.ok_writes = []  # (kind, pose, weight)
        self.attempts = 0
        self.fail_attempts = set()
        self.fail_all = False

    def read(self):
        if not self.connected:
            return None
        stamp = 0 if self.clock is None else self.clock()
        return StreamingState(self.pose.copy(), (1, 0, 0, 0, 0, 0, 0, 0, 0, 9.81), stamp, stamp)

    @property
    def writes(self):
        return [(pose, weight) for _, pose, weight in self.ok_writes]

    def fail_next(self, n=1):
        self.fail_attempts.update(range(self.attempts + 1, self.attempts + 1 + n))

    def _attempt(self, kind, pose, weight):
        self.attempts += 1
        if self.fail_all or self.attempts in self.fail_attempts:
            raise RuntimeError("injected write failure")
        self.ok_writes.append((kind, np.array(pose, dtype=np.float32), float(weight)))

    def write(self, pose, weight, *, hold_grippers=False):
        self._attempt("write", pose, weight)
        if weight and self.track:
            self.pose = np.array(pose, dtype=np.float32)

    def write_frozen(self, pose, weight):
        self._attempt("frozen", pose, weight)


def _ramped(ticks=30):
    arm = RecBackend()
    controller = ArmSdkDex1Controller(arm_sdk=arm)
    controller.enable("arm_sdk", 0)
    controller.apply(COMMAND, TICK_NS)
    for k in range(2, ticks + 1):
        controller.tick(k * TICK_NS)
    return arm, controller


def test_vendor_release_dropout_keeps_ramp_weight():
    arm, controller = _ramped()
    assert arm.ok_writes[-1][2] == 1.0
    now = 40 * TICK_NS
    controller.stop(immediate=False)
    for _ in range(10):
        now += TICK_NS
        controller.tick(now)
    tenth = arm.ok_writes[-1][2]
    assert tenth == pytest.approx(15 / 25)
    now += TICK_NS
    controller.hold_during_dropout(now)
    assert arm.ok_writes[-1][2] == pytest.approx(tenth)  # not the pre-ramp-out 1.0
    controller.tick(now + TICK_NS)
    assert arm.ok_writes[-1][2] == pytest.approx(14 / 25)


def test_last_written_tracks_only_returned_writes():
    arm = RecBackend()
    controller = ArmSdkDex1Controller(arm_sdk=arm)
    assert controller.last_written is None
    controller.enable("arm_sdk", 0)
    controller.apply(COMMAND, TICK_NS)
    for k in range(2, 11):
        controller.tick(k * TICK_NS)
    pose, weight = controller.last_written
    np.testing.assert_array_equal(pose, COMMAND)
    assert weight == pytest.approx(arm.ok_writes[-1][2]) and weight == pytest.approx(0.36)
    arm.fail_next()
    with pytest.raises(RuntimeError):
        controller.tick(11 * TICK_NS)
    assert controller.last_written[1] == pytest.approx(0.36)
    controller.hold_during_dropout(12 * TICK_NS)
    assert controller.last_written[1] == pytest.approx(0.36)


@pytest.mark.parametrize("phase, weight", [("ramp_in", 0.36), ("ramp_out", 0.6), ("zero", 0.0)])
def test_freeze_writes_fixed_target_at_last_written_weight(phase, weight):
    arm, controller = _ramped(10 if phase == "ramp_in" else 30)
    now = 40 * TICK_NS
    if phase != "ramp_in":
        controller.stop(immediate=False)
        for _ in range(10 if phase == "ramp_out" else _RELEASE_RAMP_TICKS + 1):
            now += TICK_NS
            controller.tick(now)
    assert controller.last_written[1] == pytest.approx(weight)
    writes = len(arm.ok_writes)
    controller.freeze(MEASURED)
    assert controller.frozen and not controller.releasing
    assert len(arm.ok_writes) == writes  # freeze itself does not write
    for _ in range(40):
        now += TICK_NS
        controller.tick(now)
    controller.hold_during_dropout(now + TICK_NS)
    frozen = arm.ok_writes[writes:]
    assert len(frozen) == 41
    for kind, pose, w in frozen:
        assert kind == "frozen" and w == pytest.approx(weight)
        np.testing.assert_array_equal(pose, MEASURED)
    assert controller.guard_reference(COMMAND) is not None
    np.testing.assert_array_equal(controller.guard_reference(COMMAND), MEASURED)


def test_freeze_before_any_write_uses_zero_weight_and_selects_backend():
    arm = RecBackend()
    controller = ArmSdkDex1Controller(arm_sdk=arm)
    controller.freeze(MEASURED)
    controller.tick(0)
    [(kind, pose, weight)] = arm.ok_writes
    assert (kind, weight) == ("frozen", 0.0)
    np.testing.assert_array_equal(pose, MEASURED)


def test_resume_continues_ramp_from_frozen_weight():
    arm, controller = _ramped(16)
    frozen_weight = arm.ok_writes[-1][2]
    assert frozen_weight == pytest.approx(0.6)
    controller.freeze(MEASURED)
    for k in range(5):
        controller.tick((100 + k) * TICK_NS)
    ramp_now = 17 * TICK_NS  # the caller's ramp clock did not advance while frozen
    controller.resume(COMMAND, ramp_now)
    assert not controller.frozen
    controller.tick(ramp_now)
    controller.tick(ramp_now + TICK_NS)
    (_, pose0, w0), (_, _, w1) = arm.ok_writes[-2:]
    np.testing.assert_array_equal(pose0, COMMAND)
    assert w0 == pytest.approx(frozen_weight) and w1 == pytest.approx(frozen_weight + 0.04)


def test_abandon_writes_nothing_and_freeze_reselects_backend():
    arm, controller = _ramped(16)
    controller.freeze(MEASURED)
    controller.tick(0)
    writes = len(arm.ok_writes)
    controller.abandon()
    assert not controller.frozen and not controller.holding and not controller.releasing
    for k in range(10):
        controller.tick(k * TICK_NS)
        controller.hold_during_dropout(k * TICK_NS)
    assert len(arm.ok_writes) == writes
    assert controller.last_written[1] == pytest.approx(0.6)  # kept for the re-confirmation weight
    controller.freeze(COMMAND)
    controller.tick(0)
    assert arm.ok_writes[-1][0] == "frozen" and arm.ok_writes[-1][2] == pytest.approx(0.6)


def test_stop_while_frozen_ramps_out_from_frozen_weight():
    arm, controller = _ramped(16)
    controller.freeze(MEASURED)
    controller.tick(0)
    controller.stop(immediate=False)
    assert not controller.frozen and controller.releasing
    for k in range(_RELEASE_RAMP_TICKS + _RELEASE_ZERO_TICKS):
        controller.tick(k * TICK_NS)
    # The 25th ramp-out tick is the first of the zero-weight writes.
    weights = [w for _, _, w in arm.ok_writes[-(_RELEASE_RAMP_TICKS + _RELEASE_ZERO_TICKS - 1):]]
    assert weights[0] == pytest.approx(0.6 * 24 / 25) and weights[-3:] == [0.0] * 3
    assert arm.ok_writes[-len(weights) - 1][0] == "frozen"
    assert not controller.holding and not controller.releasing


# -- write_frozen on the DDS and simulated backends ------------------------------


def _dds_backend(*, arm_accepts=True, measured=(4.5, 2.3), grippers_accept=(True, True)):
    backend = object.__new__(DdsArmSdkBackend)
    arm_cmds = []
    backend._make_arm_cmd = lambda: FakeLowCmd(motor_cmd=FakeLowCmd().motor_cmd + [SimpleNamespace(q=0.0)])
    backend._body = SimpleNamespace(latest=lambda: SimpleNamespace(mode_machine=1))
    backend._crc = SimpleNamespace(Crc=lambda cmd: 0)

    def arm_write(cmd):
        arm_cmds.append(cmd)
        return arm_accepts

    backend._arm = SimpleNamespace(Write=arm_write)
    backend._grippers = []
    gripper_writes = [[], []]
    for position, writes, accepts in zip(measured, gripper_writes, grippers_accept, strict=True):
        state = None if position is None else SimpleNamespace(states=[SimpleNamespace(q=position)])

        def gripper_write(msg, writes=writes, accepts=accepts):
            writes.append((msg.cmds[0].q, msg.cmds[0].kp))
            return accepts

        pub = SimpleNamespace(Write=gripper_write)
        sub = SimpleNamespace(latest=lambda state=state, **kwargs: state)
        msg = SimpleNamespace(cmds=[SimpleNamespace(q=0.0, kp=5.0)])
        backend._grippers.append((pub, sub, msg))
    return backend, arm_cmds, gripper_writes


def test_dds_write_frozen_holds_arm_and_steps_grippers_to_fixed_target():
    backend, arm_cmds, grippers = _dds_backend()
    pose = MEASURED.copy()
    pose[23:] = [1.0, 0.0]  # closed (0 rad) and open (5.4 rad)
    backend.write_frozen(pose, 0.6)
    backend.write_frozen(pose, 0.6)
    for cmd in arm_cmds:
        assert cmd.motor_cmd[29].q == pytest.approx(0.6)
        for index, target in zip(BODY_MOTOR_INDICES[12:], pose[12:23], strict=True):
            assert cmd.motor_cmd[index].q == pytest.approx(target)
    # The measured value does not move in the fake: each tick steps at most 0.18 rad from it.
    assert grippers[0] == [(pytest.approx(4.32), 5.0)] * 2
    assert grippers[1] == [(pytest.approx(2.48), 5.0)] * 2


def test_dds_write_frozen_zero_weight_writes_only_the_weight():
    backend, arm_cmds, grippers = _dds_backend()
    backend.write_frozen(MEASURED, 0.0)
    cmd = arm_cmds[0]
    assert cmd.motor_cmd[29].q == 0.0
    assert all(cmd.motor_cmd[i].q == 0.0 and cmd.motor_cmd[i].kp == 0.0 for i in BODY_MOTOR_INDICES[12:])
    desired = (1.0 - 0.25) * 5.4
    assert grippers[0][0][0] == pytest.approx(4.5 + np.clip(desired - 4.5, -0.18, 0.18))


def test_dds_write_frozen_without_gripper_feedback_cancels_torque():
    backend, _, grippers = _dds_backend(measured=(None, 2.3))
    backend.write_frozen(MEASURED, 0.6)
    assert grippers[0] == [(0.0, 0.0)]
    assert grippers[1][0][1] == 5.0


def test_dds_write_frozen_arm_failure_still_writes_grippers_then_raises():
    backend, _, grippers = _dds_backend(arm_accepts=False)
    with pytest.raises(RuntimeError, match="arm_sdk"):
        backend.write_frozen(MEASURED, 0.6)
    assert len(grippers[0]) == len(grippers[1]) == 1


def test_dds_write_frozen_one_gripper_failure_raises_after_both_written():
    backend, arm_cmds, grippers = _dds_backend(grippers_accept=(False, True))
    with pytest.raises(RuntimeError, match="Dex1"):
        backend.write_frozen(MEASURED, 0.6)
    assert len(arm_cmds) == 1 and len(grippers[0]) == len(grippers[1]) == 1


def test_lowcmd_sim_write_frozen_targets_fixed_grippers():
    published, targets = [], []
    sim = SimpleNamespace(
        lowcmd_publisher=SimpleNamespace(Write=published.append),
        set_dex1_target=lambda value: targets.append(list(value)),
        dex1_position=lambda: [0.9, 0.9],
    )
    backend = LowCmdSimBackend(sim)
    backend.write_frozen(MEASURED, 1.0)
    backend.write_frozen(MEASURED, 0.0)
    assert targets == [[pytest.approx(0.25)] * 2] * 2
    arm_motor = BODY_MOTOR_INDICES[16]
    assert published[0].motor_cmd[arm_motor].q == pytest.approx(MEASURED[16])
    assert published[1].motor_cmd[arm_motor].kp == 0.0
