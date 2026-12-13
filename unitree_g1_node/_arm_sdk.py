"""G1 stream backends. Arm overlay and simulation lowcmd are separate paths."""


from dataclasses import dataclass

import numpy as np

from ._lowcmd import DEFAULT_KD, DEFAULT_KP, STAND_READY_POSE
from .g1_23dof_dex1 import BODY_MOTOR_INDICES

_WEIGHT_RAMP_NS = 500_000_000
_RELEASE_RAMP_TICKS = 25  # 0.5 seconds at the node's 50 Hz actuator cadence.
_RELEASE_ZERO_TICKS = 3


@dataclass(frozen=True)
class StreamingState:
    joints: np.ndarray
    imu: tuple[float, ...]
    capture_monotonic_ns: int
    capture_utc_ns: int


class ArmSdkDex1Controller:
    """Keep publishing the last accepted setpoint until stopped or superseded."""

    def __init__(self, *, arm_sdk=None, lowcmd_sim=None):
        self._backends = {"arm_sdk": arm_sdk, "lowcmd_sim": lowcmd_sim}
        self._backend = None
        self._command = None
        self._started_ns = 0
        self._weight = 0.0
        self._release_start_weight = 0.0
        self._release_tick = None
        self._zero_writes = 0

    def enable(self, mode, now_ns):
        if self.releasing:
            raise RuntimeError("wait for the arm overlay to finish releasing")
        backend = self._backends[mode]
        state = None if backend is None else backend.read()
        if state is None:
            raise RuntimeError(f"{mode} needs live joint and gripper feedback")
        if self._backend is not backend:
            self._backend = backend
            self._command = None
            self._started_ns = now_ns

    def telemetry(self):
        backend = self._backend or self._backends["arm_sdk"] or self._backends["lowcmd_sim"]
        return None if backend is None else backend.read()

    def apply(self, command, now_ns):
        if self._command is None:
            self._started_ns = now_ns
        self._command = command.copy()
        self.tick(now_ns)

    @property
    def holding(self):
        return self._command is not None

    @property
    def releasing(self):
        return self._release_tick is not None

    def guard_reference(self, measured):
        return self._command if self.holding else measured

    def tick(self, now_ns):
        if not self.holding:
            return
        if self.releasing:
            self._tick_release()
            return
        weight = (
            min(1.0, max(0.01, (now_ns - self._started_ns) / _WEIGHT_RAMP_NS))
            if self._backend.ramp_weight else 1.0
        )
        self._backend.write(self._command, weight)
        self._weight = weight

    def _tick_release(self):
        self._release_tick = min(_RELEASE_RAMP_TICKS, self._release_tick + 1)
        remaining = _RELEASE_RAMP_TICKS - self._release_tick
        weight = self._release_start_weight * remaining / _RELEASE_RAMP_TICKS
        self._backend.write(self._command, weight, hold_grippers=True)
        if remaining == 0:
            self._zero_writes += 1
            if self._zero_writes >= _RELEASE_ZERO_TICKS:
                self._clear_command()

    def hold_during_dropout(self, now_ns):
        if self.holding and self._backend.ramp_weight:
            # Preserve the current arm blend and pause the ramp-in clock.
            self._started_ns = now_ns - int(self._weight * _WEIGHT_RAMP_NS)
            self._backend.write(self._command, self._weight, hold_grippers=True)

    def disable(self):
        """Release the arm overlay. The simulated lowcmd path continues holding."""
        if self._backend is not None and self._backend.ramp_weight:
            self.stop()

    def _clear_command(self):
        self._backend = None
        self._command = None
        self._release_tick = None
        self._weight = 0.0
        self._zero_writes = 0

    def stop(self, *, immediate=False):
        if not immediate and self.holding and self._backend.ramp_weight:
            if not self.releasing:
                self._release_start_weight = self._weight
                self._release_tick = 0
            return
        backend, command = self._backend, self._command
        self._clear_command()
        if backend is not None and command is not None:
            backend.write(command, 0.0)


def _read_state(lowstate, grippers, capture_monotonic_ns, capture_utc_ns):
    if lowstate is None or grippers is None:
        return None
    motors = lowstate.motor_state
    joints = np.array(
        [motors[i].q for i in BODY_MOTOR_INDICES] + list(grippers), dtype=np.float32,
    )
    if not np.isfinite(joints).all():
        return None
    imu = lowstate.imu_state
    readings = (*imu.quaternion, *imu.gyroscope, *imu.accelerometer)
    return StreamingState(joints, readings, capture_monotonic_ns, capture_utc_ns)


class LowCmdSimBackend:
    """25 stream values over a 29-slot command and two simulated grippers."""

    ramp_weight = False

    def __init__(self, sim):
        self._sim = sim

    def read(self):
        state = self._sim.lowstate_sub.latest()
        if state is None:
            return None
        return _read_state(
            state, self._sim.dex1_position(), state.capture_monotonic_ns, state.capture_utc_ns,
        )

    def write(self, pose, weight):
        from ._offline_sdk import FakeLowCmd

        cmd = FakeLowCmd()
        if weight:
            for stream_index, motor_index in enumerate(BODY_MOTOR_INDICES):
                target = STAND_READY_POSE[motor_index] if stream_index < 12 else pose[stream_index]
                _set_motor(cmd.motor_cmd[motor_index], motor_index, target)
            self._sim.set_dex1_target(pose[23:])
        else:
            self._sim.set_dex1_target(self._sim.dex1_position())
        self._sim.lowcmd_publisher.Write(cmd)


def _set_motor(motor, motor_index, target):
    motor.mode = 1
    motor.q = float(target)
    motor.kp = DEFAULT_KP[motor_index]
    motor.kd = DEFAULT_KD[motor_index]


class DdsArmSdkBackend:
    """Unitree's arm overlay and standalone left/right Dex1-1 V1 channels."""

    ramp_weight = True
    _DEX1_OPEN_RAD = 5.4
    _DEX1_STEP_RAD = 0.18
    _WEIGHT_INDEX = 29

    def __init__(self, lowstate_sub):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import (
            unitree_go_msg_dds__MotorCmd_,
            unitree_hg_msg_dds__LowCmd_,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        from ._lowstate_sub import LowStateSubscriber

        self._body = lowstate_sub
        self._make_arm_cmd = unitree_hg_msg_dds__LowCmd_
        self._crc = CRC()
        self._arm = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._arm.Init()
        self._grippers = []
        for side in ("left", "right"):
            pub = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_)
            pub.Init()
            sub = LowStateSubscriber()
            sub.attach(ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_))
            msg = MotorCmds_(cmds=[unitree_go_msg_dds__MotorCmd_()])
            msg.cmds[0].kp = 5.0
            msg.cmds[0].kd = 0.05
            self._grippers.append((pub, sub, msg))

    @staticmethod
    def _gripper_position(sub):
        message = sub.latest(max_age_ns=100_000_000)
        if message is None or not message.states or not np.isfinite(message.states[0].q):
            return None
        return message.states[0].q

    def read(self):
        positions = [self._gripper_position(sub) for _, sub, _ in self._grippers]
        if any(position is None for position in positions):
            return None
        grippers = np.clip(1.0 - np.array(positions) / self._DEX1_OPEN_RAD, 0.0, 1.0)
        body = self._body.latest_sample(max_age_ns=100_000_000)
        if body is None:
            return None
        state, monotonic_ns, utc_ns = body
        return _read_state(state, grippers, monotonic_ns, utc_ns)

    def write(self, pose, weight, *, hold_grippers=False):
        if weight and not hold_grippers:
            self._write_arm(pose, weight)
            self._write_grippers(pose[23:])
        else:
            try:
                self._write_arm(pose, weight)
            finally:
                self._write_grippers(None)

    def _write_arm(self, pose, weight):
        cmd = self._make_arm_cmd()
        body = self._body.latest()
        cmd.mode_machine = int(body.mode_machine) if body is not None else 0
        cmd.motor_cmd[self._WEIGHT_INDEX].q = weight
        if weight:
            for index, target in zip(BODY_MOTOR_INDICES[12:], pose[12:23]):
                _set_motor(cmd.motor_cmd[index], index, target)
        cmd.crc = self._crc.Crc(cmd)
        if self._arm.Write(cmd) is False:
            raise RuntimeError("rt/arm_sdk publish failed")

    def _write_grippers(self, targets):
        error = None
        for index, (pub, sub, msg) in enumerate(self._grippers):
            measured = self._gripper_position(sub)
            motor = msg.cmds[0]
            motor.kp = 0.0 if measured is None else 5.0
            if measured is None:
                # With no position feedback, cancel position torque.
                motor.q = 0.0
            elif targets is None:
                # Replace any in-flight closing command with the measured pose.
                motor.q = float(measured)
            else:
                desired = (1.0 - float(targets[index])) * self._DEX1_OPEN_RAD
                step = np.clip(desired - measured, -self._DEX1_STEP_RAD, self._DEX1_STEP_RAD)
                motor.q = float(measured + step)
            try:
                if pub.Write(msg) is False:
                    raise RuntimeError("Dex1-1 command publish failed")
            except (RuntimeError, OSError) as exc:
                error = exc
        if error is not None:
            raise error
