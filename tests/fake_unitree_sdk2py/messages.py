"""The IDL messages the driver uses, with the vendor field names and array sizes."""

from __future__ import annotations

import zlib
from dataclasses import astuple, dataclass, field


@dataclass
class _MotorCmd:
    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    reserve: list = field(default_factory=lambda: [0, 0, 0])


class GoMotorCmd_(_MotorCmd):  # noqa: N801
    __idl_typename__ = "unitree_go.msg.dds_.MotorCmd_"


class HgMotorCmd_(_MotorCmd):  # noqa: N801
    __idl_typename__ = "unitree_hg.msg.dds_.MotorCmd_"


@dataclass
class _MotorState:
    mode: int = 0
    q: float = 0.0
    dq: float = 0.0
    ddq: float = 0.0
    tau_est: float = 0.0


class GoMotorState_(_MotorState):  # noqa: N801
    __idl_typename__ = "unitree_go.msg.dds_.MotorState_"


class HgMotorState_(_MotorState):  # noqa: N801
    __idl_typename__ = "unitree_hg.msg.dds_.MotorState_"


@dataclass
class MotorCmds_:  # noqa: N801
    cmds: list = field(default_factory=list)
    __idl_typename__ = "unitree_go.msg.dds_.MotorCmds_"


@dataclass
class MotorStates_:  # noqa: N801
    states: list = field(default_factory=list)
    __idl_typename__ = "unitree_go.msg.dds_.MotorStates_"


@dataclass
class IMUState_:  # noqa: N801
    quaternion: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    gyroscope: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    accelerometer: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rpy: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 0


@dataclass
class LowCmd_:  # noqa: N801
    mode_pr: int = 0
    mode_machine: int = 0
    motor_cmd: list = field(default_factory=lambda: [HgMotorCmd_() for _ in range(35)])
    reserve: list = field(default_factory=lambda: [0, 0, 0, 0])
    crc: int = 0
    __idl_typename__ = "unitree_hg.msg.dds_.LowCmd_"


@dataclass
class LowState_:  # noqa: N801
    mode_pr: int = 0
    mode_machine: int = 0
    tick: int = 0
    imu_state: IMUState_ = field(default_factory=IMUState_)
    motor_state: list = field(default_factory=lambda: [HgMotorState_() for _ in range(35)])
    crc: int = 0
    __idl_typename__ = "unitree_hg.msg.dds_.LowState_"


def unitree_go_msg_dds__MotorCmd_():  # noqa: N802
    return GoMotorCmd_()


def unitree_go_msg_dds__MotorState_():  # noqa: N802
    return GoMotorState_()


def unitree_hg_msg_dds__LowCmd_():  # noqa: N802
    return LowCmd_()


def unitree_hg_msg_dds__LowState_():  # noqa: N802
    return LowState_()


class CRC:
    """A deterministic stand-in: CRC-32 over every field except ``crc`` itself."""

    def Crc(self, msg) -> int:  # noqa: N802
        fields = (msg.mode_pr, msg.mode_machine, [astuple(m) for m in msg.motor_cmd], msg.reserve)
        return zlib.crc32(repr(fields).encode())
