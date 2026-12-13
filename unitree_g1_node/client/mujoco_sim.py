"""MuJoCo 23-DOF and 29-DOF physics backend for Unitree G1 (official unitreerobotics/unitree_mujoco MJCF).

Exposes drop-in adapters matching UnitreeG1Node's injected dependencies:
  - ``sim.loco_client``        (high-level LocoClient methods: Start, Damp, StandUp, Sit, Move, WaveHand, ShakeHand, ...)
  - ``sim.motion_switcher``    (CheckMode, SelectMode, ReleaseMode, SetSilent)
  - ``sim.lowstate_sub``       (latest() returning live 29-DOF MuJoCo joint + IMU + base pose state)
  - ``sim.lowcmd_publisher``   (Write(low_cmd) driving real 29-DOF PD+FF torques from LowCmdController)

Activated in ``unitree_g1_node.node.main()`` when ``UNITREE_G1_MUJOCO_SIM=1`` and
``G1_MUJOCO_SCENE`` points to an official G1 scene XML.

Mode-C safety: does not import ``dora`` or ``unitree_sdk2py``; ``mujoco`` is lazy-imported inside ``__init__``.
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

from unitree_g1_node._lowcmd import DEFAULT_KD, DEFAULT_KP, G1JointIndex, G1_NUM_MOTOR, STAND_READY_POSE
from unitree_g1_node.client.types import G1FsmId
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES, JOINT_NAMES_25


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


@dataclass
class _SimImuState:
    accelerometer: List[float] = field(default_factory=lambda: [0.0, 0.0, 9.81])
    gyroscope: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quaternion: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 30


@dataclass
class _SimMotorState:
    q: float = 0.0
    dq: float = 0.0
    tau_est: float = 0.0
    temperature: int = 32
    mode: int = 1
    lost: bool = False


@dataclass
class _SimLowState:
    mode_machine: int = 1
    tick: int = 0
    capture_monotonic_ns: int = 0
    capture_utc_ns: int = 0
    imu_state: _SimImuState = field(default_factory=_SimImuState)
    motor_state: List[_SimMotorState] = field(
        default_factory=lambda: [_SimMotorState() for _ in range(G1_NUM_MOTOR)]
    )
    bms_state: dict[str, Any] = field(default_factory=dict)


class _SimLocoClient:
    def __init__(self, sim: "MujocoG1Sim") -> None:
        self._sim = sim

    def Start(self) -> None:
        self._sim._set_fsm(G1FsmId.NORMAL.value)

    def Damp(self) -> None:
        self._sim._engage_damp()

    def StandUp(self) -> None:
        self._sim._set_fsm(G1FsmId.STAND_UP.value)

    def Sit(self) -> None:
        self._sim._set_fsm(G1FsmId.SIT.value)

    def StopMove(self) -> None:
        self._sim._set_velocity(0.0, 0.0, 0.0)

    def Move(self, vx: float, vy: float, vyaw: float, continous_move: bool = True) -> None:
        del continous_move
        self._sim._set_velocity(vx, vy, vyaw)

    def SetStandHeight(self, height: float) -> None:
        self._sim._set_stand_height(height)

    def SetBalanceMode(self, mode: int) -> None:
        self._sim._set_balance_mode(int(mode))

    def WaveHand(self, turn_flag: bool = False) -> None:
        self._sim._start_gesture("wave", bool(turn_flag))

    def ShakeHand(self, stage: int = 0) -> None:
        self._sim._start_gesture("shake", int(stage) == 0)

    def GetFsmId(self) -> int:
        return self._sim._get_fsm_id()

    def GetFsmMode(self) -> int:
        return self._sim._get_fsm_mode()

    def GetBalanceMode(self) -> int:
        return self._sim._get_balance_mode()

    def SetFsmId(self, fsm_id: int) -> None:
        fid = int(fsm_id)
        if fid == G1FsmId.DAMP.value:
            self._sim._engage_damp()
        else:
            self._sim._set_fsm(fid)


class _SimMotionSwitcher:
    def __init__(self, sim: "MujocoG1Sim") -> None:
        self._sim = sim

    def CheckMode(self) -> str:
        with self._sim._lock:
            return self._sim._motion_mode

    def SelectMode(self, name: str) -> int:
        with self._sim._lock:
            self._sim._motion_mode = str(name)
        return 0

    def ReleaseMode(self) -> int:
        with self._sim._lock:
            self._sim._motion_mode = ""
        return 0

    def SetSilent(self, silent: bool) -> int:
        with self._sim._lock:
            self._sim._silent = bool(silent)
        return 0


class _SimLowStateSub:
    def __init__(self, sim: "MujocoG1Sim") -> None:
        self._sim = sim
        self._callback: Optional[Callable[[Any], None]] = None

    def Init(self, callback: Optional[Callable[[Any], None]] = None, queue_size: int = 10) -> None:
        del queue_size
        self._callback = callback

    def latest(self) -> Optional[_SimLowState]:
        return self._sim._latest_lowstate()


class _SimLowCmdPublisher:
    def __init__(self, sim: "MujocoG1Sim") -> None:
        self._sim = sim

    def Init(self) -> None:
        pass

    def Write(self, low_cmd: Any) -> int:
        self._sim._apply_lowcmd(low_cmd)
        return 0


class MujocoG1Sim(AbstractContextManager):
    """In-process MuJoCo 23-DOF or 29-DOF physics simulator for Unitree G1."""

    def __init__(
        self,
        scene_path: str | Path,
        *,
        viewer: bool = False,
        realtime: bool = True,
    ) -> None:
        raw = str(scene_path).strip() if scene_path is not None else ""
        if not raw:
            raise ValueError("G1_MUJOCO_SCENE must be set to a valid MuJoCo scene path")
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"MuJoCo G1 scene file not found: {path}")

        import mujoco  # noqa: PLC0415

        self._mj = mujoco
        self._scene_path = path
        self._realtime = bool(realtime)
        self._use_viewer = bool(viewer)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)

        self._has_free_root = (
            self.model.njnt > 0 and self.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
        )
        # Initialize into stable STAND_READY_POSE so feet & knees start cleanly bent
        self._base_x = 0.0
        self._base_y = 0.0
        self._base_z = 0.74
        self._stand_z_offset = 0.0
        self._base_yaw = 0.0
        if self._has_free_root:
            self.data.qpos[0:7] = [0.0, 0.0, self._base_z, 1.0, 0.0, 0.0, 0.0]

        # Track both the MuJoCo actuator ID and its padded DDS motor slot.
        motor_slots = dict(zip(JOINT_NAMES_25[:23], BODY_MOTOR_INDICES))
        self._actuators: list[tuple[int, int, int, int, float, float, float, float]] = []
        for aid in range(min(self.model.nu, G1_NUM_MOTOR)):
            jid = int(self.model.actuator_trnid[aid][0])
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            slot = motor_slots.get(name.removesuffix("_joint"), aid)
            qadr = int(self.model.jnt_qposadr[jid])
            dadr = int(self.model.jnt_dofadr[jid])
            lo, hi = float(self.model.actuator_ctrlrange[aid][0]), float(self.model.actuator_ctrlrange[aid][1])
            if lo == 0.0 and hi == 0.0:
                lo, hi = -88.0, 88.0
            self._actuators.append((aid, slot, qadr, dadr, DEFAULT_KP[slot], DEFAULT_KD[slot], lo, hi))
            if self._has_free_root:
                self.data.qpos[qadr] = STAND_READY_POSE[slot]
        mujoco.mj_forward(self.model, self.data)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._closed = False
        self._viewer = None

        self._fsm_id: int = G1FsmId.STAND_UP.value
        self._fsm_mode: int = 0
        self._balance_mode: int = 0
        self._motion_mode: str = ""
        self._silent: bool = False
        self._cmd_vel: dict[str, float] = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        self._gait_phase: float = 0.0
        self._gesture: Optional[str] = None
        self._gesture_phase: float = 0.0
        self._gesture_until: float = 0.0
        self._step_count: int = 0
        self._battery_soc: float = 95.0

        # Active LowCmd override (populated when LowCmdController publishes enabled motors)
        self._lowcmd_active: bool = False
        self._lowcmd_targets: list[tuple[int, float, float, float, float, float]] = [
            (0, 0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(G1_NUM_MOTOR)
        ]
        self._latest_state: Optional[_SimLowState] = None
        self._dex1_target = [0.0, 0.0]
        self._dex1_position = [0.0, 0.0]

        self.loco_client = _SimLocoClient(self)
        self.motion_switcher = _SimMotionSwitcher(self)
        self.lowstate_sub = _SimLowStateSub(self)
        self.lowcmd_publisher = _SimLowCmdPublisher(self)

        with self._lock:
            self._refresh_lowstate_locked()

        if self._use_viewer:
            import mujoco.viewer  # noqa: PLC0415
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._thread = threading.Thread(
            target=self._sim_loop, name="unitree-g1-mujoco-sim", daemon=True
        )
        self._thread.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def set_dex1_target(self, positions) -> None:
        with self._lock:
            self._dex1_target = [max(0.0, min(1.0, _finite(q, "Dex1 position"))) for q in positions]

    def dex1_position(self) -> tuple[float, float]:
        with self._lock:
            return tuple(self._dex1_position)

    # ---- high-level & low-level control setters ----

    def _engage_damp(self) -> None:
        with self._lock:
            self._fsm_id = G1FsmId.DAMP.value
            self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            self._gesture = None
            self._lowcmd_active = False

    def _set_fsm(self, fsm_id: int) -> None:
        with self._lock:
            self._fsm_id = int(fsm_id)
            self._lowcmd_active = False
            if self._fsm_id not in (G1FsmId.NORMAL.value, G1FsmId.STAND_UP.value):
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
                self._gesture = None

    def _set_velocity(self, vx: float, vy: float, vyaw: float) -> None:
        try:
            fvx = _finite(vx, "vx")
            fvy = _finite(vy, "vy")
            fvyaw = _finite(vyaw, "vyaw")
        except (TypeError, ValueError):
            with self._lock:
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            return
        with self._lock:
            if self._fsm_id in (0, G1FsmId.DAMP.value, G1FsmId.SIT.value):
                self._cmd_vel = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
                return
            self._lowcmd_active = False
            self._cmd_vel = {"vx": fvx, "vy": fvy, "vyaw": fvyaw}

    def _set_stand_height(self, height: float) -> None:
        h = _finite(height, "height")
        with self._lock:
            self._stand_z_offset = max(-0.12, min(0.05, h))

    def _set_balance_mode(self, mode: int) -> None:
        with self._lock:
            self._balance_mode = int(mode)

    def _start_gesture(self, kind: str, active: bool) -> None:
        with self._lock:
            if self._fsm_id in (0, G1FsmId.DAMP.value):
                return
            self._lowcmd_active = False
            if kind == "shake" and not active:
                self._gesture = None
            else:
                self._gesture = kind
                self._gesture_phase = 0.0
                self._gesture_until = time.monotonic() + 3.0

    def _get_fsm_id(self) -> int:
        with self._lock:
            return self._fsm_id

    def _get_fsm_mode(self) -> int:
        with self._lock:
            return self._fsm_mode

    def _get_balance_mode(self) -> int:
        with self._lock:
            return self._balance_mode

    def _apply_lowcmd(self, low_cmd: Any) -> None:
        cmds = getattr(low_cmd, "motor_cmd", [])
        parsed: list[tuple[int, float, float, float, float, float]] = []
        any_enabled = False
        for i in range(G1_NUM_MOTOR):
            if i < len(cmds):
                mc = cmds[i]
                mode = int(getattr(mc, "mode", 0))
                try:
                    q = _finite(getattr(mc, "q", 0.0), "q")
                    dq = _finite(getattr(mc, "dq", 0.0), "dq")
                    kp = _finite(getattr(mc, "kp", 0.0), "kp")
                    kd = _finite(getattr(mc, "kd", 0.0), "kd")
                    tau = _finite(getattr(mc, "tau", 0.0), "tau")
                except (TypeError, ValueError):
                    return
                if mode != 0:
                    any_enabled = True
                parsed.append((mode, q, dq, kp, kd, tau))
            else:
                parsed.append((0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with self._lock:
            if self._fsm_id == G1FsmId.DAMP.value and any_enabled:
                # Transition out of DAMP only if lowcmd explicitly enabled motors
                self._fsm_id = G1FsmId.STAND_UP.value
            self._lowcmd_targets = parsed
            self._lowcmd_active = any_enabled

    # ---- physics loop ----

    def _sim_loop(self) -> None:
        dt = float(self.model.opt.timestep)
        substeps = max(1, int(round(0.006 / dt)))  # ~6 ms control batch
        tick_wall = substeps * dt
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                self._step_batch_locked(substeps, dt)
                self._refresh_lowstate_locked()
                if self._viewer is not None and self._viewer.is_running():
                    self._viewer.sync()
            if self._realtime:
                rem = tick_wall - (time.monotonic() - t0)
                if rem > 0:
                    self._stop_evt.wait(rem)
            else:
                self._stop_evt.wait(0.001)

    def _step_batch_locked(self, substeps: int, dt: float) -> None:
        batch_dt = substeps * dt
        lowcmd_active = self._lowcmd_active
        fsm = self._fsm_id
        vx, vy, vyaw = self._cmd_vel["vx"], self._cmd_vel["vy"], self._cmd_vel["vyaw"]

        # Build high-level target pose when lowcmd is NOT active
        q_targets = list(STAND_READY_POSE)
        z_target = 0.74 + self._stand_z_offset
        if not lowcmd_active:
            if fsm == G1FsmId.SIT.value:
                z_target = 0.54
                q_targets[G1JointIndex.LeftHipPitch] = -0.65
                q_targets[G1JointIndex.LeftKnee] = 1.35
                q_targets[G1JointIndex.LeftAnklePitch] = -0.70
                q_targets[G1JointIndex.RightHipPitch] = -0.65
                q_targets[G1JointIndex.RightKnee] = 1.35
                q_targets[G1JointIndex.RightAnklePitch] = -0.70
            elif fsm in (G1FsmId.NORMAL.value, G1FsmId.STAND_UP.value):
                speed = math.hypot(vx, vy) + abs(vyaw)
                if speed > 1e-4:
                    cy, sy = math.cos(self._base_yaw), math.sin(self._base_yaw)
                    self._base_x += (cy * vx - sy * vy) * batch_dt
                    self._base_y += (sy * vx + cy * vy) * batch_dt
                    self._base_yaw += vyaw * batch_dt
                    self._gait_phase += batch_dt * (4.5 + 3.0 * min(speed, 1.5))
                    amp = min(0.32, 0.28 * speed)
                    s = math.sin(self._gait_phase)
                    q_targets[G1JointIndex.LeftHipPitch] = -0.2 + amp * s
                    q_targets[G1JointIndex.RightHipPitch] = -0.2 - amp * s
                    q_targets[G1JointIndex.LeftKnee] = 0.5 + max(0.0, amp * 1.1 * (-s))
                    q_targets[G1JointIndex.RightKnee] = 0.5 + max(0.0, amp * 1.1 * s)
                    q_targets[G1JointIndex.LeftAnklePitch] = -0.3 - 0.3 * amp * s
                    q_targets[G1JointIndex.RightAnklePitch] = -0.3 + 0.3 * amp * s

                if self._gesture is not None:
                    if time.monotonic() > self._gesture_until:
                        self._gesture = None
                    elif self._gesture == "wave":
                        self._gesture_phase += batch_dt * 6.0
                        q_targets[G1JointIndex.RightShoulderPitch] = -1.25
                        q_targets[G1JointIndex.RightShoulderRoll] = -0.55 - 0.35 * math.sin(self._gesture_phase)
                        q_targets[G1JointIndex.RightElbow] = 0.95 + 0.25 * math.cos(self._gesture_phase)
                    elif self._gesture == "shake":
                        self._gesture_phase += batch_dt * 5.0
                        q_targets[G1JointIndex.RightShoulderPitch] = -0.85
                        q_targets[G1JointIndex.RightElbow] = 0.75 + 0.2 * math.sin(self._gesture_phase)

        self._base_z = z_target

        for _ in range(substeps):
            if lowcmd_active:
                for aid, slot, qadr, dadr, _kp, _kd, lo, hi in self._actuators:
                    mode, q_des, dq_des, kp, kd, tau_ff = self._lowcmd_targets[slot]
                    if mode == 0:
                        self.data.ctrl[aid] = 0.0
                    else:
                        q_cur = float(self.data.qpos[qadr])
                        qd_cur = float(self.data.qvel[dadr])
                        tau = tau_ff + kp * (q_des - q_cur) + kd * (dq_des - qd_cur)
                        self.data.ctrl[aid] = max(lo, min(hi, tau))
            elif fsm == 0:
                self.data.ctrl[:] = 0.0
            elif fsm == G1FsmId.DAMP.value:
                for aid, _slot, _qadr, dadr, _kp, kd, lo, hi in self._actuators:
                    tau = -(kd * 4.0) * float(self.data.qvel[dadr])
                    self.data.ctrl[aid] = max(lo, min(hi, tau))
            else:
                for aid, slot, qadr, dadr, kp, kd, lo, hi in self._actuators:
                    q_cur = float(self.data.qpos[qadr])
                    qd_cur = float(self.data.qvel[dadr])
                    tau = kp * (q_targets[slot] - q_cur) - kd * qd_cur
                    self.data.ctrl[aid] = max(lo, min(hi, tau))

            if self._has_free_root:
                self._pin_root_locked()
            self._mj.mj_step(self.model, self.data)
            if self._has_free_root:
                self._pin_root_locked()
            self._step_count += 1

        max_gripper_step = 2.0 * batch_dt
        for i, target in enumerate(self._dex1_target):
            delta = target - self._dex1_position[i]
            self._dex1_position[i] += max(-max_gripper_step, min(max_gripper_step, delta))

        self._battery_soc = max(5.0, round(self._battery_soc - 0.00005, 4))

    def _pin_root_locked(self) -> None:
        half = 0.5 * self._base_yaw
        self.data.qpos[0] = self._base_x
        self.data.qpos[1] = self._base_y
        self.data.qpos[2] = self._base_z
        self.data.qpos[3] = math.cos(half)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(half)
        self.data.qvel[0:6] = 0.0

    def _refresh_lowstate_locked(self) -> None:
        half = 0.5 * self._base_yaw
        motors = [_SimMotorState(mode=0) for _ in range(G1_NUM_MOTOR)]
        for aid, slot, qadr, dadr, _kp, _kd, _lo, _hi in self._actuators:
            motors[slot] = _SimMotorState(
                q=round(float(self.data.qpos[qadr]), 5),
                dq=round(float(self.data.qvel[dadr]), 5),
                tau_est=round(float(self.data.ctrl[aid]), 4),
                temperature=32,
                mode=0 if self._fsm_id == G1FsmId.DAMP.value else 1,
                lost=False,
            )
        self._latest_state = _SimLowState(
            mode_machine=1,
            tick=self._step_count,
            capture_monotonic_ns=time.monotonic_ns(),
            capture_utc_ns=time.time_ns(),
            imu_state=_SimImuState(
                accelerometer=[0.0, 0.0, 9.81],
                gyroscope=[0.0, 0.0, round(self._cmd_vel["vyaw"], 4)],
                quaternion=[round(math.cos(half), 5), 0.0, 0.0, round(math.sin(half), 5)],
                rpy=[0.0, 0.0, round(self._base_yaw, 5)],
                temperature=30,
            ),
            motor_state=motors,
            bms_state={
                "soc": self._battery_soc,
                "voltage": 51.4,
                "sim_step_count": self._step_count,
                "sim_base_pose": {
                    "x": round(self._base_x, 5),
                    "y": round(self._base_y, 5),
                    "z": round(self._base_z, 5),
                    "yaw": round(self._base_yaw, 5),
                },
            },
        )

    def _latest_lowstate(self) -> Optional[_SimLowState]:
        with self._lock:
            return self._latest_state

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "step_count": self._step_count,
                "sim_time_s": round(float(self.data.time), 4),
                "fsm_id": self._fsm_id,
                "lowcmd_active": self._lowcmd_active,
                "base_pose": {
                    "x": round(self._base_x, 5),
                    "y": round(self._base_y, 5),
                    "z": round(self._base_z, 5),
                    "yaw": round(self._base_yaw, 5),
                },
                "cmd_vel": dict(self._cmd_vel),
            }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_evt.set()
        self._thread.join(timeout=2.0)
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:  # noqa: BLE001
                pass
            self._viewer = None
