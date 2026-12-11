"""Low-level G1 LowCmd controller — publishes ``rt/lowcmd`` at 500 Hz.

Adds a parallel motion-control surface to the high-level LocoClient path
that's already wired in :class:`UnitreeG1Node`. The high-level path
(``loco.start``, ``loco.move``, etc.) requires Unitree's proprietary
``g1_loco_controller`` binary running between the LocoClient and the
robot — that's the "sport" RPC service. The low-level path here
publishes ``LowCmd_`` (per-joint position/velocity/torque/Kp/Kd)
directly onto ``rt/lowcmd``, which is what ``unitree_mujoco`` and a
real G1's actuator bus subscribe to. So the low-level path works
against the sim today.

Architecture:
  - One dedicated 500 Hz control thread (the actuator bus expects
    continuous LowCmd publishing or it faults out).
  - A swappable "routine" object encapsulates what the thread publishes
    each tick. Verbs swap the routine, the thread keeps running.
  - On startup the thread blocks until the first ``LowState`` arrives
    (to capture ``mode_machine``, which the sim/robot requires in every
    LowCmd).

Routines provided:
  - :class:`Off` — all 29 motors disabled (zero torque, robot falls
    passively). The safe default.
  - :class:`HoldPose` — interpolate from current pose to a target pose
    over a duration, then hold indefinitely.
  - :class:`SwingAnkles` — periodic ankle/wrist oscillation. The
    canonical Unitree low-level demo motion.

Mirrors the upstream ``unitree_sdk2_python`` G1 low-level example structure,
factored out for reuse from the dora node and unit tests.
"""

from __future__ import annotations

import logging
import math
import threading
import time as _time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Protocol, Sequence


logger = logging.getLogger("unitree_g1_node.lowcmd")

# ---- constants ------------------------------------------------------------

G1_NUM_MOTOR = 29

# Per-joint default PD gains, lifted from the Unitree low-level example.
# Order matches G1JointIndex below.
DEFAULT_KP: List[float] = [
    60, 60, 60, 100, 40, 40,        # left  hip(p,r,y), knee, ankle(p,r)
    60, 60, 60, 100, 40, 40,        # right hip(p,r,y), knee, ankle(p,r)
    60, 40, 40,                     # waist yaw/roll/pitch (latter two invalid on 23/29 dof)
    40, 40, 40, 40, 40, 40, 40,     # left shoulder/elbow/wrist (last two invalid on 23dof)
    40, 40, 40, 40, 40, 40, 40,     # right shoulder/elbow/wrist (last two invalid on 23dof)
]
DEFAULT_KD: List[float] = [
    1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
]


# Stable bent-knee standing pose for G1 (29 joints).
# Pitches in each leg sum to ~0 so the foot stays flat:
#   hip_pitch (-0.2) + knee (+0.5) + ankle_pitch (-0.3) = 0
# Pelvis sits at ~0.74 m (lower than the model's default 0.793 m to
# accommodate the knee bend without putting feet through the floor).
# Use with HoldPose(target_q=STAND_READY_POSE) on startup so the body
# stays upright; pair with the same `qpos` in the MuJoCo scene's
# `<keyframe name="home"/>` element so the sim's initial state matches.
STAND_READY_POSE: List[float] = [
    # Left leg: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll
    -0.2,  0.0,  0.0,   0.5, -0.3,  0.0,
    # Right leg
    -0.2,  0.0,  0.0,   0.5, -0.3,  0.0,
    # Waist (yaw, roll, pitch) — last two are locked on 29dof; leave 0
     0.0,  0.0,  0.0,
    # Left arm: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist (roll, pitch, yaw)
     0.2,  0.2,  0.0,   0.5,  0.0,  0.0,  0.0,
    # Right arm — mirror shoulder_roll
     0.2, -0.2,  0.0,   0.5,  0.0,  0.0,  0.0,
]

# Matching free-joint base pose for the scene's `<keyframe>` qpos:
#   x=0, y=0, z=0.74  qw=1, qx=qy=qz=0  (identity orientation, slightly
#   lowered from the model's 0.793 default to fit the bent knees).
STAND_READY_PELVIS_QPOS: List[float] = [0.0, 0.0, 0.74, 1.0, 0.0, 0.0, 0.0]


def stand_ready_keyframe_qpos() -> List[float]:
    """Return the full 36-value `qpos` for the scene `<keyframe>` (pelvis + joints).

    Convenience for the sim-side patch — keeps the joint values + pelvis
    pose in lockstep with what the dora node's StandReady routine targets.
    """
    return list(STAND_READY_PELVIS_QPOS) + list(STAND_READY_POSE)


class G1JointIndex:
    """G1 joint index map per Unitree's low-level example."""

    LeftHipPitch       = 0
    LeftHipRoll        = 1
    LeftHipYaw         = 2
    LeftKnee           = 3
    LeftAnklePitch     = 4   # PR mode (Series control)
    LeftAnkleB         = 4   # AB mode (Parallel control) — same index, different semantics
    LeftAnkleRoll      = 5
    LeftAnkleA         = 5
    RightHipPitch      = 6
    RightHipRoll       = 7
    RightHipYaw        = 8
    RightKnee          = 9
    RightAnklePitch    = 10
    RightAnkleB        = 10
    RightAnkleRoll     = 11
    RightAnkleA        = 11
    WaistYaw           = 12
    WaistRoll          = 13  # invalid on 23/29 dof
    WaistPitch         = 14  # invalid on 23/29 dof
    LeftShoulderPitch  = 15
    LeftShoulderRoll   = 16
    LeftShoulderYaw    = 17
    LeftElbow          = 18
    LeftWristRoll      = 19
    LeftWristPitch     = 20  # invalid on 23dof
    LeftWristYaw       = 21  # invalid on 23dof
    RightShoulderPitch = 22
    RightShoulderRoll  = 23
    RightShoulderYaw   = 24
    RightElbow         = 25
    RightWristRoll     = 26
    RightWristPitch    = 27  # invalid on 23dof
    RightWristYaw      = 28  # invalid on 23dof


class _Mode:
    PR = 0  # Series control for ankle pitch / roll
    AB = 1  # Parallel control for ankle A / B


# ---- duck-typed dependencies ----------------------------------------------

class _LowCmdPublisher(Protocol):
    """Anything with a ``Write(low_cmd)`` method — real or fake."""
    def Write(self, low_cmd: Any) -> Any: ...


class _LowStateProvider(Protocol):
    """Anything with a ``latest()`` returning the most recent LowState or None."""
    def latest(self) -> Any: ...


class _CrcFn(Protocol):
    """Callable that computes CRC for a LowCmd in place."""
    def __call__(self, low_cmd: Any) -> int: ...


# ---- routines -------------------------------------------------------------

class Routine(Protocol):
    """One step of the control loop. ``compute`` populates the LowCmd in place."""
    name: str

    def compute(self, low_cmd: Any, elapsed_s: float, lowstate: Any) -> None: ...


@dataclass
class Off:
    """All motors disabled — zero torque, robot falls passively. Safe default.

    Used on startup and after explicit ``vendor.unitree.g1.lowcmd.disable``
    verbs. The sim/robot expects ``mode=0`` to mean "disable this motor"
    (no closed-loop control applied).
    """
    name: str = "off"

    def compute(self, low_cmd: Any, elapsed_s: float, lowstate: Any) -> None:
        low_cmd.mode_pr = _Mode.PR
        for i in range(G1_NUM_MOTOR):
            mc = low_cmd.motor_cmd[i]
            mc.mode = 0   # disabled
            mc.tau = 0.0
            mc.q = 0.0
            mc.dq = 0.0
            mc.kp = 0.0
            mc.kd = 0.0


@dataclass
class HoldPose:
    """Interpolate from initial pose to ``target_q`` over ``duration_s``, then hold.

    On the first ``compute()`` call we snapshot the actuator's current ``q``
    via the supplied ``lowstate``. After ``duration_s`` elapses, every motor
    holds its target with default Kp/Kd.

    ``target_q`` may be shorter than ``G1_NUM_MOTOR``; missing slots default
    to 0.0 (zero posture).
    """

    target_q: Sequence[float]
    duration_s: float = 3.0
    kp: Optional[Sequence[float]] = None  # per-motor gains; defaults below
    kd: Optional[Sequence[float]] = None
    name: str = "hold_pose"

    _initial_q: Optional[List[float]] = field(default=None, init=False, repr=False)

    def _effective_target(self) -> List[float]:
        target = list(self.target_q) + [0.0] * (G1_NUM_MOTOR - len(self.target_q))
        return target[:G1_NUM_MOTOR]

    def compute(self, low_cmd: Any, elapsed_s: float, lowstate: Any) -> None:
        # Snapshot initial pose on first tick (need a real LowState to read q).
        if self._initial_q is None:
            if lowstate is None:
                # No state yet — emit a safe Off step until we have data.
                Off().compute(low_cmd, elapsed_s, lowstate)
                return
            self._initial_q = [
                float(lowstate.motor_state[i].q) for i in range(G1_NUM_MOTOR)
            ]

        target = self._effective_target()
        ratio = min(max(elapsed_s / max(self.duration_s, 1e-6), 0.0), 1.0)
        kp = list(self.kp) if self.kp is not None else DEFAULT_KP
        kd = list(self.kd) if self.kd is not None else DEFAULT_KD

        low_cmd.mode_pr = _Mode.PR
        for i in range(G1_NUM_MOTOR):
            mc = low_cmd.motor_cmd[i]
            mc.mode = 1   # enabled
            mc.tau = 0.0
            mc.q = (1.0 - ratio) * self._initial_q[i] + ratio * target[i]
            mc.dq = 0.0
            mc.kp = float(kp[i] if i < len(kp) else 0.0)
            mc.kd = float(kd[i] if i < len(kd) else 0.0)


@dataclass
class SwingAnkles:
    """Oscillate ankle joints in PR mode (first half) then AB mode (second).

    Matches Stages 2 + 3 of the Unitree low-level example. Robot must be
    in a stable posture (use :class:`HoldPose` first) — this routine
    assumes the rest of the body is held by the Kp/Kd defaults.

    ``cycle_s`` is the period of the AB-mode phase; the PR phase runs for
    one cycle and then transitions.
    """

    cycle_s: float = 1.0
    max_pitch_deg: float = 30.0  # max ankle pitch swing (PR mode)
    max_roll_deg: float = 10.0   # max ankle roll swing (PR mode)
    name: str = "swing_ankles"

    def compute(self, low_cmd: Any, elapsed_s: float, lowstate: Any) -> None:
        # Start from a HoldPose-equivalent baseline so the non-ankle joints
        # don't drift. Use default Kp/Kd; q stays at the current LowState q.
        low_cmd.mode_pr = _Mode.PR
        if lowstate is not None:
            for i in range(G1_NUM_MOTOR):
                mc = low_cmd.motor_cmd[i]
                mc.mode = 1
                mc.tau = 0.0
                mc.q = float(lowstate.motor_state[i].q)
                mc.dq = 0.0
                mc.kp = float(DEFAULT_KP[i])
                mc.kd = float(DEFAULT_KD[i])

        max_p = math.pi * self.max_pitch_deg / 180.0
        max_r = math.pi * self.max_roll_deg / 180.0
        t = elapsed_s

        # Stage A: PR mode for one cycle
        if t < self.cycle_s:
            l_p_des = max_p * math.sin(2.0 * math.pi * t / self.cycle_s)
            l_r_des = max_r * math.sin(2.0 * math.pi * t / self.cycle_s)
            r_p_des = max_p * math.sin(2.0 * math.pi * t / self.cycle_s)
            r_r_des = -max_r * math.sin(2.0 * math.pi * t / self.cycle_s)
            low_cmd.mode_pr = _Mode.PR
            low_cmd.motor_cmd[G1JointIndex.LeftAnklePitch].q = l_p_des
            low_cmd.motor_cmd[G1JointIndex.LeftAnkleRoll].q  = l_r_des
            low_cmd.motor_cmd[G1JointIndex.RightAnklePitch].q = r_p_des
            low_cmd.motor_cmd[G1JointIndex.RightAnkleRoll].q  = r_r_des
            return

        # Stage B: AB mode after one cycle
        max_a = max_p
        max_b = max_r
        t2 = t - self.cycle_s
        l_a_des = max_a * math.sin(2.0 * math.pi * t2 / self.cycle_s)
        l_b_des = max_b * math.sin(2.0 * math.pi * t2 / self.cycle_s + math.pi)
        r_a_des = -max_a * math.sin(2.0 * math.pi * t2 / self.cycle_s)
        r_b_des = -max_b * math.sin(2.0 * math.pi * t2 / self.cycle_s + math.pi)

        low_cmd.mode_pr = _Mode.AB
        low_cmd.motor_cmd[G1JointIndex.LeftAnkleA].q = l_a_des
        low_cmd.motor_cmd[G1JointIndex.LeftAnkleB].q = l_b_des
        low_cmd.motor_cmd[G1JointIndex.RightAnkleA].q = r_a_des
        low_cmd.motor_cmd[G1JointIndex.RightAnkleB].q = r_b_des


# ---- controller ------------------------------------------------------------

class LowCmdController:
    """500 Hz control loop publishing :class:`Routine` output to ``rt/lowcmd``.

    Construct with a publisher and a callable returning the latest
    LowState (so we can capture ``mode_machine``). Call :meth:`start` to
    spin the thread; verbs call :meth:`set_routine` to swap behavior.

    Thread-safe: routine swaps are atomic via a lock. ``start()`` is
    idempotent. ``stop()`` joins the thread.
    """

    def __init__(
        self,
        publisher: _LowCmdPublisher,
        lowstate_provider: _LowStateProvider,
        low_cmd_factory: Callable[[], Any],
        crc_fn: _CrcFn,
        control_dt_s: float = 0.002,
    ) -> None:
        self._pub = publisher
        self._state = lowstate_provider
        self._make_low_cmd = low_cmd_factory
        self._crc = crc_fn
        self._dt = float(control_dt_s)

        self._lock = threading.Lock()
        self._routine: Routine = Off()
        self._routine_start_t: float = 0.0
        self._mode_machine: Optional[int] = None

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- public API ---------------------------------------------------------

    @property
    def current_routine_name(self) -> str:
        with self._lock:
            return self._routine.name

    def set_routine(self, routine: Routine) -> None:
        """Atomically swap to a new routine. Resets the elapsed clock."""
        with self._lock:
            self._routine = routine
            self._routine_start_t = _time.monotonic()
            logger.info("routine swap → %s", routine.name)

    def start(self) -> None:
        """Spawn the 500 Hz control thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="g1-lowcmd-ctrl", daemon=True,
        )
        self._thread.start()
        logger.info("LowCmdController started (dt=%.3fs)", self._dt)

    def stop(self) -> None:
        """Signal the thread to exit and join. Idempotent."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
            logger.info("LowCmdController stopped")

    # -- internals ----------------------------------------------------------

    def _run(self) -> None:
        # Wait until we've seen at least one LowState (carries mode_machine).
        # If lowstate never arrives, the thread sits idle until stop().
        while not self._stop_event.is_set():
            lowstate = self._state.latest()
            if lowstate is not None:
                self._mode_machine = int(getattr(lowstate, "mode_machine", 0) or 0)
                break
            _time.sleep(0.01)

        next_tick = _time.monotonic()
        while not self._stop_event.is_set():
            lowstate = self._state.latest()
            with self._lock:
                routine = self._routine
                elapsed = _time.monotonic() - self._routine_start_t

            try:
                low_cmd = self._make_low_cmd()
                # Initialize all motor_cmd entries to safe defaults; routine
                # overrides what it cares about.
                Off().compute(low_cmd, elapsed, lowstate)
                routine.compute(low_cmd, elapsed, lowstate)
                low_cmd.mode_machine = (
                    self._mode_machine
                    if self._mode_machine is not None
                    else 0
                )
                low_cmd.crc = self._crc(low_cmd)
                self._pub.Write(low_cmd)
            except Exception:  # noqa: BLE001
                logger.exception("lowcmd publish failed")

            next_tick += self._dt
            now = _time.monotonic()
            sleep = next_tick - now
            if sleep > 0:
                _time.sleep(sleep)
            else:
                # We're falling behind — skip catch-up; resync.
                next_tick = now
