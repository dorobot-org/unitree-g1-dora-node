"""Canonical G1 23-DOF + Dex1-1 V1 vector and streaming safety limits."""

from collections.abc import Collection
from dataclasses import dataclass
from math import isfinite

import numpy as np

# Body ranges from Unitree's unitree_mujoco/unitree_robots/g1/g1_23dof.xml.
# Gripper positions use the normalized open-to-closed interval.
_JOINTS = (
    ("left_hip_pitch", -2.5307, 2.8798),
    ("left_hip_roll", -0.5236, 2.9671),
    ("left_hip_yaw", -2.7576, 2.7576),
    ("left_knee", -0.087267, 2.8798),
    ("left_ankle_pitch", -0.87267, 0.5236),
    ("left_ankle_roll", -0.2618, 0.2618),
    ("right_hip_pitch", -2.5307, 2.8798),
    ("right_hip_roll", -2.9671, 0.5236),
    ("right_hip_yaw", -2.7576, 2.7576),
    ("right_knee", -0.087267, 2.8798),
    ("right_ankle_pitch", -0.87267, 0.5236),
    ("right_ankle_roll", -0.2618, 0.2618),
    ("waist_yaw", -2.618, 2.618),
    ("left_shoulder_pitch", -3.0892, 2.6704),
    ("left_shoulder_roll", -1.5882, 2.2515),
    ("left_shoulder_yaw", -2.618, 2.618),
    ("left_elbow", -1.0472, 2.0944),
    ("left_wrist_roll", -1.97222, 1.97222),
    ("right_shoulder_pitch", -3.0892, 2.6704),
    ("right_shoulder_roll", -2.2515, 1.5882),
    ("right_shoulder_yaw", -2.618, 2.618),
    ("right_elbow", -1.0472, 2.0944),
    ("right_wrist_roll", -1.97222, 1.97222),
    ("left_dex1_gripper", 0.0, 1.0),
    ("right_dex1_gripper", 0.0, 1.0),
)
JOINT_NAMES_25: tuple[str, ...] = tuple(joint[0] for joint in _JOINTS)
# The vendor DDS slots preserve gaps for the six absent waist/wrist motors.
BODY_MOTOR_INDICES = (*range(13), *range(15, 20), *range(22, 27))
_JOINT_MIN, _JOINT_MAX = np.array([joint[1:] for joint in _JOINTS], dtype=np.float32).T
# Public per-joint limits of the 25-value stream (read-only use outside this module).
JOINT_MIN_25, JOINT_MAX_25 = _JOINT_MIN, _JOINT_MAX

# Pelvis-relative wrist envelope in meters. Limit rearward and overhead reach.
# The floor lies 3 cm below the hip plane: no arm pose puts a wrist lower than
# about -7 mm, and a robot standing with its arms hanging has its wrists about
# 5 mm below the hip plane (P5 final review C1).
DEFAULT_WORKSPACE_BOUNDS = ((-0.09, 0.34), (-0.40, 0.40), (-0.03, 0.45))
# Per arm: (name, its five joints in the 25-value stream). The waist is index 12.
_ARMS = (("left", slice(13, 18)), ("right", slice(18, 23)))
_WAIST = 12
# A step spends at most the time since the last write (or, unreported, the guard's last step), capped at one
# nominal tick of the 50 Hz stream: a backlog of calls after a stall never buys a larger step (rulings F-r, F-v).
NOMINAL_TICK_NS = 20_000_000
# An arm the box held moves at most this fast per joint until a step lands on its target, the last one
# included: the gate's approach rate (P5 re-review N2). Its target ran ahead meanwhile.
CATCH_UP_RAD_PER_S = 0.3


@dataclass(frozen=True)
class GuardResult:
    command_25: np.ndarray
    safety_state: str
    clamped: bool
    reason: str
    held_arms: tuple[str, ...] = ()  # the arms the workspace box held where they were in this step


class SafetyGuard:
    """Filter stream targets relative to the previous safe command."""

    def __init__(
        self,
        max_delta_rad_per_tick: float = 0.08,
        watchdog_timeout_ms: int = 100,
        workspace_bounds=DEFAULT_WORKSPACE_BOUNDS,
        *,
        writes_reported: bool = False,
    ) -> None:
        """``writes_reported``: the caller reports every write that reached the actuator with ``wrote()``,
        and the time base of a step is the last of those writes. Otherwise it is the guard's last step."""
        if (
            not isfinite(max_delta_rad_per_tick)
            or max_delta_rad_per_tick <= 0
            or not isfinite(watchdog_timeout_ms)
            or watchdog_timeout_ms <= 0
        ):
            raise ValueError("the slew limit and watchdog timeout must be positive and finite")
        bounds = np.asarray(workspace_bounds, dtype=float)
        if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("workspace_bounds must hold three finite (min, max) intervals")
        self._workspace_min, self._workspace_max = bounds.T.copy()
        self._max_delta = max_delta_rad_per_tick
        self._timeout_ns = int(watchdog_timeout_ms * 1_000_000)
        self._last_command: np.ndarray | None = None
        self._ramp_tick = 4
        self._catching_up = [False] * len(_ARMS)  # per arm: held by the box, not yet back at its target
        self._writes_reported = writes_reported
        # The time base of the next step: the last reported write, or the guard's last step. None: one whole tick.
        self._last_step_ns: int | None = None
        self.safety_state = "FROZEN_LOST"
        self._estopped = False

    def wrote(self, command_25: np.ndarray, now_ns: int) -> None:
        """A write of ``command_25`` reached the actuator at ``now_ns``: the next step starts from it, then.

        Hold, frozen and ramp writes count too. A write that failed, or did not happen, is not reported."""
        if self._writes_reported:
            self._last_command = np.clip(np.asarray(command_25, dtype=np.float32), _JOINT_MIN, _JOINT_MAX)
            self._last_step_ns = now_ns

    def estop(self) -> None:
        self._estopped = True
        self.safety_state = "ESTOPPED"

    def freeze(self, *, timed_out: bool = False) -> None:
        if not self._estopped:
            self.safety_state = "FROZEN_TIMEOUT" if timed_out else "FROZEN_LOST"
            self._ramp_tick = 0

    def clear_catch_up(self, arm: int) -> None:
        """The caller holds ``arm`` (0 left, 1 right) where it is for good: its next step, whenever it follows
        again, is an ordinary one, not the rest of a catch-up."""
        self._catching_up[arm] = False

    def _result(self, state: str, reason: str, held: tuple[str, ...] = ()) -> GuardResult:
        self.safety_state = state
        if state.startswith("FROZEN_"):
            self._ramp_tick = 0
        return GuardResult(self._last_command.copy(), state, state == "CLAMPED", reason, held)

    def filter_command(
        self,
        target_25: np.ndarray,
        current_25: np.ndarray,
        *,
        tracking_state: str,
        now_ns: int,
        frame_ts_ns: int,
        wrist_poses_6d: np.ndarray | None = None,
        untargeted_arms: Collection[int] = (),
    ) -> GuardResult:
        """``untargeted_arms``: arms whose target is only their last command again (no new target for them in this
        call); their catch-up state stays as it is, since they did not land on a target of theirs."""
        if self._last_command is None:
            current = np.asarray(current_25, dtype=np.float32)
            if current.shape != (25,) or not np.isfinite(current).all():
                raise ValueError("current_25 must contain 25 finite positions")
            self._last_command = np.clip(current, _JOINT_MIN, _JOINT_MAX)
        if self._estopped:
            return self._result("ESTOPPED", "estop")
        if tracking_state != "OK":
            return self._result("FROZEN_LOST", "tracking")
        if not 0 <= now_ns - frame_ts_ns <= self._timeout_ns:
            return self._result("FROZEN_TIMEOUT", "watchdog")

        target = np.asarray(target_25, dtype=np.float64)
        if target.shape != (25,) or not np.isfinite(target).all():
            return self._result("FROZEN_LOST", "invalid_target")
        if wrist_poses_6d is not None:
            wrists = np.asarray(wrist_poses_6d)
            if wrists.shape == (12,):
                wrists = wrists.reshape(2, 6)
            if wrists.shape != (2, 6) or not np.isfinite(wrists).all():
                return self._result("FROZEN_LOST", "invalid_wrist_pose")
            if not self.wrists_in_workspace(wrists[:, :3]):
                self._catching_up = [True] * len(_ARMS)
                return self._result("CLAMPED", "workspace", tuple(name for name, _ in _ARMS))

        bounded = np.clip(target, _JOINT_MIN, _JOINT_MAX)
        elapsed_ns = (
            NOMINAL_TICK_NS if self._last_step_ns is None
            else min(max(now_ns - self._last_step_ns, 0), NOMINAL_TICK_NS)
        )
        if not self._writes_reported:
            self._last_step_ns = now_ns
        # The soft start after a freeze takes four ticks of time, not four calls (ruling F-t).
        self._ramp_tick = min(4, self._ramp_tick + elapsed_ns / NOMINAL_TICK_NS)
        max_step = self._max_delta * self._ramp_tick / 4 * elapsed_ns / NOMINAL_TICK_NS
        catch_up_step = CATCH_UP_RAD_PER_S * elapsed_ns / 1e9
        delta = bounded - self._last_command
        limit = np.full(delta.shape, max_step)
        for arm, (_, joints) in enumerate(_ARMS):
            if self._catching_up[arm]:
                limit[joints] = min(max_step, catch_up_step)
        applied_delta = np.clip(delta, -limit, limit)
        candidate = (self._last_command + applied_delta).astype(np.float32)
        # Check the actuator trajectory independently of source-supplied wrist poses.
        held = self._hold_outward_arms(candidate)
        for arm, (name, joints) in enumerate(_ARMS):
            if name in held:
                self._catching_up[arm] = True
            elif arm in untargeted_arms:
                continue
            elif self._catching_up[arm] and np.array_equal(applied_delta[joints], delta[joints]):
                self._catching_up[arm] = False  # this step landed on its target: it follows as usual from here
        if len(held) == len(_ARMS):
            return self._result("CLAMPED", "workspace", tuple(held))  # nothing moves, as before
        self._last_command = candidate
        if held:
            return self._result("CLAMPED", f"workspace:{held[0]}", tuple(held))
        if np.any(bounded != target):
            return self._result("CLAMPED", "joint_limit")
        if np.any(applied_delta != delta):
            return self._result("CLAMPED", "slew_limit")
        return self._result("ACTIVE", "")

    def _hold_outward_arms(self, candidate: np.ndarray) -> list[str]:
        """Hold back, in ``candidate``, each arm whose step would take its wrist out of the box or further out.

        Each wrist is judged against the box grown to contain where the last command put it: a wrist that is
        outside may stay or move inward, never further out (as xr_teleop's clutch does with its anchor). The
        midpoint of the step is checked as well. A wrist depends only on the waist and its own arm, so one
        wrist never holds back the other arm's step. If a held arm's wrist would still leave its box, the waist
        step is to blame and is held too; the other arm is then judged again. Returns the held arms' names.
        """
        last = self._last_command
        now = _wrist_positions(last)
        lower = np.minimum(self._workspace_min, now)
        upper = np.maximum(self._workspace_max, now)

        def leaves(arm: int) -> bool:
            for pose in ((last + candidate) * 0.5, candidate):
                wrist = _wrist_positions(pose)[arm]
                if np.any(wrist < lower[arm]) or np.any(wrist > upper[arm]):
                    return True
            return False

        held: list[int] = []
        while True:
            for arm, (_, joints) in enumerate(_ARMS):
                if arm not in held and leaves(arm):
                    held.append(arm)
                    candidate[joints] = last[joints]
            if candidate[_WAIST] == last[_WAIST] or not any(leaves(arm) for arm in held):
                return [_ARMS[arm][0] for arm in sorted(held)]
            candidate[_WAIST] = last[_WAIST]  # then the arms still moving are judged again

    def wrists_in_workspace(self, positions: np.ndarray) -> bool:
        return bool(np.all((positions >= self._workspace_min) & (positions <= self._workspace_max)))


def _rotation(axis: int, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.eye(3)
    first, second = (axis + 1) % 3, (axis + 2) % 3
    rotation[first, first] = rotation[second, second] = cosine
    rotation[first, second], rotation[second, first] = -sine, sine
    return rotation


def _wrist_frames(joints: np.ndarray):
    """Wrist frames from the G1 23-DOF model, in pelvis coordinates."""
    waist = _rotation(2, joints[12])
    wrists = []
    for side, start, shoulder_y in ((1, 13, 0.10022), (-1, 18, -0.10021)):
        pitch, roll, yaw, elbow, wrist_roll = joints[start:start + 5]
        position = waist @ [-0.0000072, shoulder_y, 0.29178]
        rotation = waist @ _rotation(1, pitch)
        position += rotation @ [0.0, side * 0.038, -0.013831]
        rotation = rotation @ _rotation(0, roll - side * np.deg2rad(16))
        position += rotation @ [0.0, side * 0.00624, -0.1032]
        rotation = rotation @ _rotation(2, yaw)
        position += rotation @ [0.015783, 0.0, -0.080518]
        rotation = rotation @ _rotation(1, elbow)
        position += rotation @ [0.1, side * 0.00188791, -0.01]
        wrists.append((position, rotation @ _rotation(0, wrist_roll)))
    return wrists


def _wrist_positions(joints: np.ndarray) -> np.ndarray:
    return np.array([position for position, _ in _wrist_frames(joints)])
