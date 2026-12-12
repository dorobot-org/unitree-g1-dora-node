"""Canonical G1 23-DOF + Dex1-1 V1 vector and streaming safety limits."""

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

# Cartesian XYZ intervals in meters, relative to the pelvis.
DEFAULT_WORKSPACE_BOUNDS = ((-0.35, 0.75), (-0.70, 0.70), (-0.30, 0.75))


@dataclass(frozen=True)
class GuardResult:
    command_25: np.ndarray
    safety_state: str
    clamped: bool
    reason: str


class SafetyGuard:
    """Filter stream targets relative to the previous safe command."""

    def __init__(
        self,
        max_delta_rad_per_tick: float = 0.08,
        watchdog_timeout_ms: int = 100,
        workspace_bounds=DEFAULT_WORKSPACE_BOUNDS,
    ) -> None:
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
        self.safety_state = "FROZEN_LOST"
        self._estopped = False

    def estop(self) -> None:
        self._estopped = True
        self.safety_state = "ESTOPPED"

    def _result(self, state: str, reason: str) -> GuardResult:
        self.safety_state = state
        if state.startswith("FROZEN_"):
            self._ramp_tick = 0
        return GuardResult(self._last_command.copy(), state, state == "CLAMPED", reason)

    def filter_command(
        self,
        target_25: np.ndarray,
        current_25: np.ndarray,
        *,
        tracking_state: str,
        now_ns: int,
        frame_ts_ns: int,
        wrist_poses_6d: np.ndarray | None = None,
    ) -> GuardResult:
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
                return self._result("CLAMPED", "workspace")

        bounded = np.clip(target, _JOINT_MIN, _JOINT_MAX)
        self._ramp_tick = min(4, self._ramp_tick + 1)
        max_step = self._max_delta * self._ramp_tick / 4
        delta = bounded - self._last_command
        applied_delta = np.clip(delta, -max_step, max_step)
        self._last_command = (self._last_command + applied_delta).astype(np.float32)
        if np.any(bounded != target):
            return self._result("CLAMPED", "joint_limit")
        if np.any(applied_delta != delta):
            return self._result("CLAMPED", "slew_limit")
        return self._result("ACTIVE", "")

    def wrists_in_workspace(self, positions: np.ndarray) -> bool:
        return bool(np.all((positions >= self._workspace_min) & (positions <= self._workspace_max)))
