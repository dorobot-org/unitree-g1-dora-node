import numpy as np
import pytest

from unitree_g1_node.g1_23dof_dex1 import JOINT_NAMES_25, SafetyGuard


def test_canonical_joint_order():
    assert JOINT_NAMES_25 == (
        "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
        "left_ankle_pitch", "left_ankle_roll", "right_hip_pitch",
        "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch",
        "right_ankle_roll", "waist_yaw", "left_shoulder_pitch",
        "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
        "left_wrist_roll", "right_shoulder_pitch", "right_shoulder_roll",
        "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
        "left_dex1_gripper", "right_dex1_gripper",
    )


def filter_frame(guard, target, *, tracking="OK", age_ms=0, wrists=None):
    return guard.filter_command(
        target, np.zeros(25, dtype=np.float32), tracking_state=tracking,
        now_ns=1_000_000_000, frame_ts_ns=1_000_000_000 - age_ms * 1_000_000,
        wrist_poses_6d=wrists,
    )


def test_joint_and_gripper_limits():
    target = np.zeros(25)
    target[[5, 23, 24]] = [4, 2, -1]
    result = filter_frame(SafetyGuard(max_delta_rad_per_tick=1), target)
    assert result.command_25.dtype == np.float32
    assert result.command_25[[5, 23, 24]] == pytest.approx([0.2618, 1, 0])
    assert result.safety_state == "CLAMPED" and result.clamped


def test_step_limit_uses_last_command_and_isolates_return_value():
    guard = SafetyGuard()
    target = np.ones(25)
    first = filter_frame(guard, target)
    assert first.command_25[13] == pytest.approx(0.08)
    assert first.safety_state == "CLAMPED"
    first.command_25[13] = 1
    assert filter_frame(guard, target).command_25[13] == pytest.approx(0.16)


def test_outside_workspace_holds_pose():
    wrists = np.array([[0.4, 0.2, 0.3, 0, 0, 0], [2, -0.2, 0.3, 0, 0, 0]])
    result = filter_frame(SafetyGuard(), np.ones(25), wrists=wrists)
    np.testing.assert_array_equal(result.command_25, np.zeros(25))
    assert result.safety_state == "CLAMPED"
    assert result.reason == "workspace"


@pytest.mark.parametrize(("start_pitch", "target_pitch"), [(0.7, 0.95), (-1.7, -2.0)])
def test_robot_fk_rejects_wrist_behind_torso_or_above_work_area(start_pitch, target_pitch):
    guard = SafetyGuard(max_delta_rad_per_tick=1)
    current = np.zeros(25, dtype=np.float32)
    current[13] = start_pitch
    target = current.copy()
    target[13] = target_pitch
    accepted = guard.filter_command(current, current, tracking_state="OK", now_ns=0, frame_ts_ns=0)
    assert accepted.safety_state == "ACTIVE"
    result = guard.filter_command(target, current, tracking_state="OK", now_ns=1, frame_ts_ns=1)
    assert result.reason == "workspace"
    np.testing.assert_array_equal(result.command_25, current)


@pytest.mark.parametrize(("tracking", "age_ms", "state"), [
    ("LOST", 0, "FROZEN_LOST"),
    ("DEGRADED", 0, "FROZEN_LOST"),
    ("OK", 101, "FROZEN_TIMEOUT"),
    ("OK", -1, "FROZEN_TIMEOUT"),
])
def test_freeze_and_ramp_recovery(tracking, age_ms, state):
    guard = SafetyGuard()
    target = np.ones(25)
    before = filter_frame(guard, target, age_ms=100)
    frozen = filter_frame(guard, -target, tracking=tracking, age_ms=age_ms)
    assert frozen.safety_state == state
    np.testing.assert_array_equal(frozen.command_25, before.command_25)
    first = filter_frame(guard, -target)
    second = filter_frame(guard, -target)
    assert before.command_25[13] - first.command_25[13] == pytest.approx(0.02)
    assert first.command_25[13] - second.command_25[13] == pytest.approx(0.04)


def test_estop_latches_and_invalid_target_cannot_escape_guard():
    guard = SafetyGuard()
    guard.estop()
    assert filter_frame(guard, np.ones(25)).safety_state == "ESTOPPED"
    guard = SafetyGuard()
    assert filter_frame(guard, np.full(25, np.nan)).safety_state == "FROZEN_LOST"
