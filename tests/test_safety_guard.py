import numpy as np
import pytest

from unitree_g1_node.g1_23dof_dex1 import (
    DEFAULT_WORKSPACE_BOUNDS,
    JOINT_MAX_25,
    JOINT_MIN_25,
    JOINT_NAMES_25,
    SafetyGuard,
    _wrist_positions,
)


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
    assert result.reason == "workspace:left"  # only the left arm moved: only it is held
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


# -- the workspace box, judged per wrist (P5 final review C1) ---------------------------


def _arm_pose(pitch, roll, elbow, right=None):
    """Both arms (shoulder pitch, roll, elbow); the right one mirrored unless given."""
    pose = np.zeros(25, dtype=np.float32)
    pose[13:18] = [pitch, roll, 0.0, elbow, 0.0]
    right = (pitch, roll, elbow) if right is None else right
    pose[18:23] = [right[0], -right[1], 0.0, right[2], 0.0]
    return pose


def _step(guard, target, current):
    return guard.filter_command(
        np.asarray(target, dtype=np.float32), np.asarray(current, dtype=np.float32),
        tracking_state="OK", now_ns=0, frame_ts_ns=0,
    )


def test_the_floor_is_below_every_wrist_any_arm_pose_can_reach():
    floor = DEFAULT_WORKSPACE_BOUNDS[2][0]
    rng = np.random.default_rng(0)
    lowest = np.inf
    for _ in range(20_000):
        pose = np.zeros(25)
        pose[12:23] = rng.uniform(JOINT_MIN_25[12:23], JOINT_MAX_25[12:23])
        lowest = min(lowest, _wrist_positions(pose)[:, 2].min())
    assert floor == pytest.approx(-0.03)
    assert lowest > floor + 0.02  # about -7 mm: the floor never refuses a reachable pose


@pytest.mark.parametrize("pose", [(0.0, 0.16, 1.5), (0.3, 0.25, 0.97)], ids=["hanging", "low"])
def test_a_stand_pose_with_the_wrists_below_the_hip_plane_moves_from_the_first_step(pose):
    current = _arm_pose(*pose)
    assert (_wrist_positions(current)[:, 2] < 0).all()  # below z = 0, the old floor
    target = current.copy()
    target[[16, 21]] -= 0.3  # both forearms up
    result = _step(SafetyGuard(), target, current)
    assert (result.safety_state, result.reason) == ("CLAMPED", "slew_limit")
    np.testing.assert_allclose(result.command_25[[16, 21]], current[[16, 21]] - 0.08, atol=1e-6)


def test_a_wrist_outside_the_box_may_stay_or_move_inward_never_further_out():
    current = _arm_pose(1.1, 0.0, 0.0, right=(0.0, 0.0, 0.6))  # the left wrist 4 cm behind the box
    assert _wrist_positions(current)[0, 0] < DEFAULT_WORKSPACE_BOUNDS[0][0] - 0.03
    guard = SafetyGuard(max_delta_rad_per_tick=1)
    stay = _step(guard, current, current)
    assert (stay.safety_state, stay.reason) == ("ACTIVE", "")
    inward = current.copy()
    inward[13] = 1.0
    moved = _step(guard, inward, current)
    assert (moved.safety_state, moved.reason) == ("ACTIVE", "")
    assert moved.command_25[13] == pytest.approx(1.0)
    outward = inward.copy()
    outward[13] = 1.05
    outward[21] = 0.8  # the right arm's own step, inside the box
    refused = _step(guard, outward, current)
    assert (refused.safety_state, refused.reason) == ("CLAMPED", "workspace:left")
    assert refused.command_25[13] == pytest.approx(1.0)  # held where it was
    assert refused.command_25[21] == pytest.approx(0.8)  # the other arm moved


@pytest.mark.parametrize("arm", ["left", "right"])
def test_one_wrist_never_refuses_the_other_arms_step(arm):
    current = _arm_pose(0.7, 0.0, 0.0)  # both wrists inside, 4 cm in front of the back face
    target = current.copy()
    out, other = (13, 18) if arm == "left" else (18, 13)
    target[out] = 1.1  # this wrist would leave the box behind the torso
    target[other + 3] = 0.5  # the other elbow bends, inside the box
    target[23:] = 0.5
    guard = SafetyGuard(max_delta_rad_per_tick=1)
    result = _step(guard, target, current)
    assert (result.safety_state, result.reason) == ("CLAMPED", f"workspace:{arm}")
    np.testing.assert_array_equal(result.command_25[out:out + 5], current[out:out + 5])
    assert result.command_25[other + 3] == pytest.approx(0.5)
    np.testing.assert_allclose(result.command_25[23:], [0.5, 0.5])
    # The guard continues from what it let through.
    again = _step(guard, target, current)
    assert again.reason == f"workspace:{arm}" and again.command_25[other + 3] == pytest.approx(0.5)


def test_both_wrists_leaving_the_box_refuse_the_whole_step():
    current = _arm_pose(0.7, 0.0, 0.0)
    target = current.copy()
    target[[13, 18]] = 1.1
    target[23:] = 0.5
    guard = SafetyGuard(max_delta_rad_per_tick=1)
    result = _step(guard, target, current)
    assert (result.safety_state, result.reason) == ("CLAMPED", "workspace")
    np.testing.assert_array_equal(result.command_25, current)  # nothing moves, grippers included


def test_a_waist_step_that_would_take_a_held_wrist_out_is_held_too():
    current = _arm_pose(-1.6, 0.7, 1.0)  # both arms forward and out, wrists 8 cm from the front face
    wrists = _wrist_positions(current)
    assert (wrists[:, 0] < DEFAULT_WORKSPACE_BOUNDS[0][1]).all()
    target = current.copy()
    target[12] = 0.6  # the waist turns left: the right wrist swings forward, out of the front face
    assert _wrist_positions(target)[1, 0] > DEFAULT_WORKSPACE_BOUNDS[0][1]
    target[16] = 0.8  # the left elbow's own step
    result = _step(SafetyGuard(max_delta_rad_per_tick=1), target, current)
    assert result.reason == "workspace:right"
    assert result.command_25[12] == pytest.approx(current[12])  # the waist is held
    assert result.command_25[16] == pytest.approx(0.8)  # the left arm still moves
