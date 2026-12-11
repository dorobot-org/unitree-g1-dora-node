"""Unit tests for the _lowcmd routines + LowCmdController.

These tests exercise the per-routine ``compute()`` math (interpolation
correctness, swing pattern, motor count) directly — no DDS, no threads.
The threading + 500 Hz timing of LowCmdController itself is exercised
in test_node_lowcmd_verbs.py with a FakeLowCmdPublisher.
"""

from __future__ import annotations

import math

import pytest

from unitree_g1_node._lowcmd import (
    DEFAULT_KD,
    DEFAULT_KP,
    G1_NUM_MOTOR,
    G1JointIndex,
    HoldPose,
    Off,
    SwingAnkles,
)
from unitree_g1_node._offline_sdk import FakeLowCmd, FakeLowState


# ---- Off ---------------------------------------------------------------

def test_off_disables_all_motors():
    cmd = FakeLowCmd()
    Off().compute(cmd, elapsed_s=0.0, lowstate=None)
    for i in range(G1_NUM_MOTOR):
        assert cmd.motor_cmd[i].mode == 0
        assert cmd.motor_cmd[i].tau == 0.0
        assert cmd.motor_cmd[i].kp == 0.0
        assert cmd.motor_cmd[i].kd == 0.0


def test_off_works_without_lowstate():
    # Off shouldn't need any state input — it's the safe zero path.
    cmd = FakeLowCmd()
    Off().compute(cmd, elapsed_s=99.0, lowstate=None)
    # No exception is the assertion; verify it set mode_pr too.
    assert cmd.mode_pr == 0


# ---- HoldPose ----------------------------------------------------------

def test_hold_pose_falls_back_to_off_when_no_state():
    cmd = FakeLowCmd()
    routine = HoldPose(target_q=[0.0] * G1_NUM_MOTOR)
    # First call with no LowState — should emit Off (safe)
    routine.compute(cmd, elapsed_s=0.0, lowstate=None)
    assert all(cmd.motor_cmd[i].mode == 0 for i in range(G1_NUM_MOTOR))


def test_hold_pose_interpolates_from_initial_to_target():
    state = FakeLowState()
    # Initial pose: every joint at 1.0 rad
    for i in range(G1_NUM_MOTOR):
        state.motor_state[i].q = 1.0
    routine = HoldPose(target_q=[0.0] * G1_NUM_MOTOR, duration_s=2.0)

    cmd = FakeLowCmd()
    # Halfway through interpolation — ratio = 0.5 → expect q = 0.5
    routine.compute(cmd, elapsed_s=1.0, lowstate=state)
    for i in range(G1_NUM_MOTOR):
        assert abs(cmd.motor_cmd[i].q - 0.5) < 1e-9
        assert cmd.motor_cmd[i].mode == 1
        assert cmd.motor_cmd[i].kp == DEFAULT_KP[i]
        assert cmd.motor_cmd[i].kd == DEFAULT_KD[i]


def test_hold_pose_clamps_ratio_after_duration():
    state = FakeLowState()
    for i in range(G1_NUM_MOTOR):
        state.motor_state[i].q = 2.0
    routine = HoldPose(target_q=[0.0] * G1_NUM_MOTOR, duration_s=1.0)

    # Capture initial pose
    cmd1 = FakeLowCmd()
    routine.compute(cmd1, elapsed_s=0.0, lowstate=state)
    # Long after duration — ratio clamps to 1.0 → q = target = 0.0
    cmd2 = FakeLowCmd()
    routine.compute(cmd2, elapsed_s=10.0, lowstate=state)
    for i in range(G1_NUM_MOTOR):
        assert cmd2.motor_cmd[i].q == 0.0


def test_hold_pose_short_target_q_pads_with_zero():
    state = FakeLowState()
    for i in range(G1_NUM_MOTOR):
        state.motor_state[i].q = 0.5
    # Only target the first 3 joints; the rest should still get padded to 0
    routine = HoldPose(target_q=[1.0, 1.0, 1.0], duration_s=1.0)

    cmd = FakeLowCmd()
    # At ratio = 1.0 (after duration) joints 0-2 → 1.0, joints 3+ → 0.0
    routine.compute(cmd, elapsed_s=10.0, lowstate=state)
    assert cmd.motor_cmd[0].q == 1.0
    assert cmd.motor_cmd[3].q == 0.0
    assert cmd.motor_cmd[G1_NUM_MOTOR - 1].q == 0.0


def test_hold_pose_custom_gains_override_defaults():
    state = FakeLowState()
    routine = HoldPose(
        target_q=[0.0] * G1_NUM_MOTOR,
        kp=[0.0] * G1_NUM_MOTOR,
        kd=[0.0] * G1_NUM_MOTOR,
    )
    cmd = FakeLowCmd()
    routine.compute(cmd, elapsed_s=0.5, lowstate=state)
    assert all(cmd.motor_cmd[i].kp == 0.0 for i in range(G1_NUM_MOTOR))
    assert all(cmd.motor_cmd[i].kd == 0.0 for i in range(G1_NUM_MOTOR))


# ---- SwingAnkles -------------------------------------------------------

def test_swing_ankles_at_t_zero_sets_ankle_q_to_zero():
    state = FakeLowState()
    for i in range(G1_NUM_MOTOR):
        state.motor_state[i].q = 0.25 * (i % 4)
    routine = SwingAnkles(cycle_s=1.0)

    cmd = FakeLowCmd()
    routine.compute(cmd, elapsed_s=0.0, lowstate=state)
    # Matches the upstream g1_low_level_example: ankle q at t=0 is set to
    # absolute sin(0)*max_amp = 0, NOT to baseline q. Non-ankle joints
    # keep their baseline (set by the routine's HoldPose-like prelude).
    for idx in (G1JointIndex.LeftAnklePitch, G1JointIndex.LeftAnkleRoll,
                G1JointIndex.RightAnklePitch, G1JointIndex.RightAnkleRoll):
        assert abs(cmd.motor_cmd[idx].q) < 1e-9
    # Non-ankle joint should still reflect baseline q
    non_ankle = 0  # LeftHipPitch
    assert abs(cmd.motor_cmd[non_ankle].q - state.motor_state[non_ankle].q) < 1e-9


def test_swing_ankles_pr_phase_oscillates():
    state = FakeLowState()
    routine = SwingAnkles(cycle_s=1.0, max_pitch_deg=30.0, max_roll_deg=10.0)

    # At t=0.25 (quarter period), sin(pi/2)=1 → ankle pitch hits max
    cmd = FakeLowCmd()
    routine.compute(cmd, elapsed_s=0.25, lowstate=state)
    expected_max_p = math.pi * 30.0 / 180.0
    assert abs(cmd.motor_cmd[G1JointIndex.LeftAnklePitch].q - expected_max_p) < 1e-6
    # In PR phase, mode_pr should be PR (0)
    assert cmd.mode_pr == 0


def test_swing_ankles_switches_to_ab_after_first_cycle():
    state = FakeLowState()
    routine = SwingAnkles(cycle_s=1.0)
    # At t=1.5 (1.0s into AB phase), mode_pr should be AB (1)
    cmd = FakeLowCmd()
    routine.compute(cmd, elapsed_s=1.5, lowstate=state)
    assert cmd.mode_pr == 1


def test_swing_ankles_tolerates_none_lowstate():
    """If LowState hasn't arrived, swing routine emits Off (baseline)."""
    routine = SwingAnkles(cycle_s=1.0)
    cmd = FakeLowCmd()
    routine.compute(cmd, elapsed_s=0.5, lowstate=None)
    # No LowState means the routine can't compute baseline q — ankle joints
    # will still get the swing target (since SwingAnkles only sets ankle q),
    # but the rest of the body should be left at the FakeLowCmd defaults
    # (zero-initialized). No crash is the main assertion.


# ---- defaults are well-formed -----------------------------------------

def test_default_gains_length_matches_motor_count():
    assert len(DEFAULT_KP) == G1_NUM_MOTOR
    assert len(DEFAULT_KD) == G1_NUM_MOTOR


def test_joint_index_aliases_match():
    # LeftAnklePitch (PR mode) and LeftAnkleB (AB mode) share index 4
    assert G1JointIndex.LeftAnklePitch == G1JointIndex.LeftAnkleB
    # LeftAnkleRoll and LeftAnkleA share index 5
    assert G1JointIndex.LeftAnkleRoll == G1JointIndex.LeftAnkleA
