"""Physics tests for MujocoG1Sim against official unitreerobotics/unitree_mujoco G1 29-DOF MJCF."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import pytest

from unitree_g1_node._lowcmd import G1JointIndex, LowCmdController, STAND_READY_POSE
from unitree_g1_node._offline_sdk import FakeLowCmd
from unitree_g1_node.client.mujoco_sim import MujocoG1Sim
from unitree_g1_node.client.types import G1FsmId

SCENE_PATH = os.environ.get("G1_MUJOCO_SCENE", "")
HAS_SCENE = bool(SCENE_PATH) and Path(SCENE_PATH).is_file()
requires_scene = pytest.mark.skipif(not HAS_SCENE, reason="G1_MUJOCO_SCENE not set to a valid scene_29dof.xml")


def test_missing_scene_path_fails_fast():
    with pytest.raises((FileNotFoundError, ValueError)):
        MujocoG1Sim("")
    with pytest.raises((FileNotFoundError, ValueError)):
        MujocoG1Sim("/nonexistent/path/to/scene_29dof.xml")


@requires_scene
def test_loads_official_g1_29dof_scene_and_publishes_lowstate():
    sim = MujocoG1Sim(SCENE_PATH, realtime=False)
    try:
        assert sim.model.nu == 29
        time.sleep(0.08)
        ls = sim.lowstate_sub.latest()
        assert ls is not None
        assert ls.mode_machine == 1
        assert len(ls.motor_state) == 29
        assert all(math.isfinite(m.q) and math.isfinite(m.dq) for m in ls.motor_state)
        assert ls.tick > 0
        assert sim.loco_client.GetFsmId() == G1FsmId.STAND_UP.value
    finally:
        sim.close()


@requires_scene
def test_loco_damp_blocks_walk_and_stand_up_move_advances_base():
    sim = MujocoG1Sim(SCENE_PATH, realtime=False)
    try:
        sim.loco_client.Damp()
        assert sim.loco_client.GetFsmId() == G1FsmId.DAMP.value
        x0 = sim.snapshot()["base_pose"]["x"]
        sim.loco_client.Move(0.4, 0.0, 0.2)
        time.sleep(0.08)
        assert abs(sim.snapshot()["base_pose"]["x"] - x0) < 1e-4

        sim.loco_client.Start()
        sim.loco_client.Move(0.4, 0.0, 0.25)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = sim.snapshot()
            if snap["base_pose"]["x"] > 0.05 and abs(snap["base_pose"]["yaw"]) > 0.02:
                break
            time.sleep(0.02)
        snap = sim.snapshot()
        assert snap["base_pose"]["x"] > 0.05
        assert abs(snap["base_pose"]["yaw"]) > 0.02

        # Damp mid-walk immediately zeroes velocity and freezes base
        sim.loco_client.Damp()
        snap_stop = sim.snapshot()
        assert snap_stop["cmd_vel"] == {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
        x_stop = snap_stop["base_pose"]["x"]
        time.sleep(0.08)
        assert abs(sim.snapshot()["base_pose"]["x"] - x_stop) < 1e-4
    finally:
        sim.close()


@requires_scene
def test_loco_wave_hand_and_shake_hand_drive_real_mujoco_arm_joints():
    sim = MujocoG1Sim(SCENE_PATH, realtime=False)
    try:
        sim.loco_client.StandUp()
        sim.loco_client.WaveHand(False)
        deadline = time.monotonic() + 2.0
        moved = False
        while time.monotonic() < deadline:
            ls = sim.lowstate_sub.latest()
            if ls is not None and ls.motor_state[G1JointIndex.RightShoulderPitch].q < -0.4:
                moved = True
                break
            time.sleep(0.02)
        assert moved, "RightShoulderPitch did not raise during WaveHand"

        sim.loco_client.ShakeHand(0)
        time.sleep(0.1)
        assert all(math.isfinite(m.q) for m in sim.lowstate_sub.latest().motor_state)
    finally:
        sim.close()


@requires_scene
def test_lowcmd_set_pose_drives_real_mujoco_joints_through_controller():
    sim = MujocoG1Sim(SCENE_PATH, realtime=False)
    ctrl = LowCmdController(
        publisher=sim.lowcmd_publisher,
        lowstate_provider=sim.lowstate_sub,
        low_cmd_factory=lambda: FakeLowCmd(),
        crc_fn=lambda _lc: 0,
        control_dt_s=0.005,
    )
    ctrl.start()
    try:
        from unitree_g1_node._lowcmd import HoldPose

        target = list(STAND_READY_POSE)
        target[G1JointIndex.LeftShoulderPitch] = -0.7
        target[G1JointIndex.LeftElbow] = 0.9
        ctrl.set_routine(HoldPose(target_q=target, duration_s=0.15))

        deadline = time.monotonic() + 2.5
        reached = False
        while time.monotonic() < deadline:
            ls = sim.lowstate_sub.latest()
            if (
                ls is not None
                and ls.motor_state[G1JointIndex.LeftShoulderPitch].q < -0.4
                and ls.motor_state[G1JointIndex.LeftElbow].q > 0.65
            ):
                reached = True
                break
            time.sleep(0.02)
        assert reached, "LowCmdController HoldPose did not drive G1 MuJoCo arm joints"
    finally:
        ctrl.stop()
        sim.close()


@requires_scene
def test_non_finite_velocity_ignored_safely_without_crashing_sim():
    sim = MujocoG1Sim(SCENE_PATH, realtime=False)
    try:
        sim.loco_client.Start()
        sim.loco_client.Move(float("nan"), 0.0, float("inf"))
        time.sleep(0.08)
        assert sim._thread.is_alive()
        snap = sim.snapshot()
        assert math.isfinite(snap["base_pose"]["x"])
        assert math.isfinite(snap["base_pose"]["yaw"])
    finally:
        sim.close()
