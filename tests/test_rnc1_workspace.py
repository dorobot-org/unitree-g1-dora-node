"""RNC/1 and the wrist workspace box (P5 final review C1).

The robot may stand with a wrist slightly below the hip plane; the box's floor lies below any reachable wrist.
Each wrist is judged against the box grown to contain where its command is now, so one wrist never refuses
the other arm's step. A refused step is logged at most once a second and counted in ``limits``.
"""

import logging

import numpy as np
import pytest

from test_rnc1_fake_backend import FakeRig
from test_rnc1_mode import Rig, action, request
from unitree_g1_node import _fake_backend
from unitree_g1_node.g1_23dof_dex1 import DEFAULT_WORKSPACE_BOUNDS, _wrist_positions


def arm_pose(pitch, roll, elbow, right=None):
    pose = np.zeros(25, dtype=np.float32)
    pose[13:18] = [pitch, roll, 0.0, elbow, 0.0]
    right = (pitch, roll, elbow) if right is None else right
    pose[18:23] = [right[0], -right[1], 0.0, right[2], 0.0]
    return pose


HANGING = arm_pose(0.0, 0.16, 1.5)  # both wrists about 5 mm below the hip plane


@pytest.mark.parametrize("pose", [HANGING, arm_pose(0.3, 0.25, 0.97)], ids=["hanging", "low"])
def test_a_stand_pose_below_the_hip_plane_follows_from_the_first_step(monkeypatch, pose):
    monkeypatch.setattr(_fake_backend, "STAND_POSE_25", pose.copy())
    rig = FakeRig()
    rig.tick(10)
    start = rig.joints()
    assert (_wrist_positions(start.astype(float))[:, 2] < 0).all()
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    assert rig.status["grant_id"] == "g-1"
    target = start.copy()
    target[[16, 21]] -= 0.4  # both forearms up
    action(rig, "g-1", target)
    rig.tick()
    status = rig.status
    assert status["state"] == "RUNNING"
    assert rig.node._controller.holding  # the overlay took the arms on the first action
    for _ in range(60):
        action(rig, "g-1", target)
        rig.tick()
    np.testing.assert_allclose(rig.joints()[[16, 21]], target[[16, 21]], atol=0.005)
    assert rig.status["limits"]["workspace_refusals"] == 0


def _outward(pose):
    """``pose`` with the left wrist taken out of the box behind the torso, the right forearm stretched."""
    target = pose.copy()
    target[13] = 1.3
    target[21] = 0.0
    return target


def test_a_refused_step_holds_only_that_arm_counts_and_logs_once_a_second(caplog):
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)  # both wrists inside, 4 cm in front of the back face
    rig.grant("g-1")
    rig.follow("g-1", 3, target=rig.arm.pose.copy())
    assert rig.status["state"] == "RUNNING"
    caplog.clear()
    target = _outward(rig.arm.pose)
    with caplog.at_level(logging.WARNING, logger="unitree_g1_node.rnc1"):
        rig.follow("g-1", 100, target=target)  # 2 s
    written = rig.writes[-1][0]
    left_x = _wrist_positions(written.astype(float))[0, 0]
    assert DEFAULT_WORKSPACE_BOUNDS[0][0] - 1e-6 <= left_x  # the left wrist stopped at the back face
    assert written[21] == pytest.approx(target[21], abs=1e-6)  # the right arm got where it was sent
    status = rig.status
    assert status["state"] == "RUNNING"
    refusals = status["limits"]["workspace_refusals"]
    assert 90 <= refusals <= 100  # every tick once the left wrist reached the face
    lines = [r for r in caplog.records if "workspace" in r.getMessage()]
    assert 2 <= len(lines) <= 3  # at most once a second
    assert lines[0].levelno == logging.WARNING
    assert "left arm" in lines[0].getMessage()


def test_both_arms_refused_before_the_first_write_start_nothing_and_are_counted(caplog):
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.95, 0.0, 0.3)  # both wrists just behind the back face
    rig.grant("g-1")
    target = rig.arm.pose.copy()
    target[[13, 18]] = 1.3  # both further out
    with caplog.at_level(logging.WARNING, logger="unitree_g1_node.rnc1"):
        rig.follow("g-1", 5, target=target)
    status = rig.status
    assert (status["state"], rig.writes) == ("HOLDING", [])  # as before: a refused step never takes the arm
    assert status["limits"]["workspace_refusals"] == 5
    assert "both arms" in caplog.text


def test_the_refusal_count_alone_does_not_force_a_status():
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.follow("g-1", 3, target=rig.arm.pose.copy())
    before = len(rig.statuses())
    rig.follow("g-1", 5, target=_outward(rig.arm.pose))  # 100 ms, less than the 200 ms period
    assert rig.status["limits"]["workspace_refusals"] > 0
    assert len(rig.statuses()) - before <= 1
