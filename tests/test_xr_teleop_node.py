import json

import numpy as np
import pyarrow as pa
import pytest

from unitree_g1_node.xr_teleop.calibration import XrCalibration
from unitree_g1_node.xr_teleop.gestures import Gesture, GestureMapper
from unitree_g1_node.xr_teleop.node import XrTeleopNode
from unitree_g1_node.xr_teleop.sources import (
    KeyboardXrSource, MockXrSource, RecordedXrSource, UnitreeXrTeleoperateSource,
)

from tests.test_streaming_teleop import Output


def test_mock_50hz_exact_wire_schema():
    node = XrTeleopNode(MockXrSource())
    out = Output()
    for tick in range(50):
        now = 1_000_000_000 + tick * 20_000_000
        node.tick(out, now_ns=now, utc_ns=now + 123)
        for port, count in (("action_joint", 25), ("xr_pose_keypoints", 21)):
            values, metadata = out.events[port]
            assert values.type == pa.float32() and len(values) == count
            assert metadata == {
                "source_id": "mock", "capture_monotonic_ns": now,
                "capture_utc_ns": now + 123, "tracking_state": "OK",
                "calibration_id": "mock-neutral",
            }
        assert out.payload("tracking_status") == {
            "source_id": "mock", "tracking_state": "OK", "calibrated": True,
            "calibration_id": "mock-neutral", "safety_state": "ACTIVE", "ts_ns": now,
        }


def test_calibration_neutral_pose_round_trips_and_applies_rigid_transform(tmp_path):
    keypoints = np.array([
        [2, 1, 0, 0, 0, 0, 1],
        [3, 1, 0, 0, 0, 0, 1],
        [2, 1, 1, 0, 0, 0, 1],
    ], dtype=float)
    calibration = XrCalibration.from_neutral(keypoints, calibration_id="workspace")
    path = tmp_path / "calibration.yml"
    calibration.save(path)
    loaded = XrCalibration.load(path)
    assert loaded.calibration_id == "workspace"
    assert loaded.transform(keypoints).dtype == np.float32
    transformed = loaded.transform(keypoints).reshape(3, 7)
    np.testing.assert_allclose(transformed[0, :3], [0, 0, 0.42])
    np.testing.assert_allclose(transformed[1, :3] - transformed[0, :3], [0, -1, 0])
    np.testing.assert_allclose(transformed[2, :3] - transformed[0, :3], [-1, 0, 0])


@pytest.mark.parametrize(("name", "target", "payload"), [
    ("PINCH", "gripper", {"hand": "left", "position": 1.0}),
    ("OPEN_PALM", "gripper", {"hand": "left", "position": 0.0}),
    ("POINT_NAV", "nav", {"direction": [1.0, 0.0, 0.0]}),
    ("BOTH_PALMS_STOP", "stop", {}),
])
def test_gesture_mapping_exact_json(name, target, payload):
    mapped = GestureMapper().map(
        Gesture(name, hand="left", direction=(1, 0, 0)), source_id="xr", capture_monotonic_ns=42,
    )
    assert mapped == {
        "gesture": name, "confidence": 1.0, "target_type": target,
        "target_payload": payload, "source_id": "xr", "capture_monotonic_ns": 42,
    }


def test_mock_faults_and_stop_latch():
    out = Output()
    node = XrTeleopNode(MockXrSource(scenario="gesture"))
    node.tick(out, now_ns=100, utc_ns=200)
    assert out.events["action_joint"][0][23].as_py() == 1.0
    for index in range(1, 4):
        node.tick(out, now_ns=100 + 20_000_000 * index, utc_ns=200 + 20_000_000 * index)
    assert out.payload("xr_gesture")["gesture"] == "BOTH_PALMS_STOP"
    assert out.payload("tracking_status")["safety_state"] == "ESTOPPED"
    assert out.events["action_joint"][1]["tracking_state"] == "LOST"
    node.tick(out, now_ns=90_000_000, utc_ns=90_000_100)
    assert out.payload("tracking_status")["safety_state"] == "ESTOPPED"

    for scenario, tracking in (("lost", "LOST"), ("clamp", "OK")):
        node = XrTeleopNode(MockXrSource(scenario=scenario))
        node.tick(out, now_ns=100, utc_ns=200)
        assert out.events["action_joint"][1]["tracking_state"] == tracking
        if scenario == "clamp":
            assert out.events["action_joint"][0][13].as_py() > 3


def test_source_filtered_calibrate_command_saves_yaml(tmp_path):
    path = tmp_path / "calibration.yml"
    node = XrTeleopNode(MockXrSource(), calibration_path=path)
    out = Output()
    node.handle_command({"cmd": "calibrate_xr", "source_id": "other"})
    node.tick(out, now_ns=100, utc_ns=200)
    assert not path.exists()
    node.handle_command({"cmd": "calibrate_xr", "source_id": "mock"})
    node.tick(out, now_ns=120, utc_ns=220)
    assert XrCalibration.load(path).calibration_id == out.payload("tracking_status")["calibration_id"]


def test_recorded_frames_honor_cadence_and_stop_at_end(tmp_path):
    path = tmp_path / "trace.jsonl"
    reference = MockXrSource().sample(0, 0)
    path.write_text("\n".join(json.dumps({
        "capture_monotonic_ns": 100 + 20_000_000 * index,
        "tracking_state": "OK",
        "action_joint": [float(index)] * 25,
        "xr_pose_keypoints": reference.poses.flatten().tolist(),
    }) for index in range(2)))
    source = RecordedXrSource(path)
    assert source.sample(500, 700).action[0] == 0
    assert source.sample(501, 701).capture_monotonic_ns == 500
    assert source.sample(20_000_500, 20_000_700).action[0] == 1
    assert source.sample(60_000_500, 60_000_700).tracking_state == "LOST"


def test_keyboard_maps_arm_and_gripper_keys():
    source = KeyboardXrSource()
    first = source.sample(0, 0)
    source.feed("w")
    source.feed("c")
    second = source.sample(1, 1)
    assert second.action[13] != first.action[13]
    assert second.gestures[0].name == "PINCH"


def test_webxr_requires_fresh_head_and_both_wrist_poses():
    matrices = np.repeat(np.eye(4)[None, :, :], 3, axis=0)
    source = UnitreeXrTeleoperateSource(reader=lambda: (100, 100, matrices, None))
    assert source.sample(100, 100).tracking_state == "OK"
    assert source.sample(110_000_100, 110_000_100).tracking_state == "LOST"
    matrices[1] = 0
    assert source.sample(100, 100).tracking_state == "DEGRADED"


def test_left_open_hand_does_not_hide_right_pinch():
    from unitree_g1_node.xr_teleop.gestures import recognize_hands

    hands = np.zeros((2, 25, 3))
    hands[0, [5, 10, 15, 20]] = [[-0.03, 0.05, 0], [-0.01, 0.05, 0], [0.01, 0.05, 0], [0.03, 0.05, 0]]
    hands[0, [9, 14, 19, 24]] = hands[0, [5, 10, 15, 20]] + [0, 0.07, 0]
    gestures = recognize_hands(hands, [False, True], np.eye(3))
    assert {(event.name, event.hand) for event in gestures} == {("OPEN_PALM", "left"), ("PINCH", "right")}


def test_recorded_stop_survives_skipped_frame_and_lost_tracking(tmp_path):
    path = tmp_path / "stop.jsonl"
    reference = MockXrSource().sample(0, 0)
    rows = [{
        "capture_monotonic_ns": 20_000_000 * index,
        "tracking_state": "LOST" if index == 2 else "OK",
        "action_joint": reference.action.tolist(),
        "xr_pose_keypoints": reference.poses.flatten().tolist(),
    } for index in range(3)]
    rows[1]["gesture"] = {"name": "BOTH_PALMS_STOP"}
    path.write_text("\n".join(json.dumps(row) for row in rows))
    node = XrTeleopNode(RecordedXrSource(path))
    out = Output()
    node.tick(out, now_ns=100_000_000, utc_ns=200_000_000)
    node.tick(out, now_ns=150_000_000, utc_ns=250_000_000)
    assert out.payload("xr_gesture")["capture_monotonic_ns"] == 120_000_000
    assert out.payload("tracking_status")["safety_state"] == "ESTOPPED"
