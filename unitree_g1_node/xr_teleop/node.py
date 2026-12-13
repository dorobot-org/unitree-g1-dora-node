"""Dora entry point for producing the G1 XR streaming inputs."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import queue
import select
import sys
import time

import numpy as np
import pyarrow as pa

from ..g1_23dof_dex1 import DEFAULT_WORKSPACE_BOUNDS, _JOINT_MAX, _JOINT_MIN, _wrist_frames
from .calibration import XrCalibration, quaternion_matrix
from .gestures import GestureMapper, StopGestureDebounce
from .sources import (
    KeyboardXrSource,
    MockXrSource,
    RecordedXrSource,
    UnitreeXrTeleoperateSource,
    _STANDING_ACTION,
)

logger = logging.getLogger(__name__)


def _wrist_features(position, rotation):
    # Track Cartesian position and two orthogonal basis vectors. Rotation
    # receives a lower weight because each arm has only five joints.
    return np.concatenate((position, 0.10 * rotation[:, :2].ravel()))


class _WristRetargeter:
    def __init__(self):
        self._action = _STANDING_ACTION.copy()
        self._neutral = _wrist_frames(self._action)

    def solve(self, poses, calibration):
        bounds = np.array(DEFAULT_WORKSPACE_BOUNDS)
        for arm, (pose, start) in enumerate(zip(poses.reshape(3, 7)[1:], (13, 18))):
            current = slice(start, start + 5)
            xyz, rotation = pose[:3], quaternion_matrix(pose[3:])
            if calibration.neutral_wrists is not None:
                neutral_pose = calibration.neutral_wrists[arm]
                neutral_xyz, neutral_rotation = self._neutral[arm]
                xyz = neutral_xyz + (xyz - neutral_pose[:3])
                rotation = rotation @ quaternion_matrix(neutral_pose[3:]).T @ neutral_rotation
            target = _wrist_features(np.clip(xyz, bounds[:, 0], bounds[:, 1]), rotation)
            for _ in range(4):
                features = _wrist_features(*_wrist_frames(self._action)[arm])
                residual = target - features
                if np.linalg.norm(residual) < 0.002:
                    break
                jacobian = np.empty((len(features), 5))
                for axis, index in enumerate(range(start, start + 5)):
                    trial = self._action.copy()
                    trial[index] += 0.001
                    jacobian[:, axis] = (_wrist_features(*_wrist_frames(trial)[arm]) - features) / 0.001
                step = np.linalg.solve(jacobian.T @ jacobian + 0.004 * np.eye(5), jacobian.T @ residual)
                self._action[current] = np.clip(
                    self._action[current] + np.clip(step, -0.10, 0.10), _JOINT_MIN[current], _JOINT_MAX[current],
                )
        return self._action.copy()


class XrTeleopNode:
    def __init__(self, source, *, calibration_path=None, outputs=None):
        self.source = source
        self._path = Path(calibration_path) if calibration_path else None
        self._calibration = (
            XrCalibration.load(self._path) if self._path is not None and self._path.exists()
            else source.calibration
        )
        self._pending_calibration = False
        self._gesture_stopped = False
        self._stop_gesture = StopGestureDebounce()
        self._last_stop_frame_ns = -1
        self._last_hand_observation_ns = -1
        self._last_gestures = set()
        self._gripper_targets = {}
        self._mapper = GestureMapper()
        self._retargeter = _WristRetargeter()
        self._last_action = _STANDING_ACTION.copy()
        self._outputs = {"action_joint", "xr_pose_keypoints", "xr_gesture", "tracking_status"} if outputs is None else outputs

    def handle_command(self, command):
        if isinstance(command, dict) and command.get("cmd") == "calibrate_xr" and command.get("source_id") == self.source.source_id:
            self._pending_calibration = True

    def _send(self, node, port, value, metadata=None):
        if port in self._outputs:
            node.send_output(port, value, metadata)

    def tick(self, node, *, now_ns=None, utc_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        utc_ns = time.time_ns() if utc_ns is None else utc_ns
        frame = self.source.sample(now_ns, utc_ns)
        if self._pending_calibration and frame.tracking_state == "OK":
            new_calibration = XrCalibration.from_neutral(frame.poses, openxr=self.source.calibration is None)
            if self._path is not None:
                new_calibration.save(self._path)
            self._calibration = new_calibration
            self._pending_calibration = False
            self._gesture_stopped = False
            self._stop_gesture.reset()
            self._retargeter = _WristRetargeter()
        calibration = self._calibration
        tracking = frame.tracking_state
        self._observe_stop(node, frame)
        raw_poses = np.asarray(frame.poses, dtype=np.float32).flatten()
        keypoints = calibration.transform(frame.poses) if calibration else raw_poses
        gesture_keys = set()
        for gesture in frame.gestures:
            if tracking != "OK" or gesture.name == "BOTH_PALMS_STOP":
                continue
            key = (gesture.name, gesture.hand)
            gesture_keys.add(key)
            if key in self._last_gestures and gesture.capture_monotonic_ns is None:
                continue
            if gesture.name == "POINT_NAV" and calibration:
                direction = calibration.T_g1_from_xr[:3, :3] @ gesture.direction
                gesture = replace(gesture, direction=tuple(direction))
            capture = gesture.capture_monotonic_ns
            event = self._mapper.map(
                gesture, source_id=self.source.source_id,
                capture_monotonic_ns=frame.capture_monotonic_ns if capture is None else capture,
            )
            if event["target_type"] == "gripper":
                payload = event["target_payload"]
                self._gripper_targets[23 if payload["hand"] == "left" else 24] = payload["position"]
            self._send(node, "xr_gesture", pa.array([json.dumps(event)]))
        self._last_gestures = gesture_keys

        if self._gesture_stopped:
            tracking, safety_state = "LOST", "FROZEN_LOST"
        elif tracking == "OK" and calibration is None:
            tracking, safety_state = "DEGRADED", "FROZEN_LOST"
        else:
            safety_state = "ACTIVE" if tracking == "OK" else "FROZEN_LOST"

        if tracking == "OK":
            action = self._retargeter.solve(keypoints, calibration) if frame.action is None else frame.action.copy()
            for index, position in self._gripper_targets.items():
                action[index] = position
            self._last_action = action
        metadata = {
            "source_id": self.source.source_id,
            "capture_monotonic_ns": frame.capture_monotonic_ns,
            "capture_utc_ns": frame.capture_utc_ns,
            "tracking_state": tracking,
            "calibration_id": calibration.calibration_id if calibration else "",
        }
        self._send(node, "action_joint", pa.array(self._last_action, type=pa.float32()), metadata)
        self._send(node, "xr_pose_keypoints", pa.array(keypoints, type=pa.float32()), metadata)
        status = {
            "source_id": self.source.source_id,
            "tracking_state": tracking,
            "calibrated": calibration is not None,
            "calibration_id": metadata["calibration_id"],
            "safety_state": safety_state,
            "ts_ns": utc_ns,
        }
        self._send(node, "tracking_status", pa.array([json.dumps(status)]))

    def _observe_stop(self, node, frame):
        if frame.tracking_state != "OK":
            self._stop_gesture.reset()
            return
        capture_ns = frame.capture_monotonic_ns
        observation_ns = frame.hand_capture_monotonic_ns
        if observation_ns is None:
            observation_ns = capture_ns
        # Cached head or hand data must not add a second vote for the same frame.
        if capture_ns <= self._last_stop_frame_ns or observation_ns <= self._last_hand_observation_ns:
            return
        self._last_stop_frame_ns = capture_ns
        self._last_hand_observation_ns = observation_ns
        stop = next((
            gesture for gesture in frame.gestures
            if gesture.name == "BOTH_PALMS_STOP"
            and gesture.capture_monotonic_ns in (None, capture_ns)
        ), None)
        if self._stop_gesture.observe(capture_ns, stop.confidence if stop else None):
            self._gesture_stopped = True
        if stop is not None:
            event = self._mapper.map(stop, source_id=self.source.source_id, capture_monotonic_ns=capture_ns)
            self._send(node, "xr_gesture", pa.array([json.dumps(event)]))


def _read_command(value):
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        logger.warning("ignoring malformed recorder command")
        return None


@contextmanager
def _terminal_keyboard():
    if not sys.stdin.isatty():
        yield lambda: ""
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield lambda: os.read(fd, 32).decode(errors="ignore") if select.select([fd], [], [], 0)[0] else ""
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("mock", "keyboard", "recorded", "xr_teleoperate"), default="mock")
    parser.add_argument("--source-id")
    parser.add_argument("--scenario", choices=("lost", "clamp", "gesture"))
    parser.add_argument("--recording", type=Path, help="timestamped JSONL input for --source recorded")
    parser.add_argument("--calibration", type=Path, help="YAML calibration to load and update")
    parser.add_argument("--device-id", help="subscribe to this device's Zenoh recorder commands")
    parser.add_argument("--zenoh-config", type=Path)
    args = parser.parse_args()

    from dora import Node

    source_id = args.source_id or args.source
    with ExitStack() as stack:
        if args.source == "recorded":
            if args.recording is None:
                parser.error("--source recorded requires --recording")
            source = RecordedXrSource(args.recording, source_id)
        elif args.source == "keyboard":
            source = KeyboardXrSource(source_id)
        elif args.source == "xr_teleoperate":
            source = UnitreeXrTeleoperateSource(source_id)
        else:
            source = MockXrSource(source_id, args.scenario)
        stack.callback(source.close)
        commands = queue.SimpleQueue()
        if args.device_id:
            import zenoh

            config = zenoh.Config.from_file(str(args.zenoh_config)) if args.zenoh_config else zenoh.Config()
            session = stack.enter_context(zenoh.open(config))
            subscriber = session.declare_subscriber(
                f"dorobot/{args.device_id}/recorder/cmd",
                lambda sample: commands.put(_read_command(sample.payload.to_bytes())),
            )
            stack.callback(subscriber.undeclare)
        node = Node()
        implementation = XrTeleopNode(
            source, calibration_path=args.calibration, outputs=set(node.node_config().get("outputs", ())),
        )
        read_keys = stack.enter_context(_terminal_keyboard()) if isinstance(source, KeyboardXrSource) else None
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            port = event["id"]
            if port == "tick":
                while not commands.empty():
                    implementation.handle_command(commands.get_nowait())
                if read_keys:
                    source.feed(read_keys())
                implementation.tick(node)
            elif port == "recorder_cmd":
                implementation.handle_command(_read_command(event["value"][0].as_py()))
            elif port == "keyboard" and isinstance(source, KeyboardXrSource):
                source.feed(event["value"][0].as_py())


if __name__ == "__main__":
    main()
