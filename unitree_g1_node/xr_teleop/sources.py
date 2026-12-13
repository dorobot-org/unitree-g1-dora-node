"""Pluggable XR producers with explicit capture time and tracking quality."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .._lowcmd import STAND_READY_POSE
from ..g1_23dof_dex1 import BODY_MOTOR_INDICES, _wrist_positions
from .calibration import XrCalibration, matrix_quaternion, valid_pose_matrix
from .gestures import Gesture, _STOP_MIN_FRAMES, recognize_hands

_STANDING_ACTION = np.array([STAND_READY_POSE[i] for i in BODY_MOTOR_INDICES] + [0, 0], dtype=np.float32)
_HEAD = np.array([[0, 0, 0.42]])
_NEUTRAL_POSES = np.column_stack((
    np.vstack((_HEAD, _wrist_positions(_STANDING_ACTION))), np.tile([0, 0, 0, 1], (3, 1)),
))


@dataclass(frozen=True)
class XrFrame:
    action: np.ndarray | None
    poses: np.ndarray
    tracking_state: str
    capture_monotonic_ns: int
    capture_utc_ns: int
    gestures: tuple[Gesture, ...] = ()
    hand_capture_monotonic_ns: int | None = None


class XrSource(Protocol):
    source_id: str
    calibration: XrCalibration | None

    def sample(self, now_ns: int, utc_ns: int) -> XrFrame: ...
    def close(self) -> None: ...


class MockXrSource:
    def __init__(self, source_id="mock", scenario=None):
        self.source_id = source_id
        self.calibration = XrCalibration(f"{source_id}-neutral", np.eye(4))
        self._scenario = scenario
        self._tick = 0

    def sample(self, now_ns, utc_ns):
        phase = self._tick * 0.06
        action = _STANDING_ACTION.copy()
        action[[13, 18]] += 0.2 * np.sin(phase)
        action[[16, 21]] += 0.1 * np.sin(phase)
        poses = _NEUTRAL_POSES.copy()
        poses[1:, :3] = _wrist_positions(action)
        tracking = "LOST" if self._scenario == "lost" else "OK"
        gesture = None
        if self._scenario == "clamp":
            action[13] = 8.0
        if self._scenario == "gesture" and self._tick < 3 + _STOP_MIN_FRAMES:
            name = ("PINCH", "OPEN_PALM", "POINT_NAV")[self._tick] if self._tick < 3 else "BOTH_PALMS_STOP"
            gesture = Gesture(name, "left")
        self._tick += 1
        return XrFrame(action, poses, tracking, now_ns, utc_ns, (gesture,) if gesture else ())

    def close(self):
        pass


class KeyboardXrSource:
    """W/S left arm, I/K right arm, C/O gripper, N point, space stop."""

    def __init__(self, source_id="keyboard"):
        self.source_id = source_id
        self.calibration = XrCalibration(f"{source_id}-neutral", np.eye(4))
        self._action = _STANDING_ACTION.copy()
        self._gesture = None
        self._stop_frames_remaining = 0

    def feed(self, keys):
        arm_keys = {"w": (13, -0.05), "s": (13, 0.05), "i": (18, -0.05), "k": (18, 0.05)}
        gesture_keys = {"c": "PINCH", "o": "OPEN_PALM", "n": "POINT_NAV"}
        for key in keys.lower():
            if key in arm_keys:
                index, delta = arm_keys[key]
                self._action[index] = np.clip(self._action[index] + delta, -1.2, 1.2)
            if key == " ":
                self._stop_frames_remaining = _STOP_MIN_FRAMES
            elif key in gesture_keys:
                self._gesture = Gesture(gesture_keys[key], "left")

    def sample(self, now_ns, utc_ns):
        gesture, self._gesture = self._gesture, None
        if self._stop_frames_remaining:
            self._stop_frames_remaining -= 1
            gesture = Gesture("BOTH_PALMS_STOP")
        poses = _NEUTRAL_POSES.copy()
        poses[1:, :3] = _wrist_positions(self._action)
        return XrFrame(self._action.copy(), poses, "OK", now_ns, utc_ns, (gesture,) if gesture else ())

    def close(self):
        pass


class RecordedXrSource:
    """Replay timestamped JSONL frames in G1 coordinates at the original cadence."""

    def __init__(self, path, source_id="recorded"):
        self.source_id = source_id
        self.calibration = XrCalibration(f"{source_id}-recorded", np.eye(4))
        self._frames = []
        with Path(path).open(encoding="utf-8") as recording:
            for line in recording:
                if not line.strip():
                    continue
                row = json.loads(line)
                stamp = row["capture_monotonic_ns"]
                action = np.asarray(row["action_joint"], dtype=np.float32)
                poses = np.asarray(row["xr_pose_keypoints"], dtype=float).reshape(3, 7)
                tracking = row["tracking_state"]
                if (
                    type(stamp) is not int or action.shape != (25,)
                    or not np.isfinite(action).all() or not np.isfinite(poses).all()
                    or np.any(np.linalg.norm(poses[:, 3:], axis=1) < 1e-6)
                    or tracking not in ("OK", "DEGRADED", "LOST")
                    or (self._frames and stamp <= self._frames[-1][0])
                ):
                    raise ValueError("invalid recorded XR frame or non-increasing capture times")
                gesture = Gesture(**row["gesture"]) if row.get("gesture") else None
                self._frames.append((stamp, action, poses, tracking, gesture))
        if not self._frames:
            raise ValueError("recording has no XR frames")
        self._start_ns = None
        self._cursor = -1

    def sample(self, now_ns, utc_ns):
        if self._start_ns is None:
            self._start_ns = now_ns - self._frames[0][0]
        gestures = []
        while self._cursor + 1 < len(self._frames) and self._start_ns + self._frames[self._cursor + 1][0] <= now_ns:
            self._cursor += 1
            stamp, _, _, _, gesture = self._frames[self._cursor]
            if gesture is not None:
                gestures.append(replace(gesture, capture_monotonic_ns=self._start_ns + stamp))
        stamp, action, poses, tracking, _ = self._frames[self._cursor]
        capture = stamp + self._start_ns
        if self._cursor == len(self._frames) - 1 and now_ns - capture >= 20_000_000:
            tracking = "LOST"
        return XrFrame(action, poses, tracking, capture, utc_ns - (now_ns - capture), tuple(gestures))

    def close(self):
        pass


class UnitreeXrTeleoperateSource:
    """Receive WebXR data from Unitree xr_teleoperate's TeleVuer component."""

    calibration = None

    def __init__(self, source_id="xr_teleoperate", *, reader=None):
        self.source_id = source_id
        self._server = _start_televuer() if reader is None else None
        self._reader = self._server.snapshot if reader is None else reader
        self._poses = _NEUTRAL_POSES.copy()

    def sample(self, now_ns, utc_ns):
        head_ns, wrists_ns, matrices, hands = self._reader()
        stamp = min(head_ns, wrists_ns)
        gestures = ()
        if not stamp or now_ns - stamp > 100_000_000:
            tracking = "LOST"
        elif not all(valid_pose_matrix(matrix) for matrix in matrices):
            tracking = "DEGRADED"
        else:
            tracking = "OK"
            self._poses = np.array([
                [*matrix[:3, 3], *matrix_quaternion(matrix[:3, :3])] for matrix in matrices
            ])
            if hands is not None:
                gestures = recognize_hands(*hands, matrices[0, :3, :3])
        return XrFrame(
            None, self._poses, tracking, stamp, utc_ns - (now_ns - stamp), gestures,
            hand_capture_monotonic_ns=wrists_ns,
        )

    def close(self):
        if self._server is not None:
            self._server.close()


def _start_televuer():
    from multiprocessing import Array, Value
    import time

    try:
        from televuer import TeleVuer
    except ImportError as exc:
        raise RuntimeError("install the Unitree TeleVuer component of xr_teleoperate") from exc

    class TimestampedTeleVuer(TeleVuer):
        def __init__(self):
            # TeleVuer forks a WebXR server and registers these event handlers.
            self._head_stamp = Value("q", 0)
            self._hand_stamp = Value("q", 0)
            self._head_matrix = Array("d", 16)
            self._hand_data = Array("d", 802)
            super().__init__(use_hand_tracking=True, display_mode="pass-through")

        async def on_cam_move(self, event, session, fps=60):
            with self._head_stamp.get_lock():
                self._head_stamp.value = 0
                matrix = event.value.get("camera", {}).get("matrix")
                if matrix is not None and len(matrix) == 16:
                    self._head_matrix[:] = matrix
                    self._head_stamp.value = time.monotonic_ns()

        async def on_hand_move(self, event, session, fps=60):
            with self._hand_stamp.get_lock():
                self._hand_stamp.value = 0
                left, right = event.value.get("left"), event.value.get("right")
                if left is None or right is None or len(left) != 400 or len(right) != 400:
                    return
                pinches = [bool((event.value.get(f"{side}State") or {}).get("pinch")) for side in ("left", "right")]
                self._hand_data[:] = [*left, *right, *pinches]
                self._hand_stamp.value = time.monotonic_ns()

        def snapshot(self):
            with self._head_stamp.get_lock():
                head_stamp = self._head_stamp.value
                head = np.array(self._head_matrix).reshape(4, 4, order="F")
            with self._hand_stamp.get_lock():
                hand_stamp = self._hand_stamp.value
                data = np.array(self._hand_data)
            landmarks = data[:800].reshape(2, 25, 16)
            wrists = [hand[0].reshape(4, 4, order="F") for hand in landmarks]
            return head_stamp, hand_stamp, np.array([head, *wrists]), (landmarks[:, :, 12:15], data[800:])

    return TimestampedTeleVuer()
