"""Traceable gesture events and their frozen Dora JSON representation."""

from dataclasses import dataclass

import numpy as np

_STOP_MIN_CONFIDENCE = 0.8
_STOP_MIN_FRAMES = 3
_STOP_MAX_GAP_NS = 60_000_000


class StopGestureDebounce:
    """Confirm distinct, consecutive two-palm stop observations."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._last_ns = -1
        self._count = 0

    def observe(self, capture_ns, confidence, *, after_ns=-1):
        if capture_ns <= self._last_ns:
            return False
        if after_ns > self._last_ns or capture_ns - self._last_ns > _STOP_MAX_GAP_NS:
            self._count = 0
        self._last_ns = capture_ns
        if type(confidence) in (int, float) and _STOP_MIN_CONFIDENCE <= confidence <= 1.0:
            self._count += 1
        else:
            self._count = 0
        return self._count >= _STOP_MIN_FRAMES


@dataclass(frozen=True)
class Gesture:
    name: str
    hand: str = "right"
    confidence: float = 1.0
    direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    capture_monotonic_ns: int | None = None


class GestureMapper:
    def map(self, gesture, *, source_id, capture_monotonic_ns):
        name = gesture.name
        confidence = float(gesture.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("gesture confidence must be in [0, 1]")
        if name in ("PINCH", "OPEN_PALM"):
            if gesture.hand not in ("left", "right"):
                raise ValueError("gripper gesture needs a hand")
            target = "gripper"
            payload = {"hand": gesture.hand, "position": 1.0 if name == "PINCH" else 0.0}
        elif name == "POINT_NAV":
            direction = [float(component) for component in gesture.direction]
            if len(direction) != 3 or not np.isfinite(direction).all():
                raise ValueError("pointing gesture needs a finite XYZ direction")
            target, payload = "nav", {"direction": direction}
        elif name == "BOTH_PALMS_STOP":
            target, payload = "stop", {}
        else:
            raise ValueError(f"unknown XR gesture {name!r}")
        return {
            "gesture": name,
            "confidence": confidence,
            "target_type": target,
            "target_payload": payload,
            "capture_monotonic_ns": capture_monotonic_ns,
            "source_id": source_id,
        }


def recognize_hands(positions, pinches, head_rotation):
    """Recognize four gestures from the Unitree TeleVuer OpenXR hand frames."""
    observations = []
    for hand_index, hand in enumerate(positions):
        joints = np.asarray(hand)
        finger_bases = joints[[5, 10, 15, 20]]
        finger_tips = joints[[9, 14, 19, 24]]
        finger_midpoints = joints[[6, 11, 16, 21]]
        span = np.linalg.norm(finger_bases - joints[0], axis=1)
        extended = np.linalg.norm(finger_tips - finger_bases, axis=1) > 0.85 * span
        palm_normal = np.cross(finger_bases[0] - finger_bases[3], finger_bases[1] - joints[0])
        palm_normal *= 1 if hand_index == 0 else -1
        norm = np.linalg.norm(palm_normal)
        open_palm = bool(extended.all() and np.all(span > 0.01))
        facing_score = min(1.0, abs(float(palm_normal @ head_rotation[:, 2])) / norm) if norm > 1e-6 else 0.0
        raised = float((finger_bases[1] - joints[0]) @ head_rotation[:, 1]) > 0.015
        pointing = bool(extended[0] and not extended[1:].any() and span[0] > 0.01)
        direction = finger_tips[0] - finger_midpoints[0]
        observations.append((open_palm, facing_score if raised else 0.0, pointing, direction))

    if len(observations) == 2 and all(palm and score > 0.6 for palm, score, _, _ in observations):
        confidence = min(score for _, score, _, _ in observations)
        return (Gesture("BOTH_PALMS_STOP", confidence=confidence),)
    gestures = []
    for index, (open_palm, _, pointing, direction) in enumerate(observations):
        hand = ("left", "right")[index]
        if pinches[index]:
            gestures.append(Gesture("PINCH", hand))
        elif pointing and np.linalg.norm(direction) > 1e-6:
            gestures.append(Gesture("POINT_NAV", hand, direction=tuple(direction / np.linalg.norm(direction))))
        elif open_palm:
            gestures.append(Gesture("OPEN_PALM", hand))
    return tuple(gestures)
