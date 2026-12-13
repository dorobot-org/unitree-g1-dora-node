"""Rigid calibration from a tracked XR space to the G1 pelvis frame."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

# OpenXR right/up/back becomes G1 forward/left/up.
_OPENXR_TO_G1 = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)


def quaternion_matrix(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=float)
    norm = x*x + y*y + z*z + w*w
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("pose needs a finite nonzero quaternion")
    factor = 2 / norm
    return np.array([
        [1 - factor*(y*y + z*z), factor*(x*y - z*w), factor*(x*z + y*w)],
        [factor*(x*y + z*w), 1 - factor*(x*x + z*z), factor*(y*z - x*w)],
        [factor*(x*z - y*w), factor*(y*z + x*w), 1 - factor*(x*x + y*y)],
    ])


def matrix_quaternion(rotation):
    """Return an xyzw quaternion, stable for rotations near 180 degrees."""
    trace = np.trace(rotation)
    if trace > 0:
        w = np.sqrt(1 + trace) / 2
        result = np.array([
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
            4*w*w,
        ]) / (4*w)
    else:
        axis = int(np.argmax(np.diag(rotation)))
        second, third = (axis + 1) % 3, (axis + 2) % 3
        result = np.empty(4)
        component = np.sqrt(1 + 2*rotation[axis, axis] - trace) / 2
        result[axis] = component
        result[second] = (rotation[second, axis] + rotation[axis, second]) / (4*component)
        result[third] = (rotation[third, axis] + rotation[axis, third]) / (4*component)
        result[3] = (rotation[third, second] - rotation[second, third]) / (4*component)
    return result if result[3] >= 0 else -result


def valid_pose_matrix(matrix):
    rotation = matrix[:3, :3]
    return (
        np.isfinite(matrix).all()
        and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        and np.linalg.det(rotation) > 0
    )


@dataclass(frozen=True)
class XrCalibration:
    calibration_id: str
    T_g1_from_xr: np.ndarray
    neutral_wrists: np.ndarray | None = None

    def __post_init__(self):
        transform = np.array(self.T_g1_from_xr, dtype=float, copy=True)
        if not self.calibration_id or transform.shape != (4, 4) or not valid_pose_matrix(transform):
            raise ValueError("calibration requires an ID and a rigid 4x4 transform")
        transform.setflags(write=False)
        object.__setattr__(self, "T_g1_from_xr", transform)
        if self.neutral_wrists is not None:
            wrists = np.array(self.neutral_wrists, dtype=float, copy=True)
            if wrists.shape != (2, 7) or not np.isfinite(wrists).all():
                raise ValueError("neutral_wrists needs two finite 7D poses")
            for wrist in wrists:
                quaternion_matrix(wrist[3:])
            wrists.setflags(write=False)
            object.__setattr__(self, "neutral_wrists", wrists)

    @classmethod
    def from_neutral(cls, poses, *, calibration_id=None, openxr=True):
        poses = np.asarray(poses, dtype=float).reshape(3, 7)
        basis = _OPENXR_TO_G1 if openxr else np.eye(3)
        head = basis @ quaternion_matrix(poses[0, 3:]) @ basis.T
        heading = head[:2, 0]
        if np.linalg.norm(heading) < 1e-6:
            # A vertical gaze has no horizontal forward vector.
            heading = np.array([head[1, 1], -head[0, 1]])
        cos_yaw, sin_yaw = heading / np.linalg.norm(heading)
        inverse_yaw = np.array([[cos_yaw, sin_yaw, 0], [-sin_yaw, cos_yaw, 0], [0, 0, 1]])
        transform = np.eye(4)
        transform[:3, :3] = inverse_yaw @ basis
        transform[:3, 3] = (0, 0, 0.42) - transform[:3, :3] @ poses[0, :3]
        identifier = calibration_id or str(uuid4())
        wrists = cls(identifier, transform).transform(poses).reshape(3, 7)[1:]
        return cls(identifier, transform, wrists)

    @classmethod
    def load(cls, path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("calibration_id"), str):
            raise ValueError("invalid XR calibration YAML")
        return cls(data["calibration_id"], data.get("T_g1_from_xr"), data.get("neutral_wrists"))

    def save(self, path):
        data = {
            "calibration_id": self.calibration_id,
            "T_g1_from_xr": self.T_g1_from_xr.tolist(),
        }
        if self.neutral_wrists is not None:
            data["neutral_wrists"] = self.neutral_wrists.tolist()
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def transform(self, poses):
        poses = np.asarray(poses, dtype=float).reshape(3, 7)
        transform = self.T_g1_from_xr
        output = np.empty((3, 7), dtype=np.float32)
        output[:, :3] = poses[:, :3] @ transform[:3, :3].T + transform[:3, 3]
        for index, pose in enumerate(poses):
            output[index, 3:] = matrix_quaternion(transform[:3, :3] @ quaternion_matrix(pose[3:]))
        return output.flatten()
