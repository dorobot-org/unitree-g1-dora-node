"""An in-process fake arm_sdk backend for RNC/1 R0 runs (``UNITREE_G1_BACKEND=fake``).

It never imports ``unitree_sdk2py`` and opens no DDS channel. It has the same
surface as ``DdsArmSdkBackend`` (``ramp_weight``, ``read``, ``write``,
``write_frozen``) and simulates, one step per write:

- **Waist and arms** (stream 12..22, the slots arm_sdk commands): a first-order
  approach ``q += 0.2 * (w * target + (1 - w) * stand - q)``.
- **Legs** (stream 0..11): arm_sdk never commands them, so they approach the
  stand pose, which the vendor locomotion controller holds.
- **Dex1 grippers**: normalized like the real backend (1.0 = closed, 0.0 = open),
  at most 0.18 rad of the 5.4 rad stroke per write. Like the DDS backend, a
  ``hold_grippers`` or zero-weight ``write`` leaves them where they are, and
  ``write_frozen`` always steps toward its fixed target.
- **The IMU** reads a level, still body (unit quaternion).

A tick that reads without writing continues the last command at the last
weight, as the robot does when arm_sdk goes quiet; after a hand-back that
weight is 0, so the arms settle at the stand pose.
So ``read()`` also advances one simulation step whenever nothing was written since the previous read.

The stand pose is ``_lowcmd.STAND_READY_POSE`` mapped through
``BODY_MOTOR_INDICES``, with both grippers open.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from ._arm_sdk import StreamingState
from ._lowcmd import STAND_READY_POSE
from .g1_23dof_dex1 import BODY_MOTOR_INDICES

STAND_POSE_25 = np.array([STAND_READY_POSE[motor] for motor in BODY_MOTOR_INDICES] + [0.0, 0.0], dtype=np.float32)
_ALPHA = 0.2
_GRIPPER_STEP = 0.18 / 5.4
_IMU = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.81)


class FakeArmSdkBackend:
    ramp_weight = True

    def __init__(
        self,
        *,
        drop_telemetry_after_s: float | None = None,
        fail_writes_after: int | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        utc: Callable[[], int] = time.time_ns,
    ):
        self._clock = clock
        self._utc = utc
        self._drop_at_ns = (
            None if drop_telemetry_after_s is None else clock() + int(drop_telemetry_after_s * 1e9)
        )
        self._fail_writes_after = fail_writes_after
        self._writes = 0
        self._q = STAND_POSE_25.astype(np.float64)
        self._last = (STAND_POSE_25.astype(np.float64), 0.0)  # (pose, weight) of the last write
        self._wrote_since_read = False

    def read(self) -> StreamingState | None:
        now_ns = self._clock()
        if not self._wrote_since_read:
            self._step_body(*self._last)  # no new command this tick: the last one continues
        self._wrote_since_read = False
        if self._drop_at_ns is not None and now_ns >= self._drop_at_ns:
            return None
        return StreamingState(self._q.astype(np.float32), _IMU, now_ns, self._utc())

    def write(self, pose, weight, *, hold_grippers=False) -> None:
        self._count_write()
        self._command(pose, weight)
        if weight and not hold_grippers:
            self._step_grippers(pose[23:])

    def write_frozen(self, pose, weight) -> None:
        self._count_write()
        self._command(pose, weight)
        self._step_grippers(pose[23:])

    def _count_write(self) -> None:
        if self._fail_writes_after is not None and self._writes >= self._fail_writes_after:
            raise RuntimeError("fake arm_sdk write failed (injected)")
        self._writes += 1

    def _command(self, pose, weight) -> None:
        self._last = (np.asarray(pose, dtype=np.float64).copy(), min(1.0, max(0.0, float(weight))))
        self._wrote_since_read = True
        self._step_body(*self._last)

    def _step_body(self, pose, weight) -> None:
        target = STAND_POSE_25[:23].astype(np.float64)
        target[12:23] = weight * pose[12:23] + (1.0 - weight) * target[12:23]
        self._q[:23] += _ALPHA * (target - self._q[:23])

    def _step_grippers(self, targets) -> None:
        wanted = np.clip(np.asarray(targets, dtype=np.float64), 0.0, 1.0)
        self._q[23:] += np.clip(wanted - self._q[23:], -_GRIPPER_STEP, _GRIPPER_STEP)
