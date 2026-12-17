"""RNC/1 mode of the G1 driver.

Selected with ``UNITREE_G1_RNC1=1``. The node publishes ``robot_status``,
requires an explicit backend, re-reads the device id, and owns the control
epoch: grants (``mode: "arm_sdk"``), revoke, gate takeover (``claim``) and the
explicit hand-back (``mode: None``). Every request is bound to the epoch it was
issued in, and an accepted event adds exactly one to the epoch.

Stops never fall back to a vendor locomotion stop: an ``estop`` freezes the
arm overlay at the pose measured when it latched, at the last written weight.
With an idle overlay (``mode`` None and no command held) it only latches:
nothing is frozen and nothing is written.
The freeze is confirmed only once its first ``write_frozen`` has returned. A
freeze that cannot be confirmed, a failed write, a 1.5 s telemetry loss or a
device change is a FAULT: nothing more is written. The driver never leaves FAULT
on its own; an operator stop carrying the current ``recover_token`` re-confirms
a fresh freeze, after which the normal ``release`` applies.

On the hardware backend the robot's motion mode (the FSM id) must stay in the
allowlist while the arm overlay is in use: following, holding, frozen after a stop
or ramping out. When the robot leaves it, for example because the spotter damps it
with the remote, the driver enters FAULT ``fsm_left_allowlist:<id>`` and writes
nothing more. It only stops sending: it does not take the weight back to 0, so the
robot may go on executing the last message. The mode is watched during another FAULT
as well (the overlay was in use before it): a robot damped while the cable was out
turns that FAULT into ``fsm_left_allowlist:<id>``. That fault is never recoverable by
a stop, also once the robot is back in an allowed mode: no ``recover_token`` is ever
offered, and only a restart of the dataflow ends it (ruling F-a), because a
re-confirming freeze would write to a robot that somebody has just damped. Recovery
from any other hardware fault needs an allowed id read at most 1 s ago, because the
re-confirming freeze is a write. The id is read every 0.5 s, so the reaction takes up
to about 0.5 s plus the duration of the RPC, and a mode that was left and re-entered
between two readings, or while the id could not be read, is not noticed. An id that
cannot be read is logged but is no FAULT: one failed RPC must not end the commands.

While following, a step that would take a wrist out of the workspace box (or further out) holds that arm
where it is; the other arm still moves (``SafetyGuard``). Each such step is counted in
``limits.workspace_refusals`` and logged at most once a second.

Every latch, and every change of its ``estop_id`` while latched, gets a new
driver-minted ``latch_id``, reported in ``robot_status``. A release must name
both the current ``estop_id`` and the current ``latch_id``, so a release sent
before a (re-)latch can never clear it, even when the estop id is replayed.

Stop on Grip release (design stop-on-release r4 + r4.1 + r4.2, ``release_stop``): each grant has a release
session. Phase (i) runs on every frame of the grant on receipt and only ever stops an arm; phase (ii) runs on the
frame a tick adopted and is the only way back to following. A released arm decelerates under §4.3's law, judged
by decide times (the tick's start), then holds where it stopped; the other arm follows as before. Each candidate
command still passes the ``SafetyGuard``: an arm it changes is held there at once (``limit`` or ``workspace``).
A ``legacy`` session behaves as before this design.
"""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import time
import uuid
from collections import OrderedDict
from typing import Callable, NamedTuple

import numpy as np
import pyarrow as pa

from . import release_stop as _rs
from ._fsm_reader import FsmSample
from ._identity import device_identity
from .g1_23dof_dex1 import JOINT_MAX_25, JOINT_MIN_25, SafetyGuard
from .release_stop import (
    ARM_JOINTS,
    ARMS,
    FOLLOW,
    HELD,
    INIT,
    REFUSED,
    STOPPING,
    Key,
    ReleaseSession,
)

logger = logging.getLogger("unitree_g1_node.rnc1")

_STATUS_INTERVAL_NS = 200_000_000
_IDENTITY_INTERVAL_NS = 1_000_000_000
_MAX_DELTA_CEILING = 0.08
_MS = 1_000_000
_ACTION_MAX_AGE_NS = 100 * _MS
_MAX_FUTURE_SKEW_NS = 50 * _MS
_MODE_TTL_NS = 2000 * _MS
_FSM_MAX_AGE_NS = 1000 * _MS
# One 50 Hz tick. On every tick that follows an accepted action the ramp-in clock
# advances by the time since the last write, at most this, so holds keep the
# arm_sdk weight constant; the ramp-out is paced the same way (ruling F-v).
_RAMP_STEP_NS = 20 * _MS
_RECENT_IDS = 64
# Stop and release ids are remembered longer (FIFO), as defence in depth. Eviction
# still lets a replayed estop more than this many stop ids old count as new and, while
# latched, name the latch. That mints a new latch id, so no release sent before the
# replay can clear it: releases are bound to the driver-minted latch id.
_ID_HISTORY = 1024
_TELEMETRY_GRACE_NS = 1500 * _MS
_RECOVER_FRESH_NS = 500 * _MS
_ERROR_LOG_INTERVAL_NS = 5000 * _MS
_WORKSPACE_LOG_INTERVAL_NS = 1000 * _MS
# Bounds for the fake backend's fault injection (a week; a billion writes).
_FAKE_DROP_MAX_S = 7 * 24 * 3600.0
_FAKE_FAIL_WRITES_MAX = 1_000_000_000
# Never recoverable, like an init fault: the device under the driver is not the one it froze.
_DEVICE_CHANGED = "device_changed"
_VOLATILE_KEYS = frozenset({"ts_ns", "device_age_ms"})
# Counters ride along with the next status; they never force one.
_COUNTERS = ("clamp_ticks", "workspace_refusals", "release_stops", "release_refusals", "release_malformed",
             "release_stale")
# A STOPPING arm whose written joints differ from the law's by more than this was changed by the guard.
_GUARD_CHANGED_RAD = 1e-6
_IGNORED_PORTS = frozenset({"cmd_request", "xr_gesture"})
_HANDLED_PORTS = frozenset(
    {"tick", "action_joint", "estop", "release", "mode", "revoke", "claim"}
)


class _Action(NamedTuple):
    target: np.ndarray
    capture_ns: int  # capture_monotonic_ns: actions age from capture, not receipt
    # In an `on` release session, the frame's clutch and per-arm keys, kept for phase (ii) (§4.2 step 7).
    clutch: tuple[int, int] | None = None
    key: tuple[Key, Key] | None = None


class _RecentIds:
    """The most recent ``size`` ids (with an optional result each), in first-seen order."""

    def __init__(self, size: int):
        self._size = size
        self._items: OrderedDict[str, str | None] = OrderedDict()

    def __contains__(self, item: str) -> bool:
        return item in self._items

    def result(self, item: str) -> str | None:
        return self._items.get(item)

    def add(self, item: str, result: str | None = None) -> None:
        self._items[item] = result
        while len(self._items) > self._size:
            self._items.popitem(last=False)


def _json_object(event: dict) -> dict | None:
    """Decode the gate's wire form: one JSON object string in a length-1 array."""
    try:
        value = event.get("value")
        raw = value[0].as_py() if value is not None and len(value) == 1 else None
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except Exception:  # noqa: BLE001
        return None
    return parsed if isinstance(parsed, dict) else None


def _valid_id(message: dict | None) -> str | None:
    item = None if message is None else message.get("id")
    return item if isinstance(item, str) and item.strip() else None


def _is_int(value) -> bool:
    return type(value) is int


def _mode_fields_valid(message: dict) -> bool:
    return (
        "mode" in message and message["mode"] in ("arm_sdk", None)
        and _is_int(message.get("epoch"))
        and isinstance(message.get("boot_id"), str)
        and _is_int(message.get("issued_ns"))
    )


def _without_clock_offset(view: dict) -> dict:
    """``view`` without the stops' ``mono_to_utc_ns``, which moves with every reading of the two clocks."""
    arms = view.get("arms")
    if not arms:
        return view
    return {**view, "arms": [
        {**arm, "stop": None if arm["stop"] is None else {
            k: v for k, v in arm["stop"].items() if k != "mono_to_utc_ns"
        }} for arm in arms
    ]}


def _action_valid(metadata: dict, value) -> bool:
    """The vendor stream's frame rules (node.py ``_on_action_joint``), without the lease."""
    source = metadata.get("source_id")
    return (
        isinstance(source, str) and bool(source)
        and isinstance(metadata.get("calibration_id"), str)
        and metadata.get("tracking_state") in ("OK", "DEGRADED", "LOST")
        and _is_int(metadata.get("capture_monotonic_ns"))
        and _is_int(metadata.get("capture_utc_ns"))
        and isinstance(value, pa.Array) and value.type == pa.float32()
        and len(value) == 25 and not value.null_count
    )


class Rnc1G1Node:
    def __init__(
        self,
        *,
        controller,
        backend_kind: str | None,
        identity: Callable[[], str | None],
        fsm_sample: Callable[[], FsmSample | None] | None,
        fsm_allowlist: frozenset[int],
        max_delta_rad: float = _MAX_DELTA_CEILING,
        init_fault: str | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        utc: Callable[[], int] = time.time_ns,
        on_close: Callable[[], None] | None = None,
    ):
        self._controller = controller
        if controller is not None:
            controller.on_written = self._wrote
        self._on_close = on_close
        self._backend = backend_kind
        self._identity = identity
        self._fsm_sample = fsm_sample
        self._fsm_allowlist = frozenset(fsm_allowlist)
        self._max_delta_rad = max_delta_rad
        self._clock = clock
        self._utc = utc
        self._boot_id = str(uuid.uuid4())
        self._now_ns = clock()

        self._fault = init_fault
        # init faults and device changes are never recoverable.
        self._fault_recoverable = init_fault is None
        self._freeze: str | None = None  # None, "unconfirmed" or "confirmed"
        self._recover_token: str | None = None
        self._estopped = False
        self._estop_id: str | None = None
        self._estop_reason: str | None = None
        # Minted on every latch and every latch id change; a release must name it.
        self._latch_id: str | None = None
        self._estop_ids = _RecentIds(_ID_HISTORY)
        # Stops that already had an effective release, and every valid release id seen.
        self._released_estop_ids = _RecentIds(_ID_HISTORY)
        self._release_ids = _RecentIds(_ID_HISTORY)
        self._release_id: str | None = None
        self._epoch = 0
        self._clamp_ticks = 0
        # Steps the workspace box held back, one arm or both (P5 final review C1); logged at most once a second.
        self._workspace_refusals = 0
        self._next_workspace_log_ns: int | None = None

        self._mode: str | None = None
        self._mode_id: str | None = None
        self._mode_reject: dict | None = None
        self._grant_id: str | None = None
        self._claim_id: str | None = None
        self._handback_id: str | None = None
        self._mode_results = _RecentIds(_RECENT_IDS)
        self._claims = _RecentIds(_RECENT_IDS)

        self._guard: SafetyGuard | None = None
        self._pending: _Action | None = None
        self._last_capture_ns = 0
        self._release_floor_ns = 0
        # The capture time of the last action that was actually applied.
        self._last_applied_ns: int | None = None
        self._ramp_ns = 0
        # When the last write reached the backend (hold, frozen and ramp writes included); None before the first.
        self._last_write_ns: int | None = None
        # The last write's decide time (its event's clock at the start), command and budget, and the command
        # written before it: the stop law's T_d' and v0 (§4.3). Cleared when the overlay is let go.
        self._last_decide_ns: int | None = None
        self._written: np.ndarray | None = None
        self._prev_written: np.ndarray | None = None
        self._last_budget_ns = 0

        # The current grant's release session (None without a grant), each arm's last followed target, the stops
        # counted by grants already dropped, and the arms of a dropped grant whose stop is still to be published.
        self._release: ReleaseSession | None = None
        self._arm_targets: list[np.ndarray | None] = [None, None]
        self._release_counts = {"stops": 0, "refusals": 0, "malformed": 0, "stale": 0}
        self._dropped_arms: list[dict] | None = None
        self._send_output = None

        self._device_id: str | None = None
        self._device_seen_ns: int | None = None
        self._next_identity_ns: int | None = None

        self._last_telemetry_ns = 0
        self._last_fresh_ns = self._now_ns  # the dropout grace counts from construction
        self._fresh_since_ns: int | None = None
        self._next_telemetry_error_ns: int | None = None
        self._next_fsm_error_ns: int | None = None
        self._fsm_unreadable = False  # already logged for the current episode
        # The robot left the allowed motion mode with the overlay in use: FAULT until a restart (ruling F-a).
        self._left_allowed_mode = False
        self._last_status_key: str | None = None
        self._next_status_ns: int | None = None

    def close(self) -> None:
        """Stop background helpers (the hardware FSM poller). Writes nothing."""
        on_close, self._on_close = self._on_close, None
        if on_close is not None:
            on_close()

    # -- status -----------------------------------------------------------

    @property
    def state(self) -> str:
        if self._fault is not None:
            return "FAULT"
        if self._estopped:
            return "ESTOPPED"
        if (
            self._mode == "arm_sdk" and self._grant_id is not None
            and self._last_applied_ns is not None
            and self._now_ns - self._last_applied_ns <= _ACTION_MAX_AGE_NS
        ):
            return "RUNNING"
        return "HOLDING"

    def status(self) -> dict:
        age_ms = (
            None if self._device_seen_ns is None
            else max(0, (self._now_ns - self._device_seen_ns) // 1_000_000)
        )
        status = {
            "state": self.state,
            "mode": self._mode,
            "mode_id": self._mode_id,
            "mode_reject": self._mode_reject,
            "grant_id": self._grant_id,
            "epoch": self._epoch,
            "claim_id": self._claim_id,
            "recover_token": self._recover_token,
            "estop_id": self._estop_id,
            "latch_id": self._latch_id if self._estopped else None,
            "release_id": self._release_id,
            "estop_reason": self._estop_reason,
            "fault": self._fault,
            "recoverable": self._recover_token is not None,
            "freeze": self._freeze,
            "backend": self._backend,
            "device_id": self._device_id,
            "device_age_ms": age_ms,
            "boot_id": self._boot_id,
            "limits": {
                "max_delta_rad": self._max_delta_rad,
                "fsm_allowlist": sorted(self._fsm_allowlist),
                "clamp_ticks": self._clamp_ticks,
                "workspace_refusals": self._workspace_refusals,
            },
            "ts_ns": self._utc(),
        }
        status.update(self._release_fields())
        release = self._release
        for name, total in self._release_counts.items():
            status["limits"][f"release_{name}"] = total + (0 if release is None else getattr(release, name))
        return status

    def _release_fields(self) -> dict:
        """§4.1/§4.2: the capability, the grant's session and its two arms. Without a grant the mode is null and
        the arms are those of a grant dropped while an arm was stopping, until that status went out once."""
        release = self._release
        if release is None:
            return {
                "release_hold": dict(_rs.CAPABILITY), "release_mode": None, "release_mode_reason": None,
                "arms": self._dropped_arms,
            }
        return {
            "release_hold": dict(_rs.CAPABILITY), "release_mode": release.mode,
            "release_mode_reason": release.reason, "arms": self._arms_view(release),
        }

    def _arms_view(self, release: ReleaseSession) -> list[dict]:
        mono_to_utc_ns = self._utc() - self._clock()
        return [
            {
                "state": arm.state, "gen": arm.key[0], "release_seq": arm.key[1],
                "held": None if arm.held is None else [float(value) for value in arm.held],
                "stop": None if arm.stop is None else arm.stop.as_status(mono_to_utc_ns),
            }
            for arm in release.arms
        ]

    def _release_key(self) -> str:
        """What of the release fields forces a status: everything but the clock offset and the counters."""
        return json.dumps(_without_clock_offset(self._release_fields()), sort_keys=True)

    def _publish_status(self, send_output, now_ns: int, *, force: bool = False) -> None:
        status = self.status()
        key_view = _without_clock_offset({k: v for k, v in status.items() if k not in _VOLATILE_KEYS})
        # The counters ride along with the next status; they never force one.
        key_view["limits"] = {k: v for k, v in status["limits"].items() if k not in _COUNTERS}
        key = json.dumps(key_view, sort_keys=True)
        due = self._next_status_ns is None or now_ns >= self._next_status_ns
        # A stop dropped with its grant is published once (R5), even if nothing else changed.
        if not (force or due or key != self._last_status_key or self._dropped_arms is not None):
            return
        self._last_status_key = key
        self._next_status_ns = now_ns + _STATUS_INTERVAL_NS
        self._dropped_arms = None
        send_output("robot_status", pa.array([json.dumps(status)]), None)

    # -- events -----------------------------------------------------------

    def on_event(self, event: dict, send_output) -> None:
        if event.get("type") != "INPUT":
            return
        port = event.get("id")
        if port in _IGNORED_PORTS or port not in _HANDLED_PORTS:
            return
        now_ns = self._clock()
        if port == "tick":
            self.tick(now_ns, send_output)
            return
        self._now_ns = now_ns
        self._send_output = send_output
        if port == "action_joint":
            # Accepted actions are applied, and their status published, on the next tick. A frame that changed
            # the release session or an arm (a latch on receipt) is published at once (§4.2).
            before = self._release_key()
            self._on_action(event, now_ns)
            if self._release_key() != before:
                self._publish_status(send_output, now_ns)
            return
        message = _json_object(event)
        resend = False
        if port == "estop":
            self._on_estop(message)
        elif port == "release":
            self._on_release(message, now_ns)
        elif port == "mode":
            resend = self._on_mode(message, now_ns)
        elif port == "revoke":
            self._on_revoke(message)
        elif port == "claim":
            self._on_claim(message)
        self._publish_status(send_output, now_ns, force=resend)

    def tick(self, now_ns: int, send_output) -> None:
        self._now_ns = now_ns
        self._send_output = send_output
        self._read_identity(now_ns)
        self._watch_motion_mode(now_ns)  # before anything is written in this tick
        telemetry = self._read_telemetry()
        self._track_telemetry(now_ns, telemetry)
        self._actuate(now_ns, telemetry)
        self._publish_telemetry(send_output, telemetry)
        self._publish_status(send_output, now_ns)

    # -- epoch, grant and stop bookkeeping -------------------------------------

    def _bump_epoch(self) -> None:
        self._epoch += 1

    def _drop_grant(self) -> None:
        """Stop following the current grant. The caller accounts for the epoch.

        Its release session goes with it: a stop still decelerating ends ``dropped``, and the arms are published
        once more before anything replaces them (R5); the arm holds where the last write left it. So do the last
        writes' steps: a later grant's latch never takes its v0 from this grant's motion."""
        release, self._release = self._release, None
        self._arm_targets = [None, None]
        self._forget_writes()
        if release is not None:
            for name in self._release_counts:
                self._release_counts[name] += getattr(release, name)
            dropped = False
            for arm in release.arms:
                if arm.state == STOPPING and arm.stop is not None and arm.stop.end is None:
                    arm.stop.end = "dropped"
                    dropped = True
            if dropped:
                self._dropped_arms = self._arms_view(release)
        self._grant_id = None
        self._guard = None
        self._pending = None
        self._last_applied_ns = None

    def _interrupt_handback(self, reason: str) -> None:
        """A stop or fault ends a ramp-out; it is not resumed after a rearm."""
        if self._mode != "releasing":
            return
        self._mode = "arm_sdk"
        self._mode_reject = {"id": self._handback_id, "reason": reason}
        self._handback_id = None

    def _enter_fault(self, reason: str, *, recoverable: bool = True) -> None:
        """FAULT: revoke, drop actions and abandon the overlay without writing.

        A fault while already in FAULT keeps the first reason and epoch, but its
        side effects still apply.
        """
        if not recoverable:
            self._fault_recoverable = False
        if self._fault is None:
            self._fault = reason
            self._freeze = "unconfirmed"
            self._bump_epoch()
        self._drop_grant()
        self._interrupt_handback("interrupted:fault")
        self._end_recovery_window()
        if self._controller is not None:
            self._controller.abandon()
            self._forget_writes()

    def _forget_writes(self) -> None:
        """The overlay was let go: a later first write is no step from the last one (no v0 from it)."""
        self._written = self._prev_written = None

    def _mint_latch_id(self) -> None:
        """A new latch, or a new id for it: nothing sent before now can name it. No epoch change."""
        self._latch_id = uuid.uuid4().hex

    def _end_recovery_window(self) -> None:
        self._recover_token = None
        self._fresh_since_ns = None

    def _on_estop(self, message: dict | None) -> None:
        # A stop always latches at once, even when its payload is malformed.
        estop_id = _valid_id(message)
        fresh_id = estop_id is not None and estop_id not in self._estop_ids
        newly = not self._estopped
        if newly:
            self._estopped = True
            self._bump_epoch()
            self._drop_grant()
        if estop_id is not None:
            self._estop_ids.add(estop_id)
        # Unlatched, any stop (even a replay) names the latch. While latched only a
        # never-seen id replaces it, so a replayed old stop cannot bring back an id
        # whose release is also being replayed.
        if newly or fresh_id:
            reason = None if message is None else message.get("reason")
            self._estop_id = estop_id
            self._estop_reason = reason if isinstance(reason, str) else None
            self._mint_latch_id()  # a replay that re-latches gets a new one too
        if estop_id is None:
            logger.warning(
                "estop payload has no usable id; latched without one" if newly
                else "estop payload has no usable id; keeping the current latch id"
            )
        elif not (newly or fresh_id):
            logger.info("estop %s was seen before; keeping latch id %s", estop_id, self._estop_id)
        self._interrupt_handback("interrupted:estop")
        if self._fault is not None:
            # A reading since the last tick may show that the robot left the allowed mode: that ends recovery.
            self._watch_motion_mode(self._now_ns)
            # In FAULT a stop only latches, unless it re-confirms with the current token.
            recover = None if message is None else message.get("recover")
            if fresh_id and self._recover_token is not None and recover == self._recover_token:
                self._reconfirm()
            return
        if newly:
            if self._overlay_idle():
                # Nothing is commanded, so there is nothing to freeze or confirm.
                self._freeze = None
            else:
                self._freeze_measured()

    def _overlay_idle(self) -> bool:
        """The arm overlay was never enabled, or a completed hand-back cleared it."""
        controller = self._controller
        return self._mode is None and (controller is None or not controller.holding)

    def _freeze_measured(self) -> None:
        """Freeze at the pose measured now; FAULT if the first frozen write does not return."""
        self._watch_motion_mode(self._now_ns)
        if self._fault is not None:
            return  # the robot left the allowed motion mode since the last tick: no freeze either
        telemetry = self._read_telemetry()
        if self._controller is None or telemetry is None:
            self._enter_fault("freeze_unconfirmed")
            return
        self._freeze = "unconfirmed"
        try:
            self._controller.freeze(telemetry.joints)
            self._controller.tick(self._ramp_ns)
        except Exception:  # noqa: BLE001
            logger.exception("the first frozen write failed")
            self._enter_fault("write_failed")
            return
        self._freeze = "confirmed"

    def _reconfirm(self) -> None:
        """An operator stop with the current token: re-sample and confirm a new freeze."""
        self._end_recovery_window()  # the token is used up, whatever happens next
        telemetry = self._read_telemetry()
        if telemetry is None:
            logger.warning("re-confirmation without fresh telemetry; staying in FAULT")
            return
        blocker = self._fsm_blocker(self._now_ns)
        if blocker is not None:
            logger.warning("re-confirmation refused (%s); staying in FAULT", blocker)
            return
        if self._overlay_idle():
            # Nothing is commanded: the operator's stop re-latches without a write.
            self._fault = None
            self._freeze = None
            self._mint_latch_id()
            self._bump_epoch()
            return
        try:
            self._controller.freeze(telemetry.joints)
            self._controller.tick(self._ramp_ns)
        except Exception:  # noqa: BLE001
            logger.exception("the re-confirming frozen write failed")
            self._controller.abandon()
            self._fault = "write_failed"
            return
        self._fault = None
        self._freeze = "confirmed"
        self._mint_latch_id()
        self._bump_epoch()

    def _on_release(self, message: dict | None, now_ns: int) -> None:
        """Clear the latch named by both ``estop_id`` and ``latch_id``.

        Reference rule for the gate (and its test double): send ``release`` with the
        ``estop_id`` AND the ``latch_id`` taken from the latest ``robot_status``.
        A missing, non-string or mismatched ``latch_id`` leaves the latch in place.
        """
        release_id = _valid_id(message)
        if release_id is None:
            logger.warning("ignoring release without a JSON object string id")
            return
        estop_id = message.get("estop_id")
        latch_id = message.get("latch_id")
        reused = release_id in self._release_ids
        self._release_ids.add(release_id)  # every valid release id, effective or not
        if (
            not self._estopped or self._fault is not None
            or not isinstance(latch_id, str) or not latch_id or latch_id != self._latch_id
            or not isinstance(estop_id, str) or estop_id != self._estop_id
            or estop_id in self._released_estop_ids or reused
        ):
            # Only the current latch can be released, once, never in FAULT, and only
            # by a release id received for the first time that names its latch id:
            # replays and releases sent before the latch (or its last id change) are ignored.
            logger.info("ignoring release %s for estop %r latch %r", release_id, estop_id, latch_id)
            return
        self._released_estop_ids.add(estop_id)
        self._release_id = release_id
        self._estopped = False
        self._latch_id = None
        self._bump_epoch()
        # The freeze holds; actions captured before the release are never applied.
        self._release_floor_ns = now_ns

    def _on_claim(self, message: dict | None) -> None:
        claim_id = _valid_id(message)
        if claim_id is None:
            logger.warning("ignoring claim without a JSON object string id")
            return
        if claim_id in self._claims:
            return
        self._claims.add(claim_id)
        # A takeover only revokes: mode, latch, fault and weight are unchanged.
        self._bump_epoch()
        self._drop_grant()
        self._claim_id = claim_id

    def _on_revoke(self, message: dict | None) -> None:
        grant_id = None if message is None else message.get("grant_id")
        if _valid_id(message) is None or not isinstance(grant_id, str):
            logger.warning("ignoring revoke without string id and grant_id")
            return
        if self._grant_id is None or grant_id != self._grant_id:
            return
        # Hold the current command: weight and mode stay as they are.
        self._drop_grant()
        self._bump_epoch()

    def _on_mode(self, message: dict | None, now_ns: int) -> bool:
        """Handle a mode request; return True to re-send the status unchanged."""
        request_id = _valid_id(message)
        if request_id is None:
            logger.warning("ignoring malformed mode request without a usable id")
            return False
        if request_id in self._mode_results:
            # Not executed again: its original result is re-sent once.
            original = self._mode_results.result(request_id)
            if original != "accepted":
                self._mode_reject = {"id": request_id, "reason": original}
            return True
        reason = self._evaluate_mode(message, request_id, now_ns)
        self._mode_results.add(request_id, reason or "accepted")
        if reason is not None:
            self._mode_reject = {"id": request_id, "reason": reason}
        return False

    def _evaluate_mode(self, message: dict, request_id: str, now_ns: int) -> str | None:
        """Apply the request and return None, or return the reject reason."""
        if not _mode_fields_valid(message):
            return "malformed"
        if message["boot_id"] != self._boot_id:
            return "stale_boot"
        if message["epoch"] != self._epoch:
            return "stale_epoch"
        issued_ns = message["issued_ns"]
        if now_ns - issued_ns > _MODE_TTL_NS or issued_ns - now_ns > _MAX_FUTURE_SKEW_NS:
            return "expired"
        if self._estopped:
            return "estopped"
        if self._fault is not None:
            return "fault"
        if self._mode == "releasing":
            return "releasing"
        if message["mode"] is None:
            self._hand_back(request_id)
            return None
        return self._grant(request_id, now_ns)

    def _grant(self, request_id: str, now_ns: int) -> str | None:
        reason = self._grant_blocker(now_ns)
        if reason is not None:
            return reason
        if self._mode is None:
            try:
                self._controller.enable("arm_sdk", self._ramp_ns)
            except RuntimeError as exc:
                logger.warning("arm_sdk enable refused: %s", exc)
                return "telemetry_unavailable"
            self._mode = "arm_sdk"
        # Re-granting while already in arm_sdk keeps the current weight.
        self._bump_epoch()
        self._drop_grant()
        if self._dropped_arms is not None and self._send_output is not None:
            # The dropped stop goes out before the new session replaces it (R5).
            self._publish_status(self._send_output, now_ns, force=True)
        self._grant_id = self._mode_id = request_id
        self._release = ReleaseSession(request_id, self._boot_id)
        self._guard = SafetyGuard(
            max_delta_rad_per_tick=self._max_delta_rad,
            watchdog_timeout_ms=_ACTION_MAX_AGE_NS // _MS,
            writes_reported=True,
        )
        if self._controller.holding and self._last_write_ns is not None:
            # A new grant steps from what is held now, a frozen pose included, and from when it was written.
            self._guard.wrote(self._controller.last_written[0], self._last_write_ns)
        return None

    def _grant_blocker(self, now_ns: int) -> str | None:
        if self._controller is None:
            return "backend_unavailable"
        if self._device_id is None:
            return "device_unidentified"
        if self._read_telemetry() is None:
            return "telemetry_unavailable"
        return self._fsm_blocker(now_ns)

    # -- motion mode (hardware backend only) ------------------------------------

    def _fresh_fsm_id(self, now_ns: int) -> int | None:
        """The id of the poller's latest sample, or None when it is missing, stale or has no id."""
        sample = self._read_fsm()
        if sample is None or now_ns - sample.ts_ns > _FSM_MAX_AGE_NS:
            return None
        return sample.fsm_id

    def _fsm_blocker(self, now_ns: int) -> str | None:
        """Why the motion mode forbids a grant or a recovery, or None."""
        if self._backend != "hardware":
            return None
        if not self._fsm_allowlist:
            return "fsm_allowlist_empty"
        fsm_id = self._fresh_fsm_id(now_ns)
        if fsm_id is None:
            return "fsm_unavailable"
        if fsm_id not in self._fsm_allowlist:
            return f"fsm_not_allowed:{fsm_id}"
        return None

    def _watch_motion_mode(self, now_ns: int) -> None:
        """FAULT for good when the robot has left the allowed motion mode while the overlay is in use.

        Also during another FAULT (ruling F-a): nothing is written then, but the overlay was in use, and a
        recovery would write again. With an idle overlay the arm is the robot's own. An unreadable mode
        changes nothing; it is logged once per episode.
        """
        if self._backend != "hardware" or self._left_allowed_mode or self._overlay_idle():
            return
        fsm_id = self._fresh_fsm_id(now_ns)
        if fsm_id is None:
            if not self._fsm_unreadable:
                logger.warning("the robot's motion mode cannot be read; the arm overlay stays as it is")
            self._fsm_unreadable = True
            return
        self._fsm_unreadable = False
        if fsm_id in self._fsm_allowlist:
            return
        reason = f"fsm_left_allowlist:{fsm_id}"
        self._left_allowed_mode = True
        if self._fault is None:
            logger.error(
                "the robot left the allowed motion mode (FSM id %d); no longer commanding the arm", fsm_id)
        else:
            logger.error(
                "the robot left the allowed motion mode (FSM id %d) during the fault %s; no stop recovers it "
                "any more, only a restart of the dataflow", fsm_id, self._fault)
            if self._fault_recoverable:
                self._fault = reason  # the reason the operator must see; same FAULT, so the same epoch
        self._enter_fault(reason, recoverable=False)

    def _hand_back(self, request_id: str) -> None:
        self._bump_epoch()
        if self._mode is None:
            self._mode_id = request_id
            return
        # From arm_sdk: revoke, then ramp out from the last written (or frozen) weight.
        self._drop_grant()
        self._mode = "releasing"
        self._handback_id = request_id
        self._freeze = None
        try:
            # Normally only arms the ramp-out; an immediate stop (no ramp weight) writes.
            self._controller.stop(immediate=False)
        except Exception:  # noqa: BLE001
            logger.exception("hand-back stop write failed")
            self._enter_fault("write_failed")
            return
        self._finish_handback_if_released()

    def _finish_handback_if_released(self) -> None:
        # The controller leaves `releasing` only after its last zero-weight write returned.
        if self._mode != "releasing" or self._controller.releasing:
            return
        self._mode = None
        self._mode_id = self._handback_id
        self._handback_id = None
        self._forget_writes()
        self._bump_epoch()

    # -- actions and actuation --------------------------------------------------

    def _may_follow(self) -> bool:
        return (
            self._grant_id is not None and self._mode == "arm_sdk"
            and not self._estopped and self._fault is None
        )

    def _on_action(self, event: dict, now_ns: int) -> None:
        metadata = event.get("metadata") or {}
        if not self._may_follow() or metadata.get("grant_id") != self._grant_id:
            return
        value = event.get("value")
        if not _action_valid(metadata, value):
            logger.debug("dropping malformed action_joint frame")
            return
        release = self._release
        # Phase (i) (§4.2 steps 3-6), on every frame of the grant whatever becomes of its target: it only stops.
        if release is not None and not release.on_frame(metadata, now_ns, self._arm_v0):
            return  # dropped by the session table, as malformed, or from an older generation: it touches nothing
        if metadata["tracking_state"] != "OK":
            return
        capture_ns = metadata["capture_monotonic_ns"]
        if capture_ns <= self._last_capture_ns or capture_ns <= self._release_floor_ns:
            return
        age_ns = now_ns - capture_ns
        if age_ns > _ACTION_MAX_AGE_NS or -age_ns > _MAX_FUTURE_SKEW_NS:
            return
        self._last_capture_ns = capture_ns
        target = value.to_numpy(zero_copy_only=False).astype(np.float32)
        clutch = key = None
        if release is not None and release.mode == "on":  # phase (ii) uses these, not the metadata (R1)
            gen = metadata["forward_gen"]
            clutch = (int(metadata["clutch"][0]), int(metadata["clutch"][1]))
            key = ((gen, int(metadata["release_seq"][0])), (gen, int(metadata["release_seq"][1])))
        self._pending = _Action(target, capture_ns, clutch, key)

    def _arm_v0(self, arm: int) -> np.ndarray:
        """v0 for ``arm`` (0 left, 1 right) at a latch now (§4.3): the step of the last write, this arm's five
        joints, over that write's budget; 0 if that write returned more than 40 ms before the latch, or if it was
        no step (the first write after the overlay was taken, or a zero budget). Reads state only."""
        last, prev, budget_ns = self._written, self._prev_written, self._last_budget_ns
        if (
            last is None or prev is None or budget_ns <= 0 or self._last_write_ns is None
            or self._now_ns - self._last_write_ns > _rs.V0_MAX_AGE_NS
        ):
            return np.zeros(5)
        joints = ARM_JOINTS[arm]
        return (last[joints] - prev[joints]) / (budget_ns / 1e9)

    def _actuate(self, now_ns: int, telemetry) -> None:
        pending, self._pending = self._pending, None
        if self._controller is None or self._fault is not None:
            return  # nothing is written in FAULT, not even the last command
        try:
            if self._mode == "releasing":
                self._controller.tick(self._ramp_ns, release_ticks=self._write_budget_ns(now_ns) / _RAMP_STEP_NS)
                self._finish_handback_if_released()
            elif telemetry is None:
                # Unlatched dropouts hold the last write (a freeze holds its target)
                # until the grace runs out. A stopping arm holds there at once (§4.3 rule 7).
                self._hold_stopping_arms("dropout", now_ns)
                self._controller.hold_during_dropout(self._ramp_ns)
            else:
                adopted = (
                    pending if pending is not None and self._may_follow()
                    and now_ns - pending.capture_ns <= _ACTION_MAX_AGE_NS else None
                )
                release = self._release_on()
                if release is not None and adopted is not None:
                    release.on_adopted(adopted.clutch, adopted.key, adopted.target)  # phase (ii), §4.2 step 8
                stops = self._plan_stops(release, now_ns, telemetry)
                if adopted is not None:
                    self._follow(adopted, now_ns, telemetry, release, stops)
                elif stops:
                    self._step_stops(now_ns, telemetry, release, stops)
                else:
                    self._controller.tick(self._ramp_ns)
        except Exception:  # noqa: BLE001
            # Never resent: a reconnect must not chase an old target.
            logger.exception("arm write failed")
            self._enter_fault("write_failed")

    def _release_on(self) -> ReleaseSession | None:
        """The grant's release session if it is `on`; a `legacy` or `pending` one changes nothing."""
        release = self._release
        return release if release is not None and release.mode == "on" else None

    def _plan_stops(self, release: ReleaseSession | None, now_ns: int, telemetry) -> dict[int, tuple]:
        """§4.3 for each STOPPING arm, once per tick: its next five joint commands from the command held now (before
        the first write, the measured pose the guard starts from), and the law's end or None. Decided at ``now_ns``,
        the tick's start, before anything is written."""
        if release is None:
            return {}
        current = self._controller.guard_reference(telemetry.joints)
        stops = {}
        for index, arm in enumerate(release.arms):
            if arm.state != STOPPING:
                continue
            joints = ARM_JOINTS[index]
            # Before any write there is no step to take (v0 = 0 ends the stop first); the latch stands in.
            prev_decide = arm.law.latch_ns if self._last_decide_ns is None else self._last_decide_ns
            prev_return = arm.law.latch_ns if self._last_write_ns is None else self._last_write_ns
            here = np.asarray(current[joints], dtype=float)
            stops[index] = arm.law.step(now_ns, prev_decide, prev_return, here, self._arm_targets[index])
        return stops

    def _compose(self, target: np.ndarray, frame_target: np.ndarray, release: ReleaseSession, stops: dict) -> None:
        """§4.2 step 9: INIT and FOLLOW arms take the adopted target, a STOPPING arm the law's step, a HELD or
        REFUSED arm its held position."""
        for index, arm in enumerate(release.arms):
            joints = ARM_JOINTS[index]
            if arm.state in (INIT, FOLLOW):
                self._arm_targets[index] = np.asarray(frame_target[joints], dtype=float)
            elif index in stops:
                target[joints] = stops[index][0]
            else:
                target[joints] = arm.held

    def _settle_stops(self, release: ReleaseSession, stops: dict, result, now_ns: int) -> None:
        """Before the write: a STOPPING arm the guard changed holds where the guard put it (``workspace`` if the
        box held it, otherwise ``limit``); an arm whose law ended holds where the law put it.

        Stricter than §4.3 rule 6 (R29): the rule stops each joint the guard cut and ends with ``limit`` once all
        have stopped; here the whole arm holds at the guard's output in the step the guard changed any joint."""
        for index, (planned, end) in stops.items():
            written = np.asarray(result.command_25[ARM_JOINTS[index]], dtype=float)
            if ARMS[index] in result.held_arms:
                end = "workspace"
            elif np.any(np.abs(written - planned) > _GUARD_CHANGED_RAD):
                end = "limit"
            if end is not None:
                self._hold_arm(release, index, written, end, now_ns)

    def _hold_arm(self, release: ReleaseSession, index: int, at, end: str, now_ns: int) -> None:
        release.arms[index].hold(at, end, now_ns)
        if self._guard is not None:
            self._guard.clear_catch_up(index)  # §4.5: a held arm is no longer catching up

    def _hold_stopping_arms(self, end: str, now_ns: int) -> None:
        """Every STOPPING arm holds the command written last, at once (a dropout's hold write is zero motion)."""
        release = self._release_on()
        current = None if self._controller is None else self._controller.guard_reference(None)
        if release is None or current is None:
            return  # nothing was ever written: the next tick with telemetry ends the stop (v0 = 0)
        for index, arm in enumerate(release.arms):
            if arm.state == STOPPING:
                self._hold_arm(release, index, np.asarray(current[ARM_JOINTS[index]], dtype=float), end, now_ns)

    def _step_stops(self, now_ns: int, telemetry, release: ReleaseSession, stops: dict) -> None:
        """A tick without an adopted action: the other joints repeat the last command, each STOPPING arm still
        takes its step (§4.2, every tick), through the guard. Nothing is started before the first write."""
        controller = self._controller
        if not controller.holding:
            for index, (planned, end) in stops.items():
                if end is not None:
                    self._hold_arm(release, index, planned, end, now_ns)
            controller.tick(self._ramp_ns)
            return
        current = controller.guard_reference(None)
        candidate = np.array(current, dtype=np.float32, copy=True)
        for index, (planned, _) in stops.items():
            candidate[ARM_JOINTS[index]] = planned
        result = self._guard.filter_command(
            candidate, controller.guard_reference(telemetry.joints), tracking_state="OK", now_ns=now_ns,
            frame_ts_ns=now_ns, untargeted_arms=[index for index in range(len(ARMS)) if index not in stops],
        )
        if result.reason.startswith("workspace"):
            self._workspace_refused(result.reason, now_ns)
        self._settle_stops(release, stops, result, now_ns)
        if result.safety_state not in ("ACTIVE", "CLAMPED") or np.array_equal(result.command_25, current):
            controller.tick(self._ramp_ns)  # nothing moves: the last command again, as on any other tick
        elif controller.frozen:
            controller.resume(result.command_25, self._ramp_ns)
            self._freeze = None
            controller.tick(self._ramp_ns)
        else:
            controller.apply(result.command_25, self._ramp_ns)  # the ramp clock stays: the weight does not change

    def _follow(self, action: _Action, now_ns: int, telemetry, release=None, stops=None) -> None:
        target = action.target.copy()
        target[:12] = telemetry.joints[:12]  # legs always track the measured pose
        if release is not None:
            self._compose(target, action.target, release, stops)
        result = self._guard.filter_command(
            target, self._controller.guard_reference(telemetry.joints),
            # A capture up to 50 ms ahead (allowed on receipt) counts as age 0.
            tracking_state="OK", now_ns=now_ns, frame_ts_ns=min(action.capture_ns, now_ns),
        )
        if result.reason.startswith("workspace"):
            self._workspace_refused(result.reason, now_ns)
        if release is not None:
            self._settle_stops(release, stops, result, now_ns)
        # "workspace" alone: both arms were held, nothing moved. Before the first write that starts nothing.
        applies = result.safety_state in ("ACTIVE", "CLAMPED") and (
            self._controller.holding or result.reason != "workspace"
        )
        if not applies:
            self._last_applied_ns = None
            self._controller.tick(self._ramp_ns)
            return
        bounded = np.clip(target[12:], JOINT_MIN_25[12:], JOINT_MAX_25[12:])
        if result.reason in ("slew_limit", "joint_limit") and np.any(
            np.abs(result.command_25[12:] - bounded) > 1e-6
        ):
            self._clamp_ticks += 1  # the arms or grippers were step-limited
        self._ramp_ns += self._write_budget_ns(now_ns)
        if self._controller.frozen:
            # The first applied action after a freeze continues from the frozen weight.
            self._controller.resume(result.command_25, self._ramp_ns)
            self._freeze = None
            self._controller.tick(self._ramp_ns)
        else:
            self._controller.apply(result.command_25, self._ramp_ns)
        self._last_applied_ns = action.capture_ns

    def _wrote(self, command) -> None:
        """The controller's write of ``command`` returned: the time base of the guard and the ramps (ruling F-v).

        Stamped with the clock read now, after the write returned, not with the tick's start: time spent inside
        the tick (the reads, a slow write) is not credited to the next step again (dorobot-review #384).
        Its decide time is its event's start; with its budget and the command before it, it gives v0 (§4.3),
        and each stopping or held arm's stop record its times."""
        written_ns = self._clock()
        decide_ns = self._now_ns
        self._last_budget_ns = self._write_budget_ns(decide_ns)  # what this write's step could spend
        prev, self._written = self._written, np.array(command, dtype=float)
        # A frozen write holds the pose measured at the stop: its step from the last command was never commanded,
        # so it is no v0 for a later latch (the next write steps from it).
        self._prev_written = None if self._controller.frozen else prev
        self._last_decide_ns = decide_ns
        self._last_write_ns = written_ns
        if self._guard is not None:
            self._guard.wrote(command, written_ns)
        release = self._release_on()
        if release is None:
            return
        for index, arm in enumerate(release.arms):
            stop = arm.stop
            if stop is None or arm.state not in (STOPPING, HELD, REFUSED):
                continue
            joints = ARM_JOINTS[index]
            moved = prev is not None and bool(np.any(self._written[joints] != prev[joints]))
            stop.record_write(decide_ns, written_ns, moved, end_reached=stop.held_ns == decide_ns)

    def _write_budget_ns(self, now_ns: int) -> int:
        """The time the next write may spend: since the last write, capped at one tick (a whole tick before any).

        ``now_ns`` is read at or before the step it pays for (the tick's start): it can only undercount."""
        if self._last_write_ns is None:
            return _RAMP_STEP_NS
        return min(max(now_ns - self._last_write_ns, 0), _RAMP_STEP_NS)

    def _workspace_refused(self, reason: str, now_ns: int) -> None:
        """Count a step that the workspace box held back, and log it at most once a second."""
        self._workspace_refusals += 1
        if self._next_workspace_log_ns is not None and now_ns < self._next_workspace_log_ns:
            return
        self._next_workspace_log_ns = now_ns + _WORKSPACE_LOG_INTERVAL_NS
        arm = reason.partition(":")[2]
        held = (f"the {arm} arm", "it is", "its wrist") if arm else ("both arms", "they are", "their wrists")
        logger.warning(
            "the workspace box holds %s where %s: the step would take %s out of the box, or further out "
            "(steps held so far: %d; logged at most once a second)",
            *held, self._workspace_refusals,
        )

    def _track_telemetry(self, now_ns: int, telemetry) -> None:
        """The dropout grace, and the fresh-telemetry window that makes a FAULT recoverable.

        On the hardware backend a recoverable FAULT also needs an allowed motion mode.
        """
        if telemetry is None:
            self._end_recovery_window()
            if self._estopped and self._freeze == "confirmed":
                # Once latched there is no dropout hold: the freeze can no longer be confirmed.
                self._enter_fault("freeze_unconfirmed")
            elif self._fault is None and now_ns - self._last_fresh_ns >= _TELEMETRY_GRACE_NS:
                self._enter_fault("telemetry_lost")
            return
        self._last_fresh_ns = now_ns
        if self._fresh_since_ns is None:
            self._fresh_since_ns = now_ns
        recoverable = (
            self._fault is not None and self._fault_recoverable and self._controller is not None
            and now_ns - self._fresh_since_ns >= _RECOVER_FRESH_NS
            and self._fsm_blocker(now_ns) is None
        )
        if not recoverable:
            self._recover_token = None
        elif self._recover_token is None:
            self._recover_token = str(uuid.uuid4())

    def _read_identity(self, now_ns: int) -> None:
        if self._next_identity_ns is not None and now_ns < self._next_identity_ns:
            return
        self._next_identity_ns = now_ns + _IDENTITY_INTERVAL_NS
        try:
            seen = self._identity()
        except Exception:  # noqa: BLE001
            logger.exception("device identity read failed")
            seen = None
        if seen is None:
            return
        if self._device_id is None or seen == self._device_id:
            self._device_id = seen
            self._device_seen_ns = now_ns
            return
        self._device_id = seen
        self._device_seen_ns = now_ns
        self._on_device_changed()

    def _on_device_changed(self) -> None:
        self._enter_fault(_DEVICE_CHANGED, recoverable=False)

    def _read_telemetry(self):
        if self._controller is None:
            return None
        try:
            return self._controller.telemetry()
        except Exception:  # noqa: BLE001
            # A persistent failure would otherwise log a traceback every tick.
            if self._next_telemetry_error_ns is None or self._now_ns >= self._next_telemetry_error_ns:
                self._next_telemetry_error_ns = self._now_ns + _ERROR_LOG_INTERVAL_NS
                logger.exception("telemetry read failed (repeats are logged every 5 s)")
            return None

    def _read_fsm(self) -> FsmSample | None:
        if self._fsm_sample is None:
            return None
        try:
            return self._fsm_sample()
        except Exception:  # noqa: BLE001
            # Read on every tick while the overlay is in use: rate-limited like the telemetry.
            if self._next_fsm_error_ns is None or self._now_ns >= self._next_fsm_error_ns:
                self._next_fsm_error_ns = self._now_ns + _ERROR_LOG_INTERVAL_NS
                logger.exception("FSM read failed (repeats are logged every 5 s)")
            return None

    def _publish_telemetry(self, send_output, telemetry) -> None:
        if telemetry is None or telemetry.capture_monotonic_ns <= self._last_telemetry_ns:
            return
        self._last_telemetry_ns = telemetry.capture_monotonic_ns
        metadata = {
            "source_id": self._device_id or "unidentified",
            "capture_monotonic_ns": telemetry.capture_monotonic_ns,
            "capture_utc_ns": telemetry.capture_utc_ns,
        }
        send_output("joint_state", pa.array(telemetry.joints, type=pa.float32()), metadata)
        imu = telemetry.imu
        if len(imu) == 10 and np.isfinite(imu).all():
            send_output("imu_state", pa.array(imu, type=pa.float32()), metadata)


def _fake_injection(env, key: str, parse, upper: float) -> tuple[object, str | None]:
    """Parse an optional fault-injection value in [0, upper]; return (value, init fault)."""
    raw = env.get(key)
    if raw is None:
        return None, None
    try:
        value = parse(raw)
        if not (math.isfinite(value) and 0 <= value <= upper):
            raise ValueError(raw)
    except ValueError:
        return None, f"fake_config_invalid:{key}={raw}"
    return value, None


def _interface_fault(iface: str) -> str | None:
    """Why DDS must not open on ``iface``, or None when it names an interface of this host."""
    if not iface.strip():
        return "network_interface_unset"
    if iface not in {name for _, name in socket.if_nameindex()}:
        return f"network_interface_unknown:{iface}"
    return None


def build_node(environ=None, *, clock: Callable[[], int] = time.monotonic_ns) -> Rnc1G1Node:
    """Build the RNC/1 node from environment variables.

    A missing or invalid backend constructs nothing and the node reports FAULT. So does
    ``hardware`` unless ``DDS_NETWORK_INTERFACE`` names an existing interface (an empty
    name would leave the choice to DDS).
    ``fake`` simulates the arm overlay in process and never imports unitree_sdk2py;
    ``UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S`` and ``UNITREE_G1_FAKE_FAIL_WRITES_AFTER``
    inject its faults.
    """
    env = os.environ if environ is None else environ
    backend = env.get("UNITREE_G1_BACKEND")
    init_fault: str | None = None
    controller = None
    backend_kind: str | None = None
    fsm_sample: Callable[[], FsmSample | None] | None = None
    on_close: Callable[[], None] | None = None
    iface = env.get("DDS_NETWORK_INTERFACE", "")
    body_ip = env.get("UNITREE_G1_BODY_IP", "192.168.123.161")

    max_delta = _MAX_DELTA_CEILING
    try:
        max_delta = float(env.get("UNITREE_G1_MAX_DELTA_RAD", str(_MAX_DELTA_CEILING)))
        if not 0.0 < max_delta <= _MAX_DELTA_CEILING:
            raise ValueError(max_delta)
    except ValueError:
        max_delta = _MAX_DELTA_CEILING
        init_fault = init_fault or f"max_delta_invalid:{env.get('UNITREE_G1_MAX_DELTA_RAD')}"
    allowlist: frozenset[int] = frozenset()
    raw_allow = env.get("UNITREE_G1_FSM_ALLOWLIST", "")
    try:
        allowlist = frozenset(int(p) for p in raw_allow.split(",") if p.strip())
    except ValueError:
        init_fault = init_fault or f"fsm_allowlist_invalid:{raw_allow}"

    if backend is None:
        init_fault = "backend_unset"
        identity: Callable[[], str | None] = lambda: None  # noqa: E731
    elif backend == "fake":
        backend_kind = "fake"
        fake_id = f"fake:{env.get('UNITREE_G1_FAKE_DEVICE', 'g1-r0')}"
        identity = lambda: fake_id  # noqa: E731
        drop_s, drop_fault = _fake_injection(
            env, "UNITREE_G1_FAKE_DROP_TELEMETRY_AFTER_S", float, _FAKE_DROP_MAX_S,
        )
        fail_after, fail_fault = _fake_injection(
            env, "UNITREE_G1_FAKE_FAIL_WRITES_AFTER", int, _FAKE_FAIL_WRITES_MAX,
        )
        init_fault = init_fault or drop_fault or fail_fault
        if drop_fault is None and fail_fault is None:
            from ._arm_sdk import ArmSdkDex1Controller
            from ._fake_backend import FakeArmSdkBackend

            controller = ArmSdkDex1Controller(arm_sdk=FakeArmSdkBackend(
                drop_telemetry_after_s=drop_s, fail_writes_after=fail_after, clock=clock,
            ))
    elif backend == "hardware":
        backend_kind = "hardware"
        identity = lambda: device_identity(iface, body_ip)  # noqa: E731
        interface_fault = _interface_fault(iface)
        if interface_fault is not None:
            logger.error(
                "hardware backend refused: DDS_NETWORK_INTERFACE=%r must name an existing interface", iface,
            )
            init_fault = interface_fault
        else:
            try:
                from ._arm_sdk import ArmSdkDex1Controller, DdsArmSdkBackend
                from ._lowstate_sub import make_lowstate_subscriber
                from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: PLC0415

                ChannelFactoryInitialize(int(env.get("DDS_DOMAIN_ID", "0")), iface)
                lowstate_sub = make_lowstate_subscriber()
                controller = ArmSdkDex1Controller(arm_sdk=DdsArmSdkBackend(lowstate_sub))
            except Exception as exc:  # noqa: BLE001
                logger.exception("hardware backend init failed")
                controller = None
                init_fault = f"backend_init_failed: {exc}"
        if controller is not None:
            fsm_sample, on_close = _start_fsm_poller(clock)
    else:
        init_fault = f"backend_invalid:{backend}"
        identity = lambda: None  # noqa: E731

    return Rnc1G1Node(
        controller=controller,
        backend_kind=backend_kind,
        identity=identity,
        fsm_sample=fsm_sample,
        fsm_allowlist=allowlist,
        max_delta_rad=max_delta,
        init_fault=init_fault,
        clock=clock,
        on_close=on_close,
    )


def _start_fsm_poller(clock: Callable[[], int]):
    """Poll GetFsmId in the background, stamped with the node's clock.

    Without it every hardware grant is ``fsm_unavailable``.
    """
    try:
        from ._fsm_reader import FsmPoller, FsmReader  # noqa: PLC0415

        poller = FsmPoller(FsmReader(), clock=clock)
        poller.start()
    except Exception:  # noqa: BLE001
        logger.exception("FSM reader init failed; grants are rejected as fsm_unavailable")
        return None, None
    return poller.sample, poller.stop


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    node_impl = build_node()
    from dora import Node  # noqa: PLC0415

    try:
        dora_node = Node()
        for event in dora_node:
            node_impl.on_event(event, dora_node.send_output)
    finally:
        node_impl.close()
