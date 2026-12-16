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

from ._fsm_reader import FsmSample
from ._identity import device_identity
from .g1_23dof_dex1 import JOINT_MAX_25, JOINT_MIN_25, SafetyGuard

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
_IGNORED_PORTS = frozenset({"cmd_request", "xr_gesture"})
_HANDLED_PORTS = frozenset(
    {"tick", "action_joint", "estop", "release", "mode", "revoke", "claim"}
)


class _Action(NamedTuple):
    target: np.ndarray
    capture_ns: int  # capture_monotonic_ns: actions age from capture, not receipt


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
        return {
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

    def _publish_status(self, send_output, now_ns: int, *, force: bool = False) -> None:
        status = self.status()
        key_view = {k: v for k, v in status.items() if k not in _VOLATILE_KEYS}
        # The counters ride along with the next status; they never force one.
        key_view["limits"] = {
            k: v for k, v in status["limits"].items() if k not in ("clamp_ticks", "workspace_refusals")
        }
        key = json.dumps(key_view, sort_keys=True)
        due = self._next_status_ns is None or now_ns >= self._next_status_ns
        if not (force or due or key != self._last_status_key):
            return
        self._last_status_key = key
        self._next_status_ns = now_ns + _STATUS_INTERVAL_NS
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
        if port == "action_joint":
            # Accepted actions are applied, and their status published, on the next tick.
            self._on_action(event, now_ns)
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
        """Stop following the current grant. The caller accounts for the epoch."""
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
        self._grant_id = self._mode_id = request_id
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
        self._pending = _Action(target, capture_ns)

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
                # until the grace runs out.
                self._controller.hold_during_dropout(self._ramp_ns)
            elif (
                pending is not None and self._may_follow()
                and now_ns - pending.capture_ns <= _ACTION_MAX_AGE_NS
            ):
                self._follow(pending, now_ns, telemetry)
            else:
                self._controller.tick(self._ramp_ns)
        except Exception:  # noqa: BLE001
            # Never resent: a reconnect must not chase an old target.
            logger.exception("arm write failed")
            self._enter_fault("write_failed")

    def _follow(self, action: _Action, now_ns: int, telemetry) -> None:
        target = action.target.copy()
        target[:12] = telemetry.joints[:12]  # legs always track the measured pose
        result = self._guard.filter_command(
            target, self._controller.guard_reference(telemetry.joints),
            # A capture up to 50 ms ahead (allowed on receipt) counts as age 0.
            tracking_state="OK", now_ns=now_ns, frame_ts_ns=min(action.capture_ns, now_ns),
        )
        if result.reason.startswith("workspace"):
            self._workspace_refused(result.reason, now_ns)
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
        the tick (the reads, a slow write) is not credited to the next step again (dorobot-review #384)."""
        written_ns = self._clock()
        self._last_write_ns = written_ns
        if self._guard is not None:
            self._guard.wrote(command, written_ns)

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
