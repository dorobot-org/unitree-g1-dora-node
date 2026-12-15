"""UnitreeG1Node — dora-rs vendor adapter for Unitree G1 humanoid.

Conforms to SPEC-VENDOR-NODE-V1: implements the four common verbs
(get_capabilities, heartbeat, estop, release_control) mapped to
LocoClient.Damp() (FSM 1 — passive damping is G1's canonical
software E-stop), plus 15 vendor verbs across loco / fsm /
motion_switcher / audio families.

Task 2.6 closes the lifecycle: start()/stop() spawn the state-loop,
fsm-loop and watchdog-loop workers; publish_state_once / publish_fsm_once
are exposed as test seams; main() wires unitree_sdk2_python lazily
(UNITREE_G1_DISABLE_DDS=1 skips it entirely so capabilities + heartbeat
work offline and motion / state surface vendor_unreachable).

Mode C (importable client without dora) lives entirely in client/;
node.py is Mode A only — dora is imported lazily inside main().
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import pyarrow as pa

from unitree_g1_node._watchdog import HeartbeatWatchdog
from unitree_g1_node.client.types import G1BalanceMode, G1FsmId, G1MotionMode
from unitree_g1_node.g1_23dof_dex1 import SafetyGuard
from unitree_g1_node.xr_teleop.gestures import StopGestureDebounce

logger = logging.getLogger(__name__)

NODE_VERSION = "0.2.1"
VENDOR = "unitree"
MODEL = "g1"
SUPPORTED_SPEC_MAJOR = 1
SDK_VERSION = "unitree_sdk2 v2.x"

# Canonical advertised verbs. The capabilities advert (Task 2.6) will use this.
# Matches spec Appendix B lines 494-509.
_ADVERTISED_VERBS = (
    # Common (spec §8.1)
    "robot.get_capabilities",
    "robot.heartbeat",
    "robot.estop",
    "robot.release_control",
    # Vendor — loco (locomotion + posture + gesture)
    "vendor.unitree.g1.loco.start",
    "vendor.unitree.g1.loco.damp",
    "vendor.unitree.g1.loco.stand_up",
    "vendor.unitree.g1.loco.sit",
    "vendor.unitree.g1.loco.move",
    "vendor.unitree.g1.loco.stop_move",
    "vendor.unitree.g1.loco.set_stand_height",
    "vendor.unitree.g1.loco.set_balance_mode",
    "vendor.unitree.g1.loco.wave_hand",
    "vendor.unitree.g1.loco.shake_hand",
    # Vendor — FSM introspection
    "vendor.unitree.g1.fsm.get_id",
    "vendor.unitree.g1.fsm.set_id",
    # Vendor — motion_switcher
    "vendor.unitree.g1.motion_switcher.check",
    "vendor.unitree.g1.motion_switcher.select",
    "vendor.unitree.g1.motion_switcher.release",
    # Vendor — audio
    "vendor.unitree.g1.audio.set_silent",
    # Vendor — lowcmd (Phase 2 — Path B). Direct rt/lowcmd publishing,
    # bypasses Unitree's proprietary g1_loco_controller binary. Works
    # against unitree_mujoco sim and against a real G1 (DANGEROUS without
    # the operator understanding low-level control).
    "vendor.unitree.g1.lowcmd.disable",
    "vendor.unitree.g1.lowcmd.hold_zero",
    "vendor.unitree.g1.lowcmd.stand_ready",
    "vendor.unitree.g1.lowcmd.swing_ankles",
    "vendor.unitree.g1.lowcmd.set_pose",
)
_TELEOP_TICK_NS = 20_000_000
_TELEMETRY_GRACE_NS = 1_500_000_000
_MAX_FUTURE_SKEW_NS = 50_000_000
_SAFETY_EVENT_INTERVAL_NS = 500_000_000
_TELEOP_VERBS = ("vendor.unitree.g1.teleop.enable", "vendor.unitree.g1.teleop.disable")

# SPEC-VENDOR-NODE-V1 v1.1 per-verb safety_tier classification.
_VERB_SAFETY_TIER: dict[str, str] = {
    "robot.get_capabilities": "observe",
    "robot.heartbeat": "observe",
    "robot.estop": "emergency_override",
    "robot.release_control": "emergency_override",
    # High-level locomotion & posture
    "vendor.unitree.g1.loco.start": "safe_motion",
    "vendor.unitree.g1.loco.damp": "safe_motion",
    "vendor.unitree.g1.loco.stand_up": "safe_motion",
    "vendor.unitree.g1.loco.sit": "safe_motion",
    "vendor.unitree.g1.loco.move": "safe_motion",
    "vendor.unitree.g1.loco.stop_move": "safe_motion",
    "vendor.unitree.g1.loco.set_stand_height": "safe_motion",
    "vendor.unitree.g1.loco.set_balance_mode": "safe_motion",
    "vendor.unitree.g1.loco.wave_hand": "safe_motion",
    "vendor.unitree.g1.loco.shake_hand": "safe_motion",
    # FSM & motion_switcher
    "vendor.unitree.g1.fsm.get_id": "observe",
    "vendor.unitree.g1.fsm.set_id": "safe_motion",
    "vendor.unitree.g1.motion_switcher.check": "observe",
    "vendor.unitree.g1.motion_switcher.select": "safe_motion",
    "vendor.unitree.g1.motion_switcher.release": "safe_motion",
    # Audio
    "vendor.unitree.g1.audio.set_silent": "observe",
    # Direct low-level actuator control (full_actuation)
    "vendor.unitree.g1.lowcmd.disable": "full_actuation",
    "vendor.unitree.g1.lowcmd.hold_zero": "full_actuation",
    "vendor.unitree.g1.lowcmd.stand_ready": "full_actuation",
    "vendor.unitree.g1.lowcmd.swing_ankles": "full_actuation",
    "vendor.unitree.g1.lowcmd.set_pose": "full_actuation",
    "vendor.unitree.g1.teleop.enable": "full_actuation",
    "vendor.unitree.g1.teleop.disable": "full_actuation",
}


class UnitreeG1Node:
    """Dora node implementing SPEC-VENDOR-NODE-V1 for a Unitree G1.

    Constructor reads from environment (ROBOT_ID + tunables). Pass
    `loco_client`, `motion_switcher`, `lowstate_sub` to inject test
    fakes; production wires the real unitree_sdk2_python clients in
    main() (Task 2.6).
    """

    def __init__(
        self,
        *,
        loco_client: Any = None,
        motion_switcher: Any = None,
        lowstate_sub: Any = None,
        controller_guard: Any = None,
        lowcmd_controller: Any = None,
        teleop_controller: Any = None,
    ) -> None:
        self._robot_id = os.environ["ROBOT_ID"]
        heartbeat_timeout_ms = int(os.environ.get("HEARTBEAT_TIMEOUT_MS", "500"))
        self._heartbeat_timeout_ms = heartbeat_timeout_ms
        self._dds_domain_id = int(os.environ.get("DDS_DOMAIN_ID", "0"))
        self._dds_network_interface = os.environ.get("DDS_NETWORK_INTERFACE", "")
        self._state_downsample_hz = float(os.environ.get("STATE_DOWNSAMPLE_HZ", "50"))
        self._fsm_poll_hz = float(os.environ.get("FSM_POLL_HZ", "5"))

        self._loco = loco_client
        self._switcher = motion_switcher
        self._lowstate_sub = lowstate_sub
        self._guard = controller_guard
        # Phase 2 (Path B) — low-level control surface; None means lowcmd
        # verbs return VENDOR_UNREACHABLE. The controller runs its own
        # 500 Hz thread internally; the node just swaps the active routine.
        self._lowcmd = lowcmd_controller
        self._teleop = teleop_controller
        self._teleop_lock = threading.RLock()
        self._stream_owner: str | None = None
        self._stream_guard: SafetyGuard | None = None
        self._stream_enabled_ns = 0
        self._stream_last_frame_ns = 0
        self._stream_source_ns = 0
        self._stream_previous_source_ns = 0
        self._stream_next_step_ns = 0
        self._pending_action = None
        self._last_telemetry_ns = 0
        self._stream_watchdog_ns = 0
        self._stream_metadata: dict = {}
        self._telemetry_lost_ns: int | None = None
        self._next_clamp_event_ns = 0
        self._next_skew_event_ns = 0
        self._next_hold_error_ns = 0
        self._stop_gesture = StopGestureDebounce()
        self._unleased_reported = False
        self._stream_outputs = {"joint_state", "imu_state", "tracking_status"}
        self._teleop_available = teleop_controller is not None

        # Slot tracking — mirror A2/Navi pattern
        self._slot_lock = threading.Lock()
        self._slot_holder: Optional[str] = None
        self._damping = False
        self._damp_again = False
        self._motion_rpcs = 0
        self._motion_generation = 0
        # Posture / velocity bookkeeping for state stream / safety
        self._last_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._current_fsm_id: int = G1FsmId.STAND_UP.value  # most-common boot state

        # Watchdog (timeout_s=0 disables; per FR-LIFE-3 in plan)
        if heartbeat_timeout_ms > 0:
            self._watchdog: Optional[HeartbeatWatchdog] = HeartbeatWatchdog(
                timeout_s=heartbeat_timeout_ms / 1000.0,
                on_timeout=self._on_deadman,
            )
        else:
            self._watchdog = None

        # request_id dedup (spec §7.1, 5-min window)
        self._dedup_cache: dict[str, tuple[float, dict]] = {}
        self._dedup_lock = threading.Lock()
        self._dedup_window_s = 300.0

        # Stream / lifecycle bookkeeping (used by Task 2.6 but init now)
        self._state_seq = 0
        self._safety_seq = 0
        self._seq_lock = threading.Lock()
        self._healthy = True
        self._started = False
        self._stop_event = threading.Event()
        self._workers: list[threading.Thread] = []
        self._vendor_unreachable_published = False

        # Handler table
        self._handlers: dict[str, Callable[[dict, dict, Any], dict]] = {
            "robot.get_capabilities": self._h_get_capabilities,
            "robot.heartbeat":        self._h_heartbeat,
            "robot.estop":            self._h_estop,
            "robot.release_control":  self._h_release_control,
            # Loco
            "vendor.unitree.g1.loco.start":              self._h_loco_start,
            "vendor.unitree.g1.loco.damp":               self._h_loco_damp,
            "vendor.unitree.g1.loco.stand_up":           self._h_loco_stand_up,
            "vendor.unitree.g1.loco.sit":                self._h_loco_sit,
            "vendor.unitree.g1.loco.move":               self._h_loco_move,
            "vendor.unitree.g1.loco.stop_move":          self._h_loco_stop_move,
            "vendor.unitree.g1.loco.set_stand_height":   self._h_loco_set_stand_height,
            "vendor.unitree.g1.loco.set_balance_mode":   self._h_loco_set_balance_mode,
            "vendor.unitree.g1.loco.wave_hand":          self._h_loco_wave_hand,
            "vendor.unitree.g1.loco.shake_hand":         self._h_loco_shake_hand,
            # FSM
            "vendor.unitree.g1.fsm.get_id": self._h_fsm_get_id,
            "vendor.unitree.g1.fsm.set_id": self._h_fsm_set_id,
            # motion_switcher
            "vendor.unitree.g1.motion_switcher.check":   self._h_ms_check,
            "vendor.unitree.g1.motion_switcher.select":  self._h_ms_select,
            "vendor.unitree.g1.motion_switcher.release": self._h_ms_release,
            # audio
            "vendor.unitree.g1.audio.set_silent": self._h_audio_set_silent,
            # lowcmd (Phase 2 — Path B)
            "vendor.unitree.g1.lowcmd.disable":       self._h_lowcmd_disable,
            "vendor.unitree.g1.lowcmd.hold_zero":     self._h_lowcmd_hold_zero,
            "vendor.unitree.g1.lowcmd.stand_ready":   self._h_lowcmd_stand_ready,
            "vendor.unitree.g1.lowcmd.swing_ankles":  self._h_lowcmd_swing_ankles,
            "vendor.unitree.g1.lowcmd.set_pose":      self._h_lowcmd_set_pose,
            "vendor.unitree.g1.teleop.enable": self._h_teleop_enable,
            "vendor.unitree.g1.teleop.disable": self._h_teleop_disable,
        }

    # ---- dora event loop ----

    def on_event(self, event: dict[str, Any], node: Any) -> None:
        """Dispatch Dora input events to the command or streaming plane."""
        if event.get("type") != "INPUT":
            return
        port = event.get("id")
        if port == "action_joint":
            self._on_action_joint(event, node)
            return
        if port == "xr_gesture":
            self._on_xr_gesture(event, node)
            return
        if port != "cmd_request":
            return

        value = event.get("value")
        if value is None:
            return
        try:
            decoded = value.to_pylist() if hasattr(value, "to_pylist") else list(value)
            if not decoded:
                return
            envelope = json.loads(decoded[0]) if isinstance(decoded[0], str) else decoded[0]
        except (json.JSONDecodeError, TypeError, IndexError):
            logger.exception("failed to decode cmd_request value")
            return

        # Spec §6.1: target filtering — silent drop for foreign targets
        if envelope.get("target") != self._robot_id:
            return

        # Spec §7.1: spec_version major check
        spec_version = envelope.get("spec_version", "1.0.0")
        if not _spec_major_compatible(spec_version, SUPPORTED_SPEC_MAJOR):
            response = self._error_response(
                envelope,
                "SPEC_MAJOR_MISMATCH",
                f"spec_version {spec_version!r} not compatible with 1.x.x",
            )
            self._send_response(node, response)
            return

        # Spec §7.1: request_id dedup. Identical responses (byte-for-byte —
        # including the original `ts`) MUST be returned for duplicate
        # request_ids inside a 5-minute window. Missing/empty request_id
        # skips dedup entirely (the caller violated the spec, but we won't
        # conflate empty-string keys).
        req_id = envelope.get("request_id", "") or ""
        if req_id:
            with self._dedup_lock:
                now = time.monotonic()
                # Opportunistic purge of expired entries.
                self._dedup_cache = {
                    k: (ts, resp)
                    for k, (ts, resp) in self._dedup_cache.items()
                    if now - ts < self._dedup_window_s
                }
                cached = self._dedup_cache.get(req_id)
                if cached is not None:
                    _, cached_response = cached
                    self._send_response(node, cached_response)
                    return

        # Dispatch
        verb = envelope.get("verb", "")
        handler = self._handlers.get(verb)
        if handler is None:
            response = self._error_response(
                envelope, "VERB_UNSUPPORTED", f"no handler for verb {verb!r}"
            )
        else:
            try:
                data = handler(envelope.get("params") or {}, envelope, node)
                response = self._ok_response(envelope, data)
            except _VendorError as exc:
                response = self._error_response(
                    envelope, "VENDOR_ERROR", exc.msg, {"vendor_code": exc.code, **exc.details}
                )
            except _ControllerBusyError as exc:
                response = self._error_response(envelope, "CONTROLLER_BUSY", str(exc))
            except _InvalidParamsError as exc:
                response = self._error_response(envelope, "INVALID_PARAMS", str(exc))
            except Exception as exc:  # noqa: BLE001
                logger.exception("handler for %s raised", verb)
                response = self._error_response(
                    envelope, "INTERNAL", f"{type(exc).__name__}: {exc}"
                )

        # Cache the response for spec §7.1 dedup (success OR error).
        if req_id:
            with self._dedup_lock:
                self._dedup_cache[req_id] = (time.monotonic(), response)

        self._send_response(node, response)

    # ---- common verb handlers ----

    def _h_get_capabilities(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        return self._build_capabilities_advert()

    def _h_heartbeat(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if self._watchdog is not None:
            self._watchdog.beat()
        return {"ok": True, "deadline_ms": int(self._heartbeat_timeout_ms)}

    def _h_estop(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._safe_stop_via_damp()
        self._publish_tracking(dora_node)
        self._publish_safety_event(dora_node, {
            "event": "estop_triggered",
            "controller": _caller_id(envelope),
        })
        return {"applied": True}

    def _h_release_control(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        caller = _caller_id(envelope)
        with self._teleop_lock:
            with self._slot_lock:
                holds_slot = self._slot_holder is not None and self._slot_holder == caller
            should_damp = holds_slot and self._begin_damp()
        if should_damp:
            self._damp_locomotion()
            self._publish_safety_event(dora_node, {
                "event": "controller_lost",
                "controller": caller,
            })
        # Per spec §8.1.4: no-op when caller doesn't hold the slot; still
        # returns applied=True.
        return {"applied": True}

    # ---- vendor verb handlers: loco ----

    def _h_loco_start(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "Start")
        self._record_motion_state(generation, fsm_id=G1FsmId.NORMAL.value)
        return {"ok": True, "fsm_id": G1FsmId.NORMAL.value}

    def _h_loco_damp(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        # Damp() is the safe-stop; allow without slot claim (so app can recover
        # from CONTROLLER_BUSY by damping). Update bookkeeping the same way as
        # _safe_stop_via_damp but DON'T publish estop_triggered (that's only
        # for the explicit robot.estop common verb).
        self._safe_stop_via_damp()
        self._publish_tracking(dora_node)
        return {"ok": True, "fsm_id": self._current_fsm_id}

    def _h_loco_stand_up(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "StandUp")
        self._record_motion_state(generation, fsm_id=G1FsmId.STAND_UP.value)
        return {"ok": True, "fsm_id": G1FsmId.STAND_UP.value}

    def _h_loco_sit(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "Sit")
        self._record_motion_state(generation, fsm_id=G1FsmId.SIT.value)
        return {"ok": True, "fsm_id": G1FsmId.SIT.value}

    def _h_loco_move(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        # Required: vx, vy, vyaw (finite floats). continuous_move optional bool.
        for name in ("vx", "vy", "vyaw"):
            if name not in params:
                raise _InvalidParamsError(f"missing '{name}'")
            v = params[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _InvalidParamsError(f"'{name}' must be a number")
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                raise _InvalidParamsError(f"'{name}' must be finite")
        vx = float(params["vx"])
        vy = float(params["vy"])
        vyaw = float(params["vyaw"])
        continuous_raw = params.get("continuous_move", True)
        if not isinstance(continuous_raw, bool):
            raise _InvalidParamsError("'continuous_move' must be bool")
        continuous = bool(continuous_raw)
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "Move", vx, vy, vyaw, continous_move=continuous)
        self._record_motion_state(generation, velocity=(vx, vy, vyaw))
        return {"ok": True}

    def _h_loco_stop_move(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_loco()
        with self._teleop_lock:
            generation = self._claim_motion_slot(_caller_id(envelope))
            self._stop_teleop(immediate=False)
            self._publish_tracking(dora_node)
        self._stop_locomotion(generation)
        return {"ok": True}

    def _stop_locomotion(self, generation):
        self._run_motion_rpc(generation, self._loco, "StopMove")
        self._record_motion_state(generation, velocity=(0.0, 0.0, 0.0))

    def _h_loco_set_stand_height(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if "height_m" not in params:
            raise _InvalidParamsError("missing 'height_m'")
        h_raw = params["height_m"]
        if isinstance(h_raw, bool) or not isinstance(h_raw, (int, float)):
            raise _InvalidParamsError("'height_m' must be a number")
        h = float(h_raw)
        if math.isnan(h) or math.isinf(h):
            raise _InvalidParamsError("'height_m' must be finite")
        if not (0.4 <= h <= 0.9):
            raise _VendorError(
                "OUT_OF_BOUNDS",
                f"height_m {h} out of safe range [0.4, 0.9]",
                {"field": "height_m", "value": h, "min": 0.4, "max": 0.9},
            )
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "SetStandHeight", h)
        return {"ok": True, "height_m": h}

    def _h_loco_set_balance_mode(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if "mode" not in params:
            raise _InvalidParamsError("missing 'mode' (0 = static, 1 = dynamic)")
        mode_raw = params["mode"]
        if isinstance(mode_raw, bool) or not isinstance(mode_raw, int):
            raise _InvalidParamsError(
                f"'mode' must be 0 or 1, got {mode_raw!r}"
            )
        try:
            bm = G1BalanceMode(int(mode_raw))
        except ValueError:
            raise _InvalidParamsError(
                f"'mode' must be 0 or 1, got {mode_raw!r}"
            )
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "SetBalanceMode", int(bm))
        return {"ok": True, "mode": int(bm)}

    def _h_loco_wave_hand(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        turn_raw = params.get("turn_flag", False)
        if not isinstance(turn_raw, bool):
            raise _InvalidParamsError("'turn_flag' must be bool")
        turn_flag = bool(turn_raw)
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "WaveHand", turn_flag)
        return {"ok": True}

    def _h_loco_shake_hand(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        stage = params.get("stage", 0)
        if not isinstance(stage, int) or isinstance(stage, bool):
            raise _InvalidParamsError("'stage' must be int")
        self._require_loco()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._loco, "ShakeHand", int(stage))
        return {"ok": True, "stage": int(stage)}

    # ---- vendor verb handlers: FSM introspection ----

    def _h_fsm_get_id(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_loco()
        try:
            fsm_id = int(self._loco.GetFsmId())
        except Exception as exc:  # noqa: BLE001
            raise _VendorError("VENDOR_UNREACHABLE", f"GetFsmId failed: {exc}") from exc
        return {"fsm_id": fsm_id}

    def _h_fsm_set_id(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if "fsm_id" not in params:
            raise _InvalidParamsError("missing 'fsm_id'")
        if not isinstance(params["fsm_id"], int) or isinstance(params["fsm_id"], bool):
            raise _InvalidParamsError("'fsm_id' must be int")
        fsm_id = int(params["fsm_id"])
        self._require_loco()
        with self._teleop_lock:
            generation = self._claim_motion_slot(_caller_id(envelope))
            if fsm_id == G1FsmId.DAMP.value:
                self._stop_teleop()
                self._publish_tracking(dora_node)
        self._run_motion_rpc(generation, self._loco, "SetFsmId", fsm_id)
        self._record_motion_state(generation, fsm_id=fsm_id)
        return {"ok": True, "fsm_id": fsm_id}

    # ---- vendor verb handlers: motion_switcher ----

    def _h_ms_check(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_switcher()
        try:
            mode = self._switcher.CheckMode()
        except Exception as exc:  # noqa: BLE001
            raise _VendorError("VENDOR_UNREACHABLE", f"CheckMode failed: {exc}") from exc
        # CheckMode may return either str or (code, name) tuple
        if isinstance(mode, tuple):
            mode_name = str(mode[1]) if len(mode) >= 2 else ""
        else:
            mode_name = str(mode or "")
        return {"current_mode": mode_name}

    def _h_ms_select(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if "mode" not in params:
            raise _InvalidParamsError("missing 'mode'")
        try:
            m = G1MotionMode(str(params["mode"]))
        except ValueError:
            raise _InvalidParamsError(
                f"unknown mode {params['mode']!r}; "
                f"expected one of {[x.value for x in G1MotionMode]}"
            )
        self._require_switcher()
        generation = self._claim_motion_slot(_caller_id(envelope))
        self._run_motion_rpc(generation, self._switcher, "SelectMode", m.value)
        return {"ok": True, "mode": m.value}

    def _h_ms_release(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        self._require_switcher()
        try:
            self._switcher.ReleaseMode()
        except Exception as exc:  # noqa: BLE001
            raise _VendorError("VENDOR_UNREACHABLE", f"ReleaseMode failed: {exc}") from exc
        return {"ok": True}

    # ---- vendor verb handlers: audio ----

    def _h_audio_set_silent(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if "silent" not in params:
            raise _InvalidParamsError("missing 'silent'")
        if not isinstance(params["silent"], bool):
            raise _InvalidParamsError("'silent' must be bool")
        silent = bool(params["silent"])
        self._require_switcher()
        try:
            self._switcher.SetSilent(silent)
        except Exception as exc:  # noqa: BLE001
            raise _VendorError("VENDOR_UNREACHABLE", f"SetSilent failed: {exc}") from exc
        return {"ok": True, "silent": silent}

    # ---- Phase 2 (Path B) — direct rt/lowcmd verbs ----

    def _h_lowcmd_disable(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        """Swap the lowcmd routine to :class:`Off` (all motors disabled).

        Safe to call any time. Robot will fall passively under gravity
        with zero motor torque. Use as the "stop everything" reset.
        """
        self._require_lowcmd()
        from ._lowcmd import Off  # noqa: PLC0415
        self._claim_lowcmd_slot(envelope)
        self._lowcmd.set_routine(Off())
        return {"ok": True, "routine": "off"}

    def _h_lowcmd_hold_zero(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        """Interpolate to zero-pose and hold.

        ``duration_s`` (optional, float, default 3.0): interpolation time.
        After ``duration_s``, every motor holds q=0 with default Kp/Kd —
        this is the canonical "zero posture" from the Unitree low-level
        example's Stage 1.
        """
        duration_s = params.get("duration_s", 3.0)
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise _InvalidParamsError("'duration_s' must be a number")
        if duration_s <= 0:
            raise _InvalidParamsError("'duration_s' must be > 0")
        self._require_lowcmd()
        from ._lowcmd import G1_NUM_MOTOR, HoldPose  # noqa: PLC0415
        self._claim_lowcmd_slot(envelope)
        self._lowcmd.set_routine(
            HoldPose(target_q=[0.0] * G1_NUM_MOTOR, duration_s=float(duration_s))
        )
        return {"ok": True, "routine": "hold_pose", "target": "zero", "duration_s": float(duration_s)}

    def _h_lowcmd_stand_ready(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        """Interpolate to G1's stable bent-knee standing pose and hold.

        ``duration_s`` (optional, float, default 3.0): interpolation time.
        Target joint values come from :const:`unitree_g1_node._lowcmd.STAND_READY_POSE`
        — pair with a MuJoCo scene `<keyframe name="home">` whose qpos
        matches (see ``unitree_g1_node._lowcmd.stand_ready_keyframe_qpos``)
        so the sim's initial state and the dora-node's hold target agree.
        Without that pairing the robot will fall before the dora node can
        catch it.
        """
        duration_s = params.get("duration_s", 3.0)
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise _InvalidParamsError("'duration_s' must be a number")
        if duration_s <= 0:
            raise _InvalidParamsError("'duration_s' must be > 0")
        self._require_lowcmd()
        from ._lowcmd import HoldPose, STAND_READY_POSE  # noqa: PLC0415
        self._claim_lowcmd_slot(envelope)
        self._lowcmd.set_routine(HoldPose(
            target_q=list(STAND_READY_POSE),
            duration_s=float(duration_s),
        ))
        return {
            "ok": True,
            "routine": "hold_pose",
            "target": "stand_ready",
            "duration_s": float(duration_s),
        }

    def _h_lowcmd_swing_ankles(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        """Oscillate ankle joints (PR then AB mode).

        Robot should already be in a stable pose (call ``hold_zero``
        first). Continuous routine — runs until another lowcmd verb
        swaps it out. Optional params:
          - ``cycle_s`` (float, default 1.0)
          - ``max_pitch_deg`` (float, default 30.0)
          - ``max_roll_deg`` (float, default 10.0)
        """
        cycle_s = params.get("cycle_s", 1.0)
        max_pitch_deg = params.get("max_pitch_deg", 30.0)
        max_roll_deg = params.get("max_roll_deg", 10.0)
        for name, val in (("cycle_s", cycle_s),
                          ("max_pitch_deg", max_pitch_deg),
                          ("max_roll_deg", max_roll_deg)):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise _InvalidParamsError(f"'{name}' must be a number")
        if cycle_s <= 0:
            raise _InvalidParamsError("'cycle_s' must be > 0")
        self._require_lowcmd()
        from ._lowcmd import SwingAnkles  # noqa: PLC0415
        self._claim_lowcmd_slot(envelope)
        self._lowcmd.set_routine(SwingAnkles(
            cycle_s=float(cycle_s),
            max_pitch_deg=float(max_pitch_deg),
            max_roll_deg=float(max_roll_deg),
        ))
        return {
            "ok": True, "routine": "swing_ankles",
            "cycle_s": float(cycle_s),
            "max_pitch_deg": float(max_pitch_deg),
            "max_roll_deg": float(max_roll_deg),
        }

    def _h_lowcmd_set_pose(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        """Interpolate to a custom 29-joint target pose and hold.

        Params:
          - ``q`` (list of 29 floats, radians) — target joint positions
          - ``duration_s`` (optional, float, default 3.0)
        """
        from ._lowcmd import G1_NUM_MOTOR, HoldPose  # noqa: PLC0415
        q = params.get("q")
        if not isinstance(q, list):
            raise _InvalidParamsError("'q' must be a list of joint positions")
        if len(q) != G1_NUM_MOTOR:
            raise _InvalidParamsError(
                f"'q' must have exactly {G1_NUM_MOTOR} elements (got {len(q)})"
            )
        target = []
        for i, v in enumerate(q):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _InvalidParamsError(f"'q[{i}]' must be a number")
            target.append(float(v))
        duration_s = params.get("duration_s", 3.0)
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
            raise _InvalidParamsError("'duration_s' must be a number")
        if duration_s <= 0:
            raise _InvalidParamsError("'duration_s' must be > 0")
        self._require_lowcmd()
        self._claim_lowcmd_slot(envelope)
        self._lowcmd.set_routine(HoldPose(target_q=target, duration_s=float(duration_s)))
        return {"ok": True, "routine": "hold_pose", "target": "custom", "duration_s": float(duration_s)}

    # ---- lease-gated streaming ----

    def _require_stream_lease(self, envelope: dict) -> str:
        token = (envelope.get("auth") or {}).get("cmd_token")
        with self._slot_lock:
            if not isinstance(token, str) or not token or self._slot_holder != token:
                raise _ControllerBusyError("streaming requires the current ARP controller lease")
        return token

    def _require_stream_ready(self, envelope):
        token = self._require_stream_lease(envelope)
        if not self._teleop_available:
            raise _VendorError("VENDOR_UNREACHABLE", "streaming input or backend not configured")
        if self._stream_owner is not None:
            raise _ControllerBusyError("disable streaming before enabling it again")
        if self._teleop.releasing:
            raise _ControllerBusyError("wait for the arm overlay to finish releasing")
        if self._lowcmd is not None and self._lowcmd.current_routine_name != "off":
            raise _ControllerBusyError("disable lowcmd before enabling streaming")
        return token

    def _h_teleop_enable(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        if not isinstance(params, dict):
            raise _InvalidParamsError("teleop.enable params must be an object")
        unknown = params.keys() - {"mode", "watchdog_timeout_ms", "max_delta_rad_per_tick"}
        if unknown:
            raise _InvalidParamsError(f"unknown teleop.enable params: {', '.join(sorted(unknown))}")
        mode = params.get("mode")
        timeout = params.get("watchdog_timeout_ms", 100)
        delta = params.get("max_delta_rad_per_tick", 0.08)
        if mode not in ("arm_sdk", "lowcmd_sim"):
            raise _InvalidParamsError("mode must be arm_sdk or lowcmd_sim")
        if type(timeout) is not int or not 10 <= timeout <= 250:
            raise _InvalidParamsError("watchdog_timeout_ms must be an integer in [10, 250]")
        if type(delta) not in (int, float) or not 0 < delta <= 0.08:
            raise _InvalidParamsError("max_delta_rad_per_tick must be in (0, 0.08]")
        guard = SafetyGuard(watchdog_timeout_ms=timeout, max_delta_rad_per_tick=delta)
        if self._lowcmd is not None:
            with self._teleop_lock:
                self._require_stream_ready(envelope)
                generation = self._motion_generation
            self._lowcmd.stop()
        with self._teleop_lock:
            token = self._require_stream_ready(envelope)
            if self._lowcmd is not None and generation != self._motion_generation:
                raise _ControllerBusyError("command interrupted by a safety stop")
            now_ns = time.monotonic_ns()
            try:
                self._teleop.enable(mode, now_ns)
            except RuntimeError as exc:
                raise _VendorError("VENDOR_UNREACHABLE", str(exc)) from exc
            self._stream_guard = guard
            self._stream_owner = token
            self._stream_enabled_ns = now_ns
            self._stream_next_step_ns = now_ns
            self._pending_action = None
            self._stream_last_frame_ns = now_ns
            self._stream_source_ns = 0
            self._stream_previous_source_ns = 0
            self._stream_watchdog_ns = timeout * 1_000_000
            self._stream_metadata = {}
            self._telemetry_lost_ns = None
            self._stop_gesture.reset()
            self._unleased_reported = False
        return {"ok": True, "mode": mode}

    def _h_teleop_disable(self, params: dict, envelope: dict, dora_node: Any) -> dict:
        with self._teleop_lock:
            self._require_stream_lease(envelope)
            self._disable_teleop()
            self._publish_tracking(dora_node)
        return {"ok": True}

    def _disable_teleop(self):
        self._clear_stream_owner()
        if self._stream_guard is not None:
            self._stream_guard.freeze()
            self._teleop.disable()

    def _clear_stream_owner(self):
        self._stream_owner = None
        self._pending_action = None
        self._telemetry_lost_ns = None
        self._unleased_reported = False
        self._stop_gesture.reset()

    def _claim_lowcmd_slot(self, envelope):
        with self._teleop_lock:
            self._claim_motion_slot(_caller_id(envelope))
            self._stop_teleop(immediate=False)
            if self._teleop is not None and self._teleop.releasing:
                raise _ControllerBusyError("wait for the arm overlay to finish releasing")
            # Legacy direct commands explicitly start their publisher.
            if hasattr(self._lowcmd, "start"):
                self._lowcmd.start()

    def _stop_teleop(self, *, immediate=True) -> None:
        with self._teleop_lock:
            self._clear_stream_owner()
            if self._stream_guard is not None:
                self._stream_guard.estop()
            if self._teleop is not None:
                try:
                    self._teleop.stop(immediate=immediate)
                except Exception:
                    logger.exception("failed to release streaming actuator overlay")

    def _publish_tracking(self, node, *, unleased=False):
        with self._teleop_lock:
            if self._stream_guard is None and not unleased:
                return
            md = self._stream_metadata
            safety_state = self._stream_guard.safety_state if self._stream_guard else "FROZEN_LOST"
            if unleased and safety_state != "ESTOPPED":
                safety_state = "FROZEN_LOST"
            payload = {
                "source_id": md.get("source_id", self._robot_id),
                "tracking_state": "LOST" if unleased else md.get("tracking_state", "LOST"),
                "calibrated": bool(md.get("calibration_id")),
                "calibration_id": md.get("calibration_id", ""),
                "safety_state": safety_state,
                "ts_ns": time.time_ns(),
            }
            if "tracking_status" in self._stream_outputs:
                node.send_output("tracking_status", pa.array([json.dumps(payload)]))

    def _on_action_joint(self, event, node):
        with self._stream_transaction(node):
            now_ns = time.monotonic_ns()
            with self._slot_lock:
                leased = self._stream_owner is not None and self._stream_owner == self._slot_holder
            if not leased:
                if not self._unleased_reported:
                    self._unleased_reported = True
                    self._publish_safety_event(node, {"event": "teleop_unleased"})
                    self._publish_tracking(node, unleased=True)
                return

            md = event.get("metadata") or {}
            source = md.get("source_id")
            calibration = md.get("calibration_id")
            tracking = md.get("tracking_state")
            capture_mono = md.get("capture_monotonic_ns")
            capture_utc = md.get("capture_utc_ns")
            value = event.get("value")
            if (
                not isinstance(source, str) or not source or not isinstance(calibration, str)
                or tracking not in ("OK", "DEGRADED", "LOST")
                or type(capture_mono) is not int or type(capture_utc) is not int
                or not isinstance(value, pa.Array) or value.type != pa.float32()
                or len(value) != 25 or value.null_count
            ):
                self._publish_safety_event(node, {"event": "teleop_invalid_frame"})
                return
            if source != self._stream_metadata.get("source_id", source):
                return
            if tracking == "OK" and capture_mono <= self._stream_source_ns:
                return

            # Translate cross-host capture time into the receiver's monotonic clock.
            age_ns = time.time_ns() - capture_utc
            if age_ns < 0 and now_ns >= self._next_skew_event_ns:
                self._next_skew_event_ns = now_ns + _SAFETY_EVENT_INTERVAL_NS
                self._publish_safety_event(node, {
                    "event": "teleop_clock_skew",
                    "details": {"source_id": source, "future_ns": -age_ns},
                })
            frame_ns = now_ns - max(0, age_ns)
            fresh = (
                capture_mono > self._stream_source_ns
                and self._stream_enabled_ns <= frame_ns
                and -_MAX_FUTURE_SKEW_NS <= age_ns <= self._stream_watchdog_ns
            )
            if fresh:
                self._stream_last_frame_ns = frame_ns
                self._stream_previous_source_ns = self._stream_source_ns
                self._stream_source_ns = capture_mono
            elif tracking == "OK":
                # Old/future captures may freeze the output but must never drive it.
                frame_ns = now_ns - self._stream_watchdog_ns - 1

            self._stream_metadata = md
            target = value.to_numpy(zero_copy_only=False)
            if tracking != "OK" or not fresh:
                self._pending_action = None
                telemetry = self._read_stream_telemetry(node, now_ns)
                if telemetry is not None:
                    self._filter_action(node, target, tracking, frame_ns, now_ns, telemetry)
            else:
                self._pending_action = (target, tracking, frame_ns)
                self._apply_pending_action(node, now_ns)

    def _apply_pending_action(self, node, now_ns, telemetry=None):
        if self._pending_action is not None and now_ns >= self._stream_next_step_ns:
            target, tracking, frame_ns = self._pending_action
            self._pending_action = None
            self._stream_next_step_ns = now_ns + _TELEOP_TICK_NS
            if telemetry is None:
                telemetry = self._read_stream_telemetry(node, now_ns)
            if telemetry is not None:
                self._filter_action(node, target, tracking, frame_ns, now_ns, telemetry)

    def _filter_action(self, node, target, tracking, frame_ns, now_ns, telemetry):
        current = self._teleop.guard_reference(telemetry.joints)
        target = target.copy()
        target[:12] = telemetry.joints[:12]
        result = self._stream_guard.filter_command(
            target, current, tracking_state=tracking, now_ns=now_ns, frame_ts_ns=frame_ns,
        )
        if result.safety_state in ("ACTIVE", "CLAMPED") and (
            self._teleop.holding or result.reason != "workspace"
        ):
            try:
                self._teleop.apply(result.command_25, now_ns)
            except (RuntimeError, OSError) as exc:
                raise _StreamActuationError("streaming target write failed") from exc
        if result.clamped and now_ns >= self._next_clamp_event_ns:
            self._next_clamp_event_ns = now_ns + _SAFETY_EVENT_INTERVAL_NS
            self._publish_safety_event(node, {"event": "teleop_clamped", "details": {"reason": result.reason}})
        self._publish_tracking(node)
        self._publish_stream_telemetry(node, telemetry)

    def _on_xr_gesture(self, event, node):
        try:
            gesture = json.loads(event["value"][0].as_py())
            is_stop = gesture.get("gesture") == "BOTH_PALMS_STOP" and gesture.get("target_type") == "stop"
            capture_ns = gesture.get("capture_monotonic_ns")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return
        with self._teleop_lock:
            source = self._stream_metadata.get("source_id")
            if self._stream_owner is None or source is None or gesture.get("source_id") != source:
                return
            if not is_stop or type(capture_ns) is not int:
                return
            # Other ports can arrive first. If the action for this gesture
            # already arrived, use the preceding action to detect a missed palm frame.
            preceding_action = self._stream_source_ns
            if preceding_action == capture_ns:
                preceding_action = self._stream_previous_source_ns
            if not self._stop_gesture.observe(
                capture_ns, gesture.get("confidence"), after_ns=preceding_action,
            ):
                return
            generation = self._motion_generation
            self._disable_teleop()
            self._publish_tracking(node)
        self._publish_safety_event(node, {"event": "teleop_gesture_stop"})
        if self._loco is not None:
            try:
                self._stop_locomotion(generation)
            except (_VendorError, _ControllerBusyError) as exc:
                self._publish_safety_event(node, {
                    "event": "teleop_gesture_stop_failed",
                    "details": {"reason": str(exc)},
                })

    def _read_stream_telemetry(self, node, now_ns):
        telemetry = self._teleop.telemetry()
        if telemetry is not None:
            self._telemetry_lost_ns = None
        elif self._stream_owner is not None:
            self._pending_action = None
            self._stream_metadata["tracking_state"] = "LOST"
            if self._telemetry_lost_ns is None:
                self._telemetry_lost_ns = now_ns
                self._stream_guard.freeze(timed_out=True)
                self._publish_safety_event(node, {"event": "teleop_telemetry_dropout"})
                self._publish_tracking(node)
            elif now_ns - self._telemetry_lost_ns >= _TELEMETRY_GRACE_NS:
                raise _StreamActuationError("streaming telemetry grace period expired")
        return telemetry

    @contextmanager
    def _stream_transaction(self, node):
        """Keep stream state changes atomic and issue Damp after unlocking."""
        with self._teleop_lock:
            try:
                yield
                return
            except _StreamActuationError as exc:
                if self._stream_owner is None:
                    self._report_overlay_write_error(node, "teleop_disabled_write_failed", time.monotonic_ns())
                    return
                reason = str(exc)
                should_damp = self._begin_damp()
        if should_damp:
            self._damp_locomotion()
            self._publish_safety_event(node, {
                "event": "teleop_backend_unreachable", "details": {"reason": reason},
            })
            self._publish_tracking(node)

    def _report_overlay_write_error(self, node, event, now_ns):
        if now_ns >= self._next_hold_error_ns:
            self._next_hold_error_ns = now_ns + _SAFETY_EVENT_INTERVAL_NS
            self._publish_safety_event(node, {"event": event})

    def _publish_stream_telemetry(self, node, telemetry):
        if telemetry is None or telemetry.capture_monotonic_ns <= self._last_telemetry_ns:
            return
        self._last_telemetry_ns = telemetry.capture_monotonic_ns
        metadata = {
            "source_id": self._robot_id,
            "capture_monotonic_ns": telemetry.capture_monotonic_ns,
            "capture_utc_ns": telemetry.capture_utc_ns,
        }
        if "joint_state" in self._stream_outputs:
            node.send_output("joint_state", pa.array(telemetry.joints, type=pa.float32()), metadata)
        imu = telemetry.imu
        if "imu_state" in self._stream_outputs and len(imu) == 10 and np.isfinite(imu).all():
            node.send_output("imu_state", pa.array(imu, type=pa.float32()), metadata)

    def tick_teleop_once(self, node, *, now_ns=None):
        with self._stream_transaction(node):
            now_ns = time.monotonic_ns() if now_ns is None else now_ns
            telemetry = self._read_stream_telemetry(node, now_ns)
            guard = self._stream_guard
            if telemetry is not None and self._stream_owner is not None:
                if now_ns - self._stream_last_frame_ns > self._stream_watchdog_ns:
                    self._pending_action = None
                    if guard.safety_state != "FROZEN_TIMEOUT":
                        self._stream_metadata["tracking_state"] = "LOST"
                        guard.freeze(timed_out=True)
                        self._publish_tracking(node)
                else:
                    self._apply_pending_action(node, now_ns, telemetry)
            if telemetry is not None or self._teleop.releasing:
                try:
                    self._teleop.tick(now_ns)
                except (RuntimeError, OSError) as exc:
                    raise _StreamActuationError("streaming hold or release write failed") from exc
            elif self._stream_owner is not None:
                try:
                    self._teleop.hold_during_dropout(now_ns)
                except (RuntimeError, OSError):
                    self._report_overlay_write_error(node, "teleop_frozen_hold_write_failed", now_ns)
            self._publish_stream_telemetry(node, telemetry)

    def _teleop_loop(self, node):
        while not self._stop_event.wait(_TELEOP_TICK_NS / 1e9):
            try:
                self.tick_teleop_once(node)
            except Exception:
                logger.exception("streaming telemetry tick failed")

    # ---- helpers: precondition / slot / safety ----

    def _require_loco(self) -> None:
        if self._loco is None:
            raise _VendorError("VENDOR_UNREACHABLE", "LocoClient not configured")

    def _require_switcher(self) -> None:
        if self._switcher is None:
            raise _VendorError("VENDOR_UNREACHABLE", "MotionSwitcherClient not configured")

    def _require_lowcmd(self) -> None:
        if self._lowcmd is None:
            raise _VendorError(
                "VENDOR_UNREACHABLE",
                "LowCmdController not configured (no rt/lowcmd publisher wired)",
            )

    def _claim_motion_slot(self, caller: str) -> int:
        """Claim the controller slot for `caller`.

        Raises _ControllerBusyError if a different caller already holds the slot.
        Activates the watchdog (set_motion_active=True) on a fresh claim so the
        heartbeat lapse → safe-stop path is armed. No-op if caller already
        holds (re-entrant commands from the same controller are fine).
        """
        with self._slot_lock:
            if self._damping or (self._slot_holder is None and self._motion_rpcs):
                raise _ControllerBusyError("a safety stop is in progress")
            held_by = self._slot_holder
            if held_by is None:
                self._slot_holder = caller
            elif held_by != caller:
                raise _ControllerBusyError(
                    f"controller slot held by {held_by!r}; caller {caller!r} must wait"
                )
            if self._watchdog is not None:
                if held_by is None:
                    self._watchdog.set_motion_active(True)
                self._watchdog.beat()
            return self._motion_generation

    def _run_motion_rpc(self, generation, client, method, /, *args, **kwargs):
        with self._slot_lock:
            if generation != self._motion_generation:
                raise _ControllerBusyError("command interrupted by a safety stop")
            self._motion_rpcs += 1
        try:
            getattr(client, method)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise _VendorError("VENDOR_UNREACHABLE", f"{method} failed: {exc}") from exc
        finally:
            interrupted = self._finish_motion_rpc(generation)
        if interrupted:
            raise _ControllerBusyError("command interrupted by a safety stop")

    def _finish_motion_rpc(self, generation):
        with self._slot_lock:
            self._motion_rpcs -= 1
            interrupted = generation != self._motion_generation
            if not interrupted or self._motion_rpcs:
                return interrupted
            # A late RPC can affect the robot after it received the first Damp.
            # Keep new claims blocked until all interrupted RPCs and Damp finish.
            if self._damping:
                self._damp_again = True
                return True
            self._damping = True
        self._damp_locomotion()
        return True

    def _record_motion_state(self, generation, *, fsm_id=None, velocity=None):
        with self._slot_lock:
            if generation != self._motion_generation:
                raise _ControllerBusyError("command interrupted by a safety stop")
            if fsm_id is not None:
                self._current_fsm_id = fsm_id
            if velocity is not None:
                self._last_velocity = velocity

    def _safe_stop_via_damp(self) -> None:
        """Revoke motion authority and issue G1's software E-stop."""
        with self._teleop_lock:
            should_damp = self._begin_damp()
        if should_damp:
            self._damp_locomotion()

    def _begin_damp(self) -> bool:
        """Commit a safety stop under the teleop lock before making the RPC."""
        with self._slot_lock:
            if self._damping:
                return False
            self._damping = True
            self._motion_generation += 1
            self._slot_holder = None
            self._current_fsm_id = G1FsmId.DAMP.value
            self._last_velocity = (0.0, 0.0, 0.0)
            if self._watchdog is not None:
                self._watchdog.set_motion_active(False)
        self._stop_teleop()
        return True

    def _damp_locomotion(self):
        while True:
            try:
                if self._loco is not None:
                    self._loco.Damp()
            except Exception:  # noqa: BLE001
                logger.exception("LocoClient.Damp() raised during safe-stop")
            with self._slot_lock:
                if not self._damp_again:
                    self._damping = False
                    return
                self._damp_again = False

    def _on_deadman(self) -> None:
        """Internal: invoked by watchdog.on_timeout. Safe-stop + clear slot.

        Does NOT publish the safety event itself — that's tick_watchdog_once's
        job in Task 2.6, where the dora_node handle is available. Mirrors
        A2/Navi.
        """
        self._safe_stop_via_damp()

    # ---- capabilities advert + safety event publishing ----

    def _build_capabilities_advert(self) -> dict:
        """Build the spec §10 capabilities advert.

        Required fields per §10: spec_version, robot_id, vendor, model,
        node_version, commands.
        """
        return {
            "envelope_version": "1.0",
            "spec_version": "1.0.0",
            "robot_id": self._robot_id,
            "vendor": VENDOR,
            "model": MODEL,
            "sdk_version": SDK_VERSION,
            "node_version": NODE_VERSION,
            "ts": _now_iso(),
            "commands": [
                {"verb": v, "safety_tier": _VERB_SAFETY_TIER.get(v, "safe_motion")}
                for v in _ADVERTISED_VERBS + (_TELEOP_VERBS if self._teleop_available else ())
            ],
            "streams": [
                {
                    "name": "robot.state",
                    "schema": "vendor.unitree.g1.lowstate.v1",
                    "rate_hz": self._state_downsample_hz,
                },
                {
                    "name": "robot.state.fsm",
                    "schema": "vendor.unitree.g1.fsm.v1",
                    "rate_hz": self._fsm_poll_hz,
                },
                {
                    "name": "robot.safety_event",
                    "schema": "robot.safety_event.v1",
                    "rate_hz": "on-event",
                },
            ],
            "safety": {
                "heartbeat_timeout_ms": self._heartbeat_timeout_ms,
                "estop_action":   "LocoClient.Damp() / FSM 1",
                "release_action": "LocoClient.Damp() / FSM 1",
            },
        }

    def _publish_safety_event(self, dora_node: Any, payload: dict) -> None:
        with self._seq_lock:
            self._safety_seq += 1
            seq = self._safety_seq
        envelope = _stream_envelope(
            source=self._robot_id,
            stream="robot.safety_event",
            schema="robot.safety_event.v1",
            seq=seq,
            payload=payload,
        )
        if dora_node is not None:
            try:
                dora_node.send_output("safety_event", pa.array([json.dumps(envelope)]))
            except Exception:  # noqa: BLE001
                logger.exception("failed to publish safety_event")

    # ---- Task 2.6 lifecycle: start / stop / state stream / fsm stream ----

    def start(self, dora_node: Any) -> None:
        """Publish capabilities advert (spec §12.1) and spawn background workers.

        Idempotent: a second call is a no-op. Must be called before the
        dora event loop begins consuming cmd_request events.

        If a controller_guard is injected, runs `.check()` first — refuses
        to start while another controller already holds motion_switcher
        mode (the FR-LIFE-2 pre-flight gate).
        """
        if self._started:
            return
        # ControllerGuard pre-flight (Task 2.1) — raises if another
        # controller holds the slot at the OS / motion_switcher layer.
        if self._guard is not None:
            self._guard.check()
        if hasattr(dora_node, "node_config"):
            config = dora_node.node_config()
            self._stream_outputs.intersection_update(config.get("outputs", ()))
            self._teleop_available = self._teleop is not None and "action_joint" in config.get("inputs", ())
        # Spec §12.1: publish capabilities advert exactly once on init.
        advert = self._build_capabilities_advert()
        dora_node.send_output("capabilities", pa.array([json.dumps(advert)]))
        # Spawn background workers (daemon so they don't block process exit).
        self._stop_event.clear()
        self._workers = [
            threading.Thread(
                target=self._state_loop,
                args=(dora_node,),
                name="unitree-g1-state-loop",
                daemon=True,
            ),
            threading.Thread(
                target=self._fsm_loop,
                args=(dora_node,),
                name="unitree-g1-fsm-loop",
                daemon=True,
            ),
            threading.Thread(
                target=self._watchdog_loop,
                args=(dora_node,),
                name="unitree-g1-watchdog-loop",
                daemon=True,
            ),
        ]
        if self._teleop is not None and (self._teleop_available or self._stream_outputs):
            self._workers.append(threading.Thread(
                target=self._teleop_loop, args=(dora_node,), name="unitree-g1-teleop", daemon=True,
            ))
        for t in self._workers:
            t.start()
        self._started = True

    def stop(self) -> None:
        """Signal background workers to stop and wait briefly for them to drain."""
        self._stop_event.set()
        for t in self._workers:
            t.join(timeout=2.0)
        self._workers = []
        self._stop_teleop()
        self._started = False

    def publish_state_once(self, dora_node: Any) -> None:
        """One-shot rt/lowstate poll + publish. Test seam.

        On success: translates to vendor.unitree.g1.lowstate.v1 shape and
        emits a §7.3 stream envelope on the `state` output (stream=
        'robot.state'). Resets the vendor_unreachable gate so a future
        failure can re-emit.

        On read failure: emits state_read_failed (spec §11) and, once per
        unhealthy episode, vendor_unreachable. A `None` return from the
        sub (no message yet) is a quiet skip — first-message lag must not
        spam state_read_failed.

        No DDS sub injected: treated as a persistent failure
        (state_read_failed + vendor_unreachable once).
        """
        if self._lowstate_sub is None:
            self._publish_safety_event(dora_node, {
                "event": "state_read_failed",
                "details": {"reason": "lowstate_sub not configured"},
            })
            if not self._vendor_unreachable_published:
                self._publish_safety_event(dora_node, {
                    "event": "vendor_unreachable",
                    "details": {"reason": "lowstate_sub not configured"},
                })
                self._vendor_unreachable_published = True
            self._healthy = False
            return
        try:
            lowstate = self._lowstate_sub.latest()
        except Exception as exc:  # noqa: BLE001
            self._publish_safety_event(dora_node, {
                "event": "state_read_failed",
                "details": {"error": f"{type(exc).__name__}: {exc}"},
            })
            if not self._vendor_unreachable_published:
                self._publish_safety_event(dora_node, {
                    "event": "vendor_unreachable",
                    "details": {"reason": str(exc)},
                })
                self._vendor_unreachable_published = True
            self._healthy = False
            return
        if lowstate is None:
            # No message yet — quiet skip. We don't spam state_read_failed
            # before the first DDS message arrives; vendor_unreachable is
            # reserved for actual errors (exception or no sub wired).
            return
        # Recover from a prior unhealthy state — the gate re-arms.
        if self._vendor_unreachable_published:
            self._vendor_unreachable_published = False
        self._healthy = True
        payload = self._build_lowstate_payload(lowstate)
        self._publish_state(dora_node, payload)

    def publish_fsm_once(self, dora_node: Any) -> None:
        """One-shot FSM poll + publish. Test seam.

        Polls LocoClient.GetFsmId / GetFsmMode / GetBalanceMode. Failures
        are SILENT (logged-only). FSM polling is secondary state — if the
        FSM call times out but lowstate still flows, the robot is alive
        and consumers can rely on the lowstate stream. state_read_failed
        is reserved for the lowstate path so apps can distinguish "robot
        alive, FSM RPC flaky" from "robot vanished entirely".
        """
        if self._loco is None:
            return
        try:
            fsm_id = int(self._loco.GetFsmId())
            fsm_mode = int(self._loco.GetFsmMode())
            balance_mode = int(self._loco.GetBalanceMode())
        except Exception:  # noqa: BLE001
            logger.exception("FSM poll failed (silent — not a state_read_failed)")
            return
        # Update local bookkeeping (used by other verbs to report fsm_id).
        self._current_fsm_id = fsm_id
        payload = {
            "fsm_id": fsm_id,
            "fsm_mode": fsm_mode,
            "balance_mode": balance_mode,
        }
        with self._seq_lock:
            self._state_seq += 1
            seq = self._state_seq
        envelope = _stream_envelope(
            source=self._robot_id,
            stream="robot.state.fsm",
            schema="vendor.unitree.g1.fsm.v1",
            seq=seq,
            payload=payload,
        )
        # Multiplex onto the single `state` output. The spec lists this as
        # `robot.state.fsm`, but plugin.yaml only exposes `state` as an
        # output port (spec §6 says "robot/state/<stream>" — multiple
        # state streams are an intent, v1 implementation collapses them
        # and consumers filter on `stream` / `schema`).
        dora_node.send_output("state", pa.array([json.dumps(envelope)]))

    def _build_lowstate_payload(self, lowstate: Any) -> dict:
        """Translate a unitree_sdk2 LowState (or test fake) into
        vendor.unitree.g1.lowstate.v1 shape.

        Tolerates both real LowState objects (.imu_state, .motor_state,
        .mode_machine, .tick, .bms_state) and test stand-ins (G1LowState
        dataclass with .imu, .motors). Missing fields default to zero/
        empty rather than raising — partial state is better than no state.
        """
        imu = getattr(lowstate, "imu_state", None) or getattr(lowstate, "imu", None)
        imu_dict: dict = {}
        if imu is not None:
            imu_dict = {
                "accelerometer": list(getattr(imu, "accelerometer", []) or []),
                "gyroscope":     list(getattr(imu, "gyroscope", []) or []),
                "quaternion":    list(getattr(imu, "quaternion", []) or []),
                "rpy":           list(getattr(imu, "rpy", []) or []),
                "temperature":   int(getattr(imu, "temperature", 0)),
            }
        motors_attr = (
            getattr(lowstate, "motor_state", None)
            or getattr(lowstate, "motors", None)
            or []
        )
        motors: list[dict] = []
        for m in motors_attr:
            # ``temperature`` is a scalar on some unitree_sdk2 builds and a
            # 2-element list ([sensor1, sensor2]) on others (e.g. against
            # unitree_mujoco G1). Reduce list → scalar (take the max, since
            # that's the safety-relevant value); leave scalars untouched.
            temp = getattr(m, "temperature", 0)
            if isinstance(temp, (list, tuple)):
                temp = max(temp) if temp else 0
            motors.append({
                "q":           float(getattr(m, "q", 0.0)),
                "dq":          float(getattr(m, "dq", 0.0)),
                "tau_est":     float(getattr(m, "tau_est", 0.0)),
                "temperature": int(temp),
                "mode":        int(getattr(m, "mode", 0)),
                "lost":        bool(getattr(m, "lost", False)),
            })
        return {
            "mode_machine": int(getattr(lowstate, "mode_machine", 0)),
            "tick":         int(getattr(lowstate, "tick", 0)),
            "imu":          imu_dict,
            "motors":       motors,
            # bms_state intentionally opaque pass-through if present.
            "bms_state":    getattr(lowstate, "bms_state", None),
        }

    def _publish_state(self, dora_node: Any, payload: dict) -> None:
        with self._seq_lock:
            self._state_seq += 1
            seq = self._state_seq
        envelope = _stream_envelope(
            source=self._robot_id,
            stream="robot.state",
            schema="vendor.unitree.g1.lowstate.v1",
            seq=seq,
            payload=payload,
        )
        dora_node.send_output("state", pa.array([json.dumps(envelope)]))

    def _state_loop(self, dora_node: Any) -> None:
        """State publisher worker — downsamples lowstate to ≤state_downsample_hz."""
        period_s = 1.0 / max(self._state_downsample_hz, 1.0)
        while not self._stop_event.wait(period_s):
            try:
                self.publish_state_once(dora_node)
            except Exception:  # noqa: BLE001
                logger.exception("state publish loop failed")

    def _fsm_loop(self, dora_node: Any) -> None:
        """FSM poller worker — ≤fsm_poll_hz."""
        period_s = 1.0 / max(self._fsm_poll_hz, 0.1)
        while not self._stop_event.wait(period_s):
            try:
                self.publish_fsm_once(dora_node)
            except Exception:  # noqa: BLE001
                logger.exception("FSM publish loop failed")

    def tick_watchdog_once(self, dora_node: Any) -> bool:
        """One-shot watchdog tick. Test seam.

        Returns True iff the deadman fired this tick. On fire, publishes
        a deadman_timeout safety event (spec §11) with the controller
        identity that held the slot at the moment of fire.

        C-1 fix (mirrors A2/Navi): snapshot the slot holder BEFORE
        tick() because _on_deadman is called from inside tick() and
        clears _slot_holder; reading it afterward would always yield
        None.
        """
        if self._watchdog is None:
            return False
        with self._slot_lock:
            holder_before_tick = self._slot_holder
        fired = self._watchdog.tick()
        if fired:
            self._publish_tracking(dora_node)
            self._publish_safety_event(dora_node, {
                "event": "deadman_timeout",
                "controller": holder_before_tick,
            })
        return fired

    def _watchdog_loop(self, dora_node: Any) -> None:
        """Watchdog tick worker — 10 Hz (matches A2 + Navi)."""
        while not self._stop_event.wait(0.1):
            try:
                self.tick_watchdog_once(dora_node)
            except Exception:  # noqa: BLE001
                logger.exception("watchdog tick loop failed")

    # ---- response builders ----

    def _ok_response(self, request: dict, data: dict) -> dict:
        response: dict[str, Any] = {
            "envelope_version": "1.0",
            "spec_version": request.get("spec_version", "1.0.0"),
            "request_id": request.get("request_id", ""),
            "ok": True,
            "code": "0",
            "msg": "",
            "ts": _now_iso(),
            "data": data,
        }
        trace = request.get("trace_id")
        if trace is not None:
            response["trace_id"] = trace
        return response

    def _error_response(
        self,
        request: dict,
        code: str,
        msg: str,
        extra_data: Optional[dict] = None,
    ) -> dict:
        response: dict[str, Any] = {
            "envelope_version": "1.0",
            "spec_version": request.get("spec_version", "1.0.0"),
            "request_id": request.get("request_id", ""),
            "ok": False,
            "code": code,
            "msg": msg,
            "ts": _now_iso(),
            "data": dict(extra_data) if extra_data else {},
        }
        trace = request.get("trace_id")
        if trace is not None:
            response["trace_id"] = trace
        return response

    def _send_response(self, node: Any, response: dict) -> None:
        node.send_output("cmd_response", pa.array([json.dumps(response)]))


# ---- internal exception types ----


class _VendorError(Exception):
    """Vendor SDK rejected the call; maps to spec code VENDOR_ERROR."""

    def __init__(self, code: Any, msg: str, details: Optional[dict] = None) -> None:
        super().__init__(msg)
        self.code = code
        self.msg = msg
        self.details = details or {}


class _ControllerBusyError(Exception):
    """Slot held by another caller; maps to spec code CONTROLLER_BUSY."""


class _InvalidParamsError(Exception):
    """Bad/missing params; maps to spec code INVALID_PARAMS."""


class _StreamActuationError(Exception):
    """The active stream can no longer safely drive actuators."""


# ---- module helpers ----


def _spec_major_compatible(spec_version: str, supported_major: int) -> bool:
    try:
        major = int(spec_version.split(".", 1)[0])
    except (AttributeError, ValueError):
        return False
    return major == supported_major


def _caller_id(envelope: dict) -> str:
    """Identity of the request's caller for slot-ownership purposes.

    Per spec §7.1 `auth` is an object (may be empty); some clients send
    `null` explicitly. Falls back to request_id when no cmd_token.
    """
    auth = envelope.get("auth") or {}
    return auth.get("cmd_token") or envelope.get("request_id", "")


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _stream_envelope(
    *, source: str, stream: str, schema: str, seq: int, payload: dict
) -> dict:
    """Build a §7.3 stream envelope."""
    return {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "source": source,
        "stream": stream,
        "schema": schema,
        "seq": seq,
        "ts": _now_iso(),
        "payload": payload,
    }


def main() -> None:
    """Dora-rs entry point (Task 2.6).

    Lazy-imports unitree_sdk2_python (LocoClient + MotionSwitcherClient).
    Publishes the capabilities advert via start(), spawns the state-loop
    / fsm-loop / watchdog-loop workers, then runs the dora event loop
    processing cmd_request events.

    Env hooks:
      - UNITREE_G1_DISABLE_DDS=1   skip unitree_sdk2_python entirely. The
                                    dora node boots and capabilities +
                                    heartbeat + dedup still work, but
                                    motion + state surface VENDOR_UNREACHABLE
                                    / vendor_unreachable. Used for offline
                                    integration smoke tests.

    dora.Node is imported lazily so client/-only (Mode C) imports do not
    trigger a dora dependency. The rt/lowstate DDS subscriber is NOT
    wired here yet — the state-loop will publish state_read_failed /
    vendor_unreachable until a future revision adds the DDS sub. This is
    intentional for the v1 cut: capability + verb conformance lands now
    and Mode A state-stream wiring follows in a separate task.
    """
    if os.environ.get("UNITREE_G1_RNC1") == "1":
        from .rnc1 import main as rnc1_main  # noqa: PLC0415

        return rnc1_main()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    from ._arm_sdk import ArmSdkDex1Controller, DdsArmSdkBackend, LowCmdSimBackend

    loco = switcher = lowstate_sub = lowcmd_controller = teleop_controller = None
    mujoco_sim = None
    if os.environ.get("UNITREE_G1_MUJOCO_SIM", "0") == "1":
        from unitree_g1_node._lowcmd import LowCmdController  # noqa: PLC0415
        from unitree_g1_node._offline_sdk import FakeLowCmd  # noqa: PLC0415
        from unitree_g1_node.client.mujoco_sim import MujocoG1Sim  # noqa: PLC0415

        mujoco_sim = MujocoG1Sim(
            scene_path=os.environ.get("G1_MUJOCO_SCENE", ""),
            viewer=os.environ.get("G1_MUJOCO_VIEWER", "0") == "1",
            realtime=os.environ.get("G1_MUJOCO_REALTIME", "1") != "0",
        )
        loco = mujoco_sim.loco_client
        switcher = mujoco_sim.motion_switcher
        lowstate_sub = mujoco_sim.lowstate_sub
        lowcmd_controller = LowCmdController(
            publisher=mujoco_sim.lowcmd_publisher,
            lowstate_provider=lowstate_sub,
            low_cmd_factory=lambda: FakeLowCmd(),
            crc_fn=lambda _lc: 0,
            control_dt_s=0.005,
        )
        teleop_controller = ArmSdkDex1Controller(lowcmd_sim=LowCmdSimBackend(mujoco_sim))
        logger.info("UNITREE_G1_MUJOCO_SIM=1 — wired MuJoCo sim backend")
    elif os.environ.get("UNITREE_G1_DISABLE_DDS", "0") == "1":
        # Offline mode (conformance runs, Mode B demos): inject in-package
        # fakes so motion verbs claim the slot and arm the watchdog
        # naturally. FakeLowStateSub.latest() returns None which the
        # state-loop treats as a quiet skip (no state_read_failed spam).
        # Parallels A2's A2_FAKE_HTTP=1 hook (commit 0f9dfa4).
        from unitree_g1_node._offline_sdk import (  # noqa: PLC0415
            FakeLocoClient,
            FakeLowCmd,
            FakeLowCmdPublisher,
            FakeLowStateSub,
            FakeMotionSwitcherClient,
        )
        from unitree_g1_node._lowcmd import LowCmdController  # noqa: PLC0415
        loco = FakeLocoClient()
        switcher = FakeMotionSwitcherClient()
        lowstate_sub = FakeLowStateSub()
        lowcmd_controller = LowCmdController(
            publisher=FakeLowCmdPublisher(),
            lowstate_provider=lowstate_sub,
            low_cmd_factory=lambda: FakeLowCmd(),
            crc_fn=lambda _lc: 0,
        )
        logger.info("UNITREE_G1_DISABLE_DDS=1 — using offline SDK fakes")
    else:
        try:
            # Lazy import — keeps Mode C truly DDS-free and lets offline
            # runs proceed via UNITREE_G1_DISABLE_DDS=1 without
            # unitree_sdk2_python on the import path.
            from unitree_sdk2py.core.channel import (  # noqa: PLC0415
                ChannelFactoryInitialize,
                ChannelPublisher,
            )
            from unitree_sdk2py.g1.loco.g1_loco_client import (  # noqa: PLC0415
                LocoClient,
            )
            # MotionSwitcherClient ships under `comm.motion_switcher`, not
            # `g1.motion_switcher` — fixing the lift-and-shift path bug
            # that previously caused the entire DDS init block to silently
            # fail with `No module named 'unitree_sdk2py.g1.motion_switcher'`
            # (which then left loco/lowcmd/lowstate ALL unwired, hence the
            # state_read_failed spam + VENDOR_UNREACHABLE on every motion verb).
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (  # noqa: PLC0415
                MotionSwitcherClient,
            )
            from unitree_sdk2py.idl.default import (  # noqa: PLC0415
                unitree_hg_msg_dds__LowCmd_,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (  # noqa: PLC0415
                LowCmd_,
            )
            from unitree_sdk2py.utils.crc import CRC  # noqa: PLC0415
            from unitree_g1_node._lowcmd import LowCmdController  # noqa: PLC0415
            from unitree_g1_node._lowstate_sub import (  # noqa: PLC0415
                make_lowstate_subscriber,
            )

            domain = int(os.environ.get("DDS_DOMAIN_ID", "0"))
            iface = os.environ.get("DDS_NETWORK_INTERFACE", "")
            ChannelFactoryInitialize(domain, iface)
            loco = LocoClient()
            loco.Init()
            switcher = MotionSwitcherClient()
            switcher.Init()

            # Phase 2 (Path B): wire rt/lowstate + rt/lowcmd directly.
            # The lowstate sub kills the state_read_failed spam; the
            # lowcmd publisher + controller enables the direct
            # vendor.unitree.g1.lowcmd.* verbs against the sim/robot.
            lowstate_sub = make_lowstate_subscriber()
            lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
            lowcmd_pub.Init()
            _crc = CRC()
            lowcmd_controller = LowCmdController(
                publisher=lowcmd_pub,
                lowstate_provider=lowstate_sub,
                low_cmd_factory=unitree_hg_msg_dds__LowCmd_,
                crc_fn=_crc.Crc,
            )
            try:
                teleop_controller = ArmSdkDex1Controller(arm_sdk=DdsArmSdkBackend(lowstate_sub))
            except (ImportError, RuntimeError):
                logger.exception("failed to initialize arm overlay and Dex1-1 DDS")
            logger.info(
                "DDS wired (domain=%d iface=%r): LocoClient + MotionSwitcher + "
                "rt/lowstate sub + rt/lowcmd controller all up",
                domain, iface or "(auto)",
            )
        except ImportError as exc:
            logger.warning(
                "unitree_sdk2_python not available (%s); G1 motion + state "
                "surface vendor_unreachable. Set UNITREE_G1_DISABLE_DDS=1 to "
                "silence this warning intentionally.",
                exc,
            )
    node_impl = UnitreeG1Node(
        loco_client=loco,
        motion_switcher=switcher,
        lowstate_sub=lowstate_sub,
        lowcmd_controller=lowcmd_controller,
        teleop_controller=teleop_controller,
    )
    from dora import Node  # lazy — Mode C-safe  # noqa: PLC0415
    dora_node = Node()
    try:
        node_impl.start(dora_node)
        for event in dora_node:
            node_impl.on_event(event, dora_node)
    finally:
        node_impl.stop()
        if lowcmd_controller is not None:
            try:
                lowcmd_controller.stop()
            except Exception:  # noqa: BLE001
                pass
        if mujoco_sim is not None:
            mujoco_sim.close()
