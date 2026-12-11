"""Offline FakeLocoClient + FakeMotionSwitcherClient + FakeLowStateSub.

For conformance runs and Mode B demos. Activated via UNITREE_G1_DISABLE_DDS=1
env var in main(); also re-exported from tests/fakes.py so existing unit
tests continue to import them from the test path.

The fakes record calls + return canned successful responses. They mirror
the subset of unitree_sdk2_python.{LocoClient,MotionSwitcherClient} that
UnitreeG1Node consumes. FakeLowStateSub's `.latest()` returns None by
default — the node treats that as a quiet skip (no state_read_failed
spam) per node.publish_state_once's documented contract.

Mode C SAFETY: this module imports only stdlib (dataclasses + typing).
No unitree_sdk2_python, no DDS, no dora. Importing it does NOT pull
in vendor SDKs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple


@dataclass
class FakeLocoClient:
    """Records calls; backs vendor verb tests + offline conformance runs.

    Mirrors the subset of unitree_sdk2_python.LocoClient that UnitreeG1Node
    consumes. Production wire: each method publishes
    `unitree_api.msg.Request` to rt/api/sport with a JSON 'parameter'
    string and waits for rt/api/sport/response.
    """
    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    fsm_id: int = 4         # default: STAND_UP (FSM 4)
    fsm_mode: int = 0
    balance_mode: int = 0

    def _record(self, name, *args, **kwargs):
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))

    # ---- safety / lifecycle ----
    def Start(self):     self._record("Start")
    def Damp(self):      self._record("Damp");      self.fsm_id = 1
    def StandUp(self):   self._record("StandUp");   self.fsm_id = 4
    def Sit(self):       self._record("Sit");       self.fsm_id = 3
    def StopMove(self):  self._record("StopMove")

    # ---- velocity ----
    def Move(self, vx, vy, vyaw, continous_move=True):
        self._record("Move", vx, vy, vyaw, continous_move=continous_move)

    # ---- pose / gesture ----
    def SetStandHeight(self, h):    self._record("SetStandHeight", h)
    def SetBalanceMode(self, m):    self._record("SetBalanceMode", m); self.balance_mode = int(m)
    def WaveHand(self, turn_flag): self._record("WaveHand", turn_flag)
    def ShakeHand(self, stage):    self._record("ShakeHand", stage)

    # ---- FSM introspection ----
    def GetFsmId(self):       self._record("GetFsmId");       return self.fsm_id
    def GetFsmMode(self):     self._record("GetFsmMode");     return self.fsm_mode
    def GetBalanceMode(self): self._record("GetBalanceMode"); return self.balance_mode
    def SetFsmId(self, fsm_id):
        self._record("SetFsmId", fsm_id); self.fsm_id = int(fsm_id)


@dataclass
class FakeMotionSwitcherClient:
    """Mirrors MotionSwitcherClient: mode select/check/release + silent."""
    calls: List[Tuple[str, tuple, dict]] = field(default_factory=list)
    raises: Optional[BaseException] = None
    current_mode: str = ""

    def _record(self, name, *args, **kwargs):
        if self.raises is not None:
            raise self.raises
        self.calls.append((name, args, kwargs))

    def CheckMode(self):
        self._record("CheckMode")
        return self.current_mode

    def SelectMode(self, name):
        self._record("SelectMode", name); self.current_mode = name
        return 0

    def ReleaseMode(self):
        self._record("ReleaseMode"); self.current_mode = ""
        return 0

    def SetSilent(self, silent):
        self._record("SetSilent", silent)
        return 0


@dataclass
class FakeLowStateSub:
    """Stand-in for the rt/lowstate DDS subscriber. Tests push state via inject()."""
    _latest: Optional[Any] = None
    _callback: Optional[Any] = None

    def Init(self, callback=None, queue_size: int = 10):
        self._callback = callback

    def inject(self, lowstate):
        """Test helper: simulate one DDS message arriving."""
        self._latest = lowstate
        if self._callback is not None:
            self._callback(lowstate)

    def latest(self):
        return self._latest


# ---- Phase 2 (Path B) ----------------------------------------------------


@dataclass
class _FakeMotorCmd:
    mode: int = 0
    tau: float = 0.0
    q: float = 0.0
    dq: float = 0.0
    kp: float = 0.0
    kd: float = 0.0


@dataclass
class FakeLowCmd:
    """Stand-in for ``unitree_hg.msg.LowCmd_`` — populated by Routines."""
    mode_pr: int = 0
    mode_machine: int = 0
    crc: int = 0
    motor_cmd: List[_FakeMotorCmd] = field(
        default_factory=lambda: [_FakeMotorCmd() for _ in range(29)]
    )


@dataclass
class _FakeMotorState:
    q: float = 0.0
    dq: float = 0.0


@dataclass
class FakeLowState:
    """Stand-in for ``unitree_hg.msg.LowState_`` — what FakeLowStateSub.latest() returns."""
    mode_machine: int = 1
    motor_state: List[_FakeMotorState] = field(
        default_factory=lambda: [_FakeMotorState() for _ in range(29)]
    )


@dataclass
class FakeLowCmdPublisher:
    """Records ``Write(low_cmd)`` calls so tests can inspect what the
    LowCmdController emitted. Mirrors the
    ``unitree_sdk2py.core.channel.ChannelPublisher.Write`` surface.
    """
    writes: List[Any] = field(default_factory=list)

    def Init(self) -> None:
        pass

    def Write(self, low_cmd: Any) -> int:
        # Deep-copy the per-motor commands so subsequent overwrites in the
        # caller (the control loop reuses the same LowCmd struct) don't
        # mutate previously-captured snapshots.
        import copy
        self.writes.append(copy.deepcopy(low_cmd))
        return 0
