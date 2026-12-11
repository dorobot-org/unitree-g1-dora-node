"""Mode-C importable types for Unitree G1.

Pure dataclasses + the FsmId enum. Apps that don't need a dora dataflow
can `from unitree_g1_node.client import G1FsmId, G1LowState` and consume
recorded state or DDS subscriptions in their own process.

(Unlike AgiBot A2, Unitree G1 has no separate HTTP client library; motion
control runs through unitree_sdk2_python.LocoClient wired in by
UnitreeG1Node in Mode A/B. Apps that want to drive G1 without dora must
use unitree_sdk2_python directly, which the user installs as a system
dep.)
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class G1FsmId(enum.IntEnum):
    """Unitree G1 FSM identifiers, per spec Appendix B + LocoClient mapping.

    Values are the integer codes the G1 controller publishes / accepts.
    """
    DAMP = 1
    SIT = 3
    STAND_UP = 4
    NORMAL = 500
    # Other values (zero-torque, lock_stand, user-ctrl, etc.) are documented
    # in the spec mapping table but not enumerated here — G1 firmware
    # adds modes over time; round-trip via int rather than enum for
    # forward-compatibility.

    @classmethod
    def safe_from_int(cls, value: int) -> Optional["G1FsmId"]:
        """Return the enum if value is one of ours; None otherwise (forward-compat)."""
        try:
            return cls(value)
        except ValueError:
            return None


class G1BalanceMode(enum.IntEnum):
    """LocoClient.SetBalanceMode argument: 0 = static, 1 = dynamic (continuous)."""
    STATIC = 0
    DYNAMIC = 1


class G1MotionMode(str, enum.Enum):
    """MotionSwitcherClient.SelectMode argument: vendor-defined mode names."""
    NORMAL = "normal"
    AI_SPORT = "ai_sport"
    ADVANCED_SPORT = "advanced_sport"
    MCF = "mcf"


@dataclass
class G1Imu:
    accelerometer: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gyroscope: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quaternion: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # w, x, y, z
    rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    temperature: int = 0


@dataclass
class G1MotorState:
    """Per-joint state. G1 publishes ~29 joints in rt/lowstate."""
    q: float = 0.0    # joint position (rad)
    dq: float = 0.0   # joint velocity (rad/s)
    tau_est: float = 0.0
    temperature: int = 0
    mode: int = 0
    lost: bool = False


@dataclass
class G1LowState:
    """Shape of vendor.unitree.g1.lowstate.v1 stream payload.

    Mirrors the subset of unitree_sdk2 LowState we publish; native message
    has more fields (foot force, battery debug, version info, etc.) which
    we elide unless an app needs them. Apps that want them can subscribe
    to rt/lowstate directly in their own process — this dataclass is the
    SDK-friendly view.
    """
    mode_machine: int = 0
    tick: int = 0
    imu: G1Imu = field(default_factory=G1Imu)
    motors: List[G1MotorState] = field(default_factory=list)
    bms_state: Optional[Dict[str, Any]] = None  # opaque; vendor SDK shape


@dataclass
class G1FsmState:
    """vendor.unitree.g1.fsm.v1 stream payload — polled via LocoClient."""
    fsm_id: int = 0
    fsm_mode: int = 0
    balance_mode: int = 0


@dataclass
class G1Capabilities:
    """Convenience — full advert assembled in node._build_capabilities_advert."""
    vendor: str = "unitree"
    model: str = "g1"
    sdk_version: str = "unitree_sdk2 v2.x"
    supported: List[str] = field(default_factory=list)
    fsm_ids: List[int] = field(default_factory=lambda: [m.value for m in G1FsmId])
    motion_modes: List[str] = field(default_factory=lambda: [m.value for m in G1MotionMode])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
