"""In-memory stubs for unitree_sdk2_python clients, used by node tests.

The actual FakeLocoClient/FakeMotionSwitcherClient/FakeLowStateSub live at
unitree_g1_node._offline_sdk now so that the runtime main() can inject
them via UNITREE_G1_DISABLE_DDS=1. Re-exported here to keep the existing
tests/fakes import path working.
"""

from unitree_g1_node._offline_sdk import (
    FakeLocoClient,
    FakeMotionSwitcherClient,
    FakeLowStateSub,
)

__all__ = ["FakeLocoClient", "FakeMotionSwitcherClient", "FakeLowStateSub"]
