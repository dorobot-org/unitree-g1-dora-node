"""A fake ``unitree_sdk2py`` for tests, installed only through ``sys.modules``.

It provides only the symbols the driver and the doctor import, and records
what they do: every ``ChannelPublisher`` constructed and every message it
published (deep-copied, so a reused message cannot rewrite history), every
subscriber and its handler, and ``ChannelFactoryInitialize`` calls.
``unitree_g1_node._offline_sdk`` already covers the in-process stand-ins
(``FakeLowCmd``, ``FakeLocoClient``...); this package is for the import paths of
the real SDK, which ``_offline_sdk`` does not provide.

    sdk = fake_unitree_sdk2py.install(monkeypatch)
    sdk.deliver("rt/dex1/left/state", sdk.motor_states(2.7))
    sdk.published("rt/arm_sdk")
"""

from __future__ import annotations

import sys
import types

from . import _state, channel, messages, rpc

__all__ = ["FakeSdk", "install"]

FakeSdk = _state.FakeSdk


def _modules() -> dict[str, dict]:
    go = {
        "MotorCmd_": messages.GoMotorCmd_,
        "MotorCmds_": messages.MotorCmds_,
        "MotorState_": messages.GoMotorState_,
        "MotorStates_": messages.MotorStates_,
    }
    hg = {
        "LowCmd_": messages.LowCmd_,
        "LowState_": messages.LowState_,
        "MotorCmd_": messages.HgMotorCmd_,
        "MotorState_": messages.HgMotorState_,
        "IMUState_": messages.IMUState_,
    }
    return {
        "unitree_sdk2py": {},
        "unitree_sdk2py.core": {},
        "unitree_sdk2py.core.channel": {
            "ChannelPublisher": channel.ChannelPublisher,
            "ChannelSubscriber": channel.ChannelSubscriber,
            "ChannelFactoryInitialize": channel.ChannelFactoryInitialize,
        },
        "unitree_sdk2py.idl": {},
        "unitree_sdk2py.idl.default": {
            "unitree_go_msg_dds__MotorCmd_": messages.unitree_go_msg_dds__MotorCmd_,
            "unitree_go_msg_dds__MotorState_": messages.unitree_go_msg_dds__MotorState_,
            "unitree_hg_msg_dds__LowCmd_": messages.unitree_hg_msg_dds__LowCmd_,
            "unitree_hg_msg_dds__LowState_": messages.unitree_hg_msg_dds__LowState_,
        },
        "unitree_sdk2py.idl.unitree_go": {},
        "unitree_sdk2py.idl.unitree_go.msg": {},
        "unitree_sdk2py.idl.unitree_go.msg.dds_": go,
        "unitree_sdk2py.idl.unitree_hg": {},
        "unitree_sdk2py.idl.unitree_hg.msg": {},
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": hg,
        "unitree_sdk2py.utils": {},
        "unitree_sdk2py.utils.crc": {"CRC": messages.CRC},
        "unitree_sdk2py.rpc": {},
        "unitree_sdk2py.rpc.client": {"Client": rpc.Client},
        "unitree_sdk2py.g1": {},
        "unitree_sdk2py.g1.loco": {},
        "unitree_sdk2py.g1.loco.g1_loco_client": {"LocoClient": rpc.LocoClient},
        "unitree_sdk2py.comm": {},
        "unitree_sdk2py.comm.motion_switcher": {},
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": {
            "MotionSwitcherClient": rpc.MotionSwitcherClient,
        },
    }


def install(monkeypatch) -> FakeSdk:
    """Install the fake modules (undone by ``monkeypatch``) and return a fresh recorder."""
    sdk = FakeSdk()
    monkeypatch.setattr(_state, "current", sdk)
    for name in [n for n in sys.modules if n == "unitree_sdk2py" or n.startswith("unitree_sdk2py.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, attrs in _modules().items():
        module = types.ModuleType(name)
        module.__path__ = []  # a package, so submodule imports resolve through sys.modules
        module.__fake__ = True
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    return sdk
