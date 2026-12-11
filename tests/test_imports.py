"""Mode-C import sanity tests."""

def test_client_imports_without_dora():
    import importlib, sys
    for mod in [m for m in list(sys.modules) if m.startswith("unitree_g1_node.client") or m == "dora"]:
        del sys.modules[mod]
    importlib.import_module("unitree_g1_node.client")
    assert "dora" not in sys.modules


def test_fsm_id_round_trip():
    from unitree_g1_node.client import G1FsmId
    for m in G1FsmId:
        assert G1FsmId.safe_from_int(int(m)) is m
    assert G1FsmId.safe_from_int(999) is None  # unknown FSM id


def test_lowstate_dataclass_serializable():
    from unitree_g1_node.client import G1LowState, G1MotorState
    from dataclasses import asdict
    s = G1LowState(motors=[G1MotorState() for _ in range(29)])
    d = asdict(s)
    assert "mode_machine" in d and "motors" in d and "imu" in d
    assert len(d["motors"]) == 29


def test_controller_guard_passes_when_no_switcher():
    from unitree_g1_node.controller_guard import ControllerGuard
    ControllerGuard().check()  # motion_switcher=None -> log + skip


def test_controller_guard_passes_when_mode_empty():
    from unitree_g1_node.controller_guard import ControllerGuard
    from tests.fakes import FakeMotionSwitcherClient
    fms = FakeMotionSwitcherClient(current_mode="")
    ControllerGuard(motion_switcher=fms).check()


def test_controller_guard_fails_when_unknown_holder():
    import pytest
    from unitree_g1_node.controller_guard import ControllerGuard, ControllerGuardError
    from tests.fakes import FakeMotionSwitcherClient
    fms = FakeMotionSwitcherClient(current_mode="normal")
    with pytest.raises(ControllerGuardError):
        ControllerGuard(motion_switcher=fms).check()


def test_controller_guard_accepts_allowed_mode():
    from unitree_g1_node.controller_guard import ControllerGuard
    from tests.fakes import FakeMotionSwitcherClient
    fms = FakeMotionSwitcherClient(current_mode="our-mode")
    ControllerGuard(motion_switcher=fms, allowed_modes=("our-mode", "")).check()


def test_watchdog_importable():
    from unitree_g1_node._watchdog import HeartbeatWatchdog
    fired = []
    wd = HeartbeatWatchdog(timeout_s=0.01, on_timeout=lambda: fired.append(1))
    wd.beat()
    wd.set_motion_active(True)
    assert callable(getattr(wd, "tick", None))


def test_fakes_loco_client_records_calls():
    from tests.fakes import FakeLocoClient
    c = FakeLocoClient()
    c.Damp()
    c.Move(0.1, 0.0, 0.0)
    assert [call[0] for call in c.calls] == ["Damp", "Move"]
    assert c.fsm_id == 1   # Damp set it
