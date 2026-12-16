"""The robot leaves the allowed motion mode while the driver holds the arm overlay (hardware backend only).

Runs the real ``DdsArmSdkBackend``, ``FsmReader`` and ``FsmPoller`` over the fake SDK, on the test clock:
feedback arrives on every tick and the FSM id is read every 25 ticks (0.5 s), as the poller thread does.
"""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

import fake_unitree_sdk2py
import unitree_g1_node._lowstate_sub as lowstate_sub_mod
from test_arm_sdk_dds_contract import ARM, DEX1, DEX1_STATE
from test_rnc1_mode import Rig, request
from test_rnc1_status import KEYS
from unitree_g1_node._arm_sdk import DdsArmSdkBackend
from unitree_g1_node._fsm_reader import FsmPoller, FsmReader, FsmSample
from unitree_g1_node._lowstate_sub import make_lowstate_subscriber
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES

STAND, WALK, DAMP = 500, 501, 1
POLL_TICKS = 25  # FsmPoller's 0.5 s period
LEFT = f"fsm_left_allowlist:{DAMP}"
NO_ID = (3104, None)


@pytest.fixture
def sdk(monkeypatch):
    return fake_unitree_sdk2py.install(monkeypatch)


class HardwareRig(Rig):
    def __init__(self, sdk, monkeypatch, **kwargs):
        self.sdk = sdk
        self.measured = np.zeros(25, dtype=np.float32)
        self.feedback = True
        self.polling = True
        self._until_poll = 0

        def arm(clock):
            # The subscribers stamp and age feedback with the test clock.
            monkeypatch.setattr(lowstate_sub_mod, "time", SimpleNamespace(monotonic_ns=clock, time_ns=clock))
            self.poller = FsmPoller(FsmReader(), clock=clock)
            return DdsArmSdkBackend(make_lowstate_subscriber())

        super().__init__(**{
            "backend_kind": "hardware", "arm": arm, "allowlist": frozenset({STAND, WALK}),
            "fsm": lambda clock: self.poller.sample(), **kwargs,
        })

    def feed(self):
        joints = {m: float(q) for m, q in zip(BODY_MOTOR_INDICES, self.measured[:23], strict=True)}
        assert self.sdk.deliver("rt/lowstate", self.sdk.lowstate(joints))
        for topic, value in zip(DEX1_STATE, self.measured[23:], strict=True):
            assert self.sdk.deliver(topic, self.sdk.motor_states((1.0 - float(value)) * 5.4))

    def tick(self, n=1):
        for _ in range(n):
            if self.feedback:
                self.feed()
            if self.polling and self._until_poll == 0:
                self.poller.poll_once()
            self._until_poll = (self._until_poll or POLL_TICKS) - 1
            super().tick()

    def motion_mode(self, fsm_id):
        """The spotter uses the remote; the driver learns of it with the next poll."""
        self.sdk.rpc_reply = (0, json.dumps({"data": fsm_id})) if isinstance(fsm_id, int) else fsm_id

    def motion_mode_read(self, fsm_id):
        """The robot changes its mode and the poller has read it, but no tick has run since."""
        self.motion_mode(fsm_id)
        self.poller.poll_once()
        self._until_poll = POLL_TICKS - 1

    @property
    def sent_writes(self):
        """Every message that reached the robot: rt/arm_sdk and both Dex1 command topics."""
        return sum(len(self.sdk.published(topic)) for topic in (ARM, *DEX1))

    def last_arm(self):
        cmd = self.sdk.published(ARM)[-1]
        return cmd.motor_cmd[29].q, [cmd.motor_cmd[m].q for m in BODY_MOTOR_INDICES[12:]]

    def estop(self, id, **extra):
        self.send("estop", {"id": id, "reason": "op", **extra})
        return self.statuses()[-1]

    def release(self, id):
        self.send("release", {"id": id, "estop_id": self.status["estop_id"], "latch_id": self.status["latch_id"]})
        return self.statuses()[-1]

    def tick_until_recoverable(self, limit=100):
        for n in range(1, limit + 1):
            self.tick()
            if self.status["recoverable"]:
                return n
        raise AssertionError("never became recoverable")


@pytest.fixture
def rig(sdk, monkeypatch):
    return HardwareRig(sdk, monkeypatch)


# How each state with the overlay in use is reached. Each leaves the driver writing on every tick, except
# "granted" (nothing applied yet).
def _granted(rig):
    rig.grant("g-1")


def _following(rig):
    rig.grant("g-1")
    rig.follow("g-1", 30)
    assert rig.status["state"] == "RUNNING"


def _holding(rig):
    _following(rig)
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    rig.tick(10)
    assert rig.status["state"] == "HOLDING" and rig.status["freeze"] is None


def _dropout(rig):
    _following(rig)
    rig.feedback = False
    rig.tick(10)
    assert rig.status["fault"] is None


def _latched(rig):
    _following(rig)
    status = rig.estop("e-1")
    assert (status["state"], status["freeze"]) == ("ESTOPPED", "confirmed")


def _released(rig):
    _latched(rig)
    rig.release("r-1")
    assert (rig.status["state"], rig.status["freeze"]) == ("HOLDING", "confirmed")


def _ramping_out(rig):
    _following(rig)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.tick(5)
    assert rig.status["mode"] == "releasing"


def _zero_weight(rig):
    _ramping_out(rig)
    rig.tick(21)
    assert rig.status["mode"] == "releasing" and rig.last_arm()[0] == 0.0


ACTIVE = {
    "granted": _granted, "following": _following, "holding": _holding, "dropout": _dropout,
    "latched": _latched, "released": _released, "ramping_out": _ramping_out, "zero_weight": _zero_weight,
}


# -- leaving the allowed mode ---------------------------------------------------------


@pytest.mark.parametrize("state", ACTIVE)
def test_leaving_the_allowed_mode_ends_the_commands_for_good(rig, state):
    ACTIVE[state](rig)
    before = rig.status
    writes = rig.sent_writes
    rig.motion_mode_read(DAMP)
    rig.tick()
    status = rig.statuses()[-1]
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", LEFT, "unconfirmed")
    assert status["grant_id"] is None and status["epoch"] == before["epoch"] + 1
    assert (status["estop_id"], status["latch_id"]) == (before["estop_id"], before["latch_id"])
    assert status["mode"] == "arm_sdk"  # the overlay was never handed back
    if before["mode"] == "releasing":
        assert status["mode_reject"] == {"id": "hb-1", "reason": "interrupted:fault"}
    assert set(status) == KEYS
    assert rig.sent_writes == writes  # not even in the tick that saw it

    rig.follow("g-1", 100)  # the gate may still forward
    assert rig.sent_writes == writes
    assert rig.status["fault"] == LEFT and rig.status["recoverable"] is False
    assert rig.status["epoch"] == status["epoch"]


def test_the_log_claims_no_more_than_the_driver_does(rig, caplog):
    """It stops sending. It does not take the weight back, so the robot may go on with the last message."""
    _following(rig)
    last = rig.last_arm()
    with caplog.at_level(logging.ERROR, logger="unitree_g1_node.rnc1"):
        rig.motion_mode_read(DAMP)
        rig.tick(10)
    (text,) = [r.getMessage() for r in caplog.records if "motion mode" in r.getMessage()]
    assert text == f"the robot left the allowed motion mode (FSM id {DAMP}); no longer commanding the arm"
    assert rig.last_arm() == last and last[0] > 0.0


def test_the_driver_notices_within_one_poll_period(rig):
    _following(rig)
    rig.motion_mode(DAMP)
    for n in range(1, 100):
        rig.follow("g-1", 1)
        if rig.status["fault"] is not None:
            break
    assert rig.status["fault"] == LEFT and n <= POLL_TICKS


def test_a_stop_between_the_reading_and_the_next_tick_freezes_nothing(rig):
    _following(rig)
    writes, epoch = rig.sent_writes, rig.status["epoch"]
    rig.motion_mode_read(DAMP)
    status = rig.estop("e-1")
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", LEFT, "unconfirmed")
    assert status["estop_id"] == "e-1" and status["latch_id"]
    assert status["epoch"] == epoch + 2  # the latch, then the fault
    rig.tick(100)
    assert rig.sent_writes == writes


def test_another_allowed_mode_changes_nothing(rig):
    _following(rig)
    rig.motion_mode_read(WALK)
    writes = len(rig.sdk.published(ARM))
    rig.follow("g-1", 10)
    assert rig.status["state"] == "RUNNING" and len(rig.sdk.published(ARM)) == writes + 10


@pytest.mark.parametrize("history", ["never_enabled", "handed_back", "latched"])
def test_an_idle_overlay_ignores_the_motion_mode(rig, history):
    if history == "handed_back":
        _ramping_out(rig)
        rig.tick(30)
        assert rig.status["mode"] is None
    elif history == "latched":
        assert rig.estop("e-1")["state"] == "ESTOPPED"
    before, writes = rig.status, rig.sent_writes
    rig.motion_mode_read(DAMP)
    rig.tick(60)
    after = rig.status
    for key in ("state", "fault", "freeze", "mode", "epoch", "estop_id", "latch_id"):
        assert after[key] == before[key], key
    if history != "latched":
        assert rig.estop("e-2")["state"] == "ESTOPPED" and rig.status["fault"] is None
        rig.release("r-2")
        rig.send("mode", request(rig, "arm_sdk", id="g-9"))
        assert rig.status["mode_reject"] == {"id": "g-9", "reason": f"fsm_not_allowed:{DAMP}"}
    assert rig.sent_writes == writes


# -- coming back ----------------------------------------------------------------------


@pytest.mark.parametrize("state", ACTIVE)
def test_coming_back_never_resumes_and_no_stop_recovers(rig, state):
    """Ruling F-a: once the robot has left the allowed mode with the overlay in use, only a restart helps."""
    ACTIVE[state](rig)
    rig.motion_mode_read(DAMP)
    rig.tick(60)
    writes, epoch = rig.sent_writes, rig.status["epoch"]
    assert rig.status["recover_token"] is None
    rig.feedback = True  # the dropout ended meanwhile
    rig.motion_mode(STAND)  # and the robot is back in an allowed mode
    rig.tick(200)
    assert (rig.status["state"], rig.status["fault"]) == ("FAULT", LEFT)
    assert (rig.status["recoverable"], rig.status["recover_token"]) == (False, None)
    assert not [s for s in rig.statuses() if s["recover_token"] is not None]
    rig.follow("g-1", 60)
    latched = rig.status["latch_id"] is not None
    rig.estop("e-plain")  # a stop only latches
    status = rig.estop("e-guess", recover="any-token")
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", LEFT, "unconfirmed")
    rig.release("r-1")  # never in FAULT
    rig.send("mode", request(rig, "arm_sdk", id="g-8"))
    assert rig.status["mode_reject"] == {"id": "g-8", "reason": "estopped"}
    rig.tick(100)
    assert rig.status["fault"] == LEFT and rig.status["recoverable"] is False
    assert rig.status["epoch"] == epoch + (0 if latched else 1)  # a latch; renaming it bumps nothing
    assert rig.sent_writes == writes


def _telemetry_fault(rig):
    """The overlay in use, then feedback lost for good: a FAULT that a stop may recover."""
    _following(rig)
    rig.feedback = False
    rig.tick(90)
    assert (rig.status["fault"], rig.status["recoverable"]) == ("telemetry_lost", False)


def test_damped_and_back_during_a_telemetry_loss_is_never_recovered_by_a_stop(rig, caplog):
    """Ruling F-a, the order of the operator review's I-2: telemetry lost, the robot damped with the remote and
    put back into an allowed mode, telemetry back. The driver keeps watching the mode during the FAULT."""
    _telemetry_fault(rig)
    writes, epoch = rig.sent_writes, rig.status["epoch"]
    with caplog.at_level(logging.ERROR, logger="unitree_g1_node.rnc1"):
        rig.motion_mode(DAMP)
        rig.tick(POLL_TICKS)
    assert (rig.status["fault"], rig.status["recoverable"]) == (LEFT, False)
    (text,) = [r.getMessage() for r in caplog.records if "motion mode" in r.getMessage()]
    assert text == (
        f"the robot left the allowed motion mode (FSM id {DAMP}) during the fault telemetry_lost; "
        "no stop recovers it any more, only a restart of the dataflow"
    )
    rig.motion_mode(STAND)
    rig.tick(POLL_TICKS)
    rig.feedback = True
    rig.tick(200)
    status = rig.status
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", LEFT, "unconfirmed")
    assert (status["recoverable"], status["recover_token"]) == (False, None)
    assert status["epoch"] == epoch  # still the same FAULT
    assert rig.estop("e-1", recover="any-token")["fault"] == LEFT
    rig.tick(50)
    assert rig.status["recover_token"] is None and rig.sent_writes == writes


@pytest.mark.parametrize("reading", [DAMP, NO_ID, "stale"])
def test_reconfirm_is_refused_unless_the_mode_is_allowed_now(rig, caplog, reading):
    _telemetry_fault(rig)
    rig.feedback = True
    rig.tick_until_recoverable()
    token, writes, epoch = rig.status["recover_token"], rig.sent_writes, rig.status["epoch"]
    # The token is still on display, but no tick has run since the reading changed.
    if reading == "stale":
        rig.clock.advance(1001)
        rig.feed()
    else:
        rig.motion_mode_read(reading)
    with caplog.at_level(logging.WARNING, logger="unitree_g1_node.rnc1"):
        status = rig.estop("e-2", recover=token)
    fault = LEFT if reading == DAMP else "telemetry_lost"
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", fault, "unconfirmed")
    assert status["recover_token"] is None and status["epoch"] == epoch + 1  # the latch
    if reading == DAMP:
        assert "only a restart of the dataflow" in caplog.text
    else:
        assert "re-confirmation" in caplog.text and "staying in FAULT" in caplog.text
    rig.tick(30)
    assert rig.sent_writes == writes

    rig.motion_mode_read(STAND)
    if reading == DAMP:  # left the allowed mode: never again
        rig.tick(100)
        assert rig.status["recover_token"] is None and rig.status["fault"] == LEFT
        assert rig.sent_writes == writes
        return
    rig.tick_until_recoverable()
    assert rig.status["recover_token"] != token
    assert rig.estop("e-3", recover=rig.status["recover_token"])["state"] == "ESTOPPED"
    assert rig.sent_writes == writes + 3


@pytest.mark.parametrize("reading", [DAMP, NO_ID, "stale"])
def test_the_recovery_prompt_goes_away_with_the_allowed_mode(rig, reading):
    _telemetry_fault(rig)
    rig.feedback = True
    rig.tick_until_recoverable()
    first = rig.status["recover_token"]
    if reading == "stale":
        rig.polling = False
        rig.tick(51)
    else:
        rig.motion_mode_read(reading)
        rig.tick()
    assert rig.status["recoverable"] is False and rig.status["recover_token"] is None
    rig.polling = True
    rig.motion_mode_read(STAND)
    rig.tick()
    if reading == DAMP:  # it left the allowed mode with the overlay in use: no prompt ever again
        assert (rig.status["recoverable"], rig.status["fault"]) == (False, LEFT)
    else:
        assert rig.status["recoverable"] is True and rig.status["recover_token"] != first


@pytest.mark.parametrize("cause", ["telemetry_lost", "write_failed", "idle_telemetry_lost"])
def test_every_hardware_fault_needs_an_allowed_mode_to_recover(rig, cause):
    """The mode may be forbidden for a while; with the overlay in use that ends recovery (F-a), idle it doesn't."""
    if cause == "write_failed":
        _following(rig)
        rig.sdk.write_results[ARM] = False
        rig.tick()
        rig.sdk.write_results.clear()
    else:
        if cause == "telemetry_lost":
            _following(rig)
        rig.feedback = False
        rig.tick(90)
    rig.motion_mode_read(DAMP)
    rig.feedback = True
    rig.tick(60)
    idle = cause.startswith("idle")
    fault = cause.removeprefix("idle_") if idle else LEFT
    assert (rig.status["fault"], rig.status["recoverable"]) == (fault, False)
    writes = rig.sent_writes
    rig.motion_mode_read(STAND)
    rig.tick()
    status = rig.estop("e-1", recover=rig.status["recover_token"])
    if idle:  # the arm was the robot's own: the first reason stays and a stop recovers
        assert (status["state"], status["fault"]) == ("ESTOPPED", None)
    else:
        assert (status["state"], status["fault"], status["recoverable"]) == ("FAULT", LEFT, False)
    assert rig.sent_writes == writes


# -- the mode cannot be read ------------------------------------------------------------


@pytest.mark.parametrize("state", ACTIVE)
@pytest.mark.parametrize("failure", [NO_ID, TimeoutError("rpc"), "stale"], ids=["error", "timeout", "stale"])
def test_an_unreadable_mode_does_not_end_the_commands(rig, caplog, state, failure):
    ACTIVE[state](rig)
    if state in ("dropout", "ramping_out", "zero_weight"):
        ticks = 1  # these end by themselves
    else:
        ticks = 120
    writes = len(rig.sdk.published(ARM))
    with caplog.at_level(logging.WARNING, logger="unitree_g1_node.rnc1"):
        if failure == "stale":
            rig.polling = False
            rig.clock.advance(1001)
        else:
            rig.motion_mode_read(failure)
        rig.tick(ticks)
    assert rig.status["fault"] is None
    if state != "granted":
        assert len(rig.sdk.published(ARM)) == writes + ticks
    assert len([r for r in caplog.records if "motion mode" in r.getMessage()]) == 1


def test_a_stale_reading_of_a_forbidden_mode_is_not_a_fault(rig):
    _following(rig)
    rig.motion_mode(DAMP)
    rig.poller.poll_once()
    rig.polling = False
    rig.clock.advance(1001)
    rig.tick(5)
    assert rig.status["fault"] is None
    rig.send("mode", request(rig, "arm_sdk", id="g-2"))
    assert rig.status["mode_reject"] == {"id": "g-2", "reason": "fsm_unavailable"}


def test_an_unreadable_mode_is_logged_once_per_episode(rig, caplog):
    _following(rig)
    with caplog.at_level(logging.WARNING, logger="unitree_g1_node.rnc1"):
        for _ in range(3):
            rig.motion_mode_read(NO_ID)
            rig.follow("g-1", 60)
            rig.motion_mode_read(STAND)
            rig.follow("g-1", 5)
    assert len([r for r in caplog.records if "motion mode" in r.getMessage()]) == 3
    rig.motion_mode_read(NO_ID)
    rig.follow("g-1", 5)
    rig.motion_mode_read(DAMP)
    rig.tick()
    assert rig.status["fault"] == LEFT  # an unreadable spell does not hide the next reading


def test_a_failing_sample_source_is_logged_rate_limited(rig, caplog):
    _following(rig)

    def broken():
        raise OSError("poller gone")

    rig.node._fsm_sample = broken
    rig.follow("g-1", 300)  # 6 s
    assert rig.status["fault"] is None
    assert len([r for r in caplog.records if "FSM read failed" in r.getMessage()]) == 2


# -- other backends ---------------------------------------------------------------------


def test_the_fake_backend_never_looks_at_the_motion_mode():
    reads = []

    def damped(clock):
        reads.append(clock())
        return FsmSample(DAMP, clock())

    rig = Rig(fsm=damped)
    rig.grant("g-1")
    rig.follow("g-1", 5)
    assert rig.status["state"] == "RUNNING"
    rig.arm.connected = False
    rig.tick(80)
    assert rig.status["fault"] == "telemetry_lost"
    rig.arm.connected = True
    rig.tick(30)
    assert rig.status["recoverable"] is True
    rig.send("estop", {"id": "e-1", "recover": rig.status["recover_token"]})
    assert rig.status["state"] == "ESTOPPED"
    np.testing.assert_array_equal(rig.writes[-1][0], rig.arm.pose)
    assert reads == []
