"""RNC/1 stop and fault semantics: freeze in place, FAULT when unconfirmed, token-gated recovery, never Damp."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import unitree_g1_node.rnc1 as rnc1
from test_arm_sdk_release_weight import MEASURED, RecBackend
from test_rnc1_mode import FAR, MS, TARGET, Rig, action, request

MEASURED_2 = MEASURED.copy()
MEASURED_2[[16, 21]] = 0.2
MEASURED_2[23:] = 0.75
TICKS_TO_RECOVERABLE = 26  # the first fresh tick starts the window; 500 ms later is the 26th
LATEST = object()  # release(): take the latch id from the latest robot_status
OMIT = object()  # release(): send no latch_id key


class SafetyRig(Rig):
    def __init__(self, **kwargs):
        super().__init__(arm=RecBackend, **kwargs)

    @property
    def ok(self):
        return self.arm.ok_writes

    def estop(self, id, **extra):
        self.send("estop", {"id": id, "reason": "op", **extra})
        return self.statuses()[-1]

    def release(self, id, estop_id, latch_id=LATEST):
        """Release like the gate: estop_id and latch_id as the latest robot_status reports them."""
        message = {"id": id, "estop_id": estop_id}
        if latch_id is LATEST:
            latch_id = self.status.get("latch_id")
        if latch_id is not OMIT:
            message["latch_id"] = latch_id
        self.send("release", message)
        return self.statuses()[-1]

    def send_values(self, port, values):
        self.node.on_event({"type": "INPUT", "id": port, "value": pa.array(values), "metadata": {}}, self.out)

    def running(self, grant_id="g-1", ticks=16):
        self.grant(grant_id)
        self.follow(grant_id, ticks)

    def lag(self, pose):
        """The measured arm stops following the command and reads ``pose``."""
        self.arm.track = False
        self.arm.pose = pose.copy()

    def tick_until_recoverable(self):
        for n in range(1, 100):
            self.tick()
            if self.status["recoverable"]:
                return n
        raise AssertionError("never became recoverable")


def assert_frozen(writes, pose, weight):
    assert writes
    for kind, written, w in writes:
        assert kind == "frozen"
        np.testing.assert_array_equal(written, pose)
        assert w == pytest.approx(weight)


# -- freeze ----------------------------------------------------------------------


def test_estop_freezes_at_measured_pose_sampled_once():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.lag(MEASURED)
    writes = len(rig.ok)
    status = rig.estop("e-1")
    assert (status["state"], status["freeze"], status["estop_id"]) == ("ESTOPPED", "confirmed", "e-1")
    for i in range(50):
        rig.arm.pose[[16, 21]] -= 0.01  # the arms keep sagging
        if i == 25:
            rig.estop("e-2")  # a new id while latched is echoed, not re-sampled
        rig.tick()
    assert rig.status["estop_id"] == "e-2"
    assert len(rig.ok) == writes + 51
    assert_frozen(rig.ok[writes:], MEASURED, 0.6)


@pytest.mark.parametrize("phase, weight", [("ramp_in", 0.36), ("ramp_out", 0.6), ("zero", 0.0)])
def test_estop_during_ramp_freezes_last_written_weight(phase, weight):
    rig = SafetyRig()
    rig.grant("g-1")
    if phase == "ramp_in":
        rig.follow("g-1", 10)
    else:
        rig.follow("g-1", 30)
        rig.send("mode", request(rig, None, id="hb-1"))
        rig.tick(10 if phase == "ramp_out" else 26)
        assert rig.status["mode"] == "releasing"
    last = rig.ok[-1][2]
    assert last == pytest.approx(weight)
    rig.lag(MEASURED)
    writes = len(rig.ok)
    rig.estop("e-1")
    rig.tick(50)
    frozen = rig.ok[writes:]
    assert len(frozen) == 51
    assert_frozen(frozen, MEASURED, last)
    assert np.all(np.diff([last, *(w for _, _, w in frozen)]) == 0)
    if phase != "ramp_in":
        assert rig.status["mode"] == "arm_sdk"
        assert rig.status["mode_reject"] == {"id": "hb-1", "reason": "interrupted:estop"}


@pytest.mark.parametrize("first_write_fails", [True, False])
def test_confirmed_only_after_first_freeze_write(first_write_fails):
    rig = SafetyRig()
    rig.running(ticks=16)
    epoch = rig.status["epoch"]
    if first_write_fails:
        rig.arm.fail_next()
    writes, attempts = len(rig.ok), rig.arm.attempts
    status = rig.estop("e-1")
    assert rig.arm.attempts == attempts + 1
    if first_write_fails:
        assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "write_failed", "unconfirmed")
        assert status["estop_id"] == "e-1" and status["epoch"] == epoch + 2  # latch, then fault entry
        rig.tick(50)
        assert rig.arm.attempts == attempts + 1 and len(rig.ok) == writes
    else:
        assert (status["state"], status["freeze"], status["fault"]) == ("ESTOPPED", "confirmed", None)
        assert status["epoch"] == epoch + 1
        assert rig.ok[-1][0] == "frozen" and len(rig.ok) == writes + 1


def test_estop_without_telemetry_is_unconfirmed_fault_and_stops_writing():
    rig = SafetyRig()
    rig.running(ticks=16)
    _, last_pose, last_weight = rig.ok[-1]
    writes = len(rig.ok)
    rig.arm.connected = False
    rig.tick(10)  # 200 ms of dropout: the last write is held
    held = rig.ok[writes:]
    assert len(held) == 10
    for kind, pose, weight in held:
        assert kind == "write" and weight == last_weight
        np.testing.assert_array_equal(pose, last_pose)
    epoch, attempts = rig.status["epoch"], rig.arm.attempts
    status = rig.estop("e-1")
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "freeze_unconfirmed", "unconfirmed")
    assert status["estop_id"] == "e-1" and status["epoch"] == epoch + 2
    assert status["grant_id"] is None
    rig.tick(100)
    assert rig.arm.attempts == attempts
    rig.arm.connected = True
    rig.tick(100)
    assert rig.arm.attempts == attempts
    assert (rig.status["state"], rig.status["fault"]) == ("FAULT", "freeze_unconfirmed")


def test_dropout_without_estop_holds_last_written_then_faults_after_1500ms():
    rig = SafetyRig()
    rig.running(ticks=16)
    _, last_pose, last_weight = rig.ok[-1]
    writes = len(rig.ok)
    epoch = rig.status["epoch"]
    rig.arm.connected = False
    for _ in range(74):  # 1480 ms
        rig.tick()
        assert rig.status["state"] != "FAULT"
    rig.tick()  # 1500 ms
    status = rig.status
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "telemetry_lost", "unconfirmed")
    assert status["epoch"] == epoch + 1 and status["grant_id"] is None
    held = rig.ok[writes:]
    assert len(held) == 74
    for _, pose, weight in held:
        np.testing.assert_array_equal(pose, last_pose)
        assert weight == last_weight
    attempts = rig.arm.attempts
    rig.tick(100)
    rig.arm.connected = True
    rig.follow("g-1", 50, target=FAR)
    assert rig.arm.attempts == attempts and rig.status["state"] == "FAULT"


def test_write_failure_abandons_without_resend():
    rig = SafetyRig()
    rig.running(ticks=16)
    epoch = rig.status["epoch"]
    rig.arm.fail_next()
    rig.tick()
    status = rig.status
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "write_failed", "unconfirmed")
    assert status["epoch"] == epoch + 1 and status["grant_id"] is None
    attempts = rig.arm.attempts
    rig.follow("g-1", 100)
    rig.arm.connected = False
    rig.tick(10)
    rig.arm.connected = True
    rig.tick(100)
    assert rig.arm.attempts == attempts
    assert (rig.status["state"], rig.status["fault"]) == ("FAULT", "write_failed")


def test_fault_while_in_fault_keeps_first_reason_and_epoch():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.arm.fail_next()
    rig.tick()
    epoch = rig.status["epoch"]
    rig.arm.connected = False
    rig.tick(100)
    rig.estop("e-1")
    status = rig.status
    assert (status["fault"], status["epoch"]) == ("write_failed", epoch + 1)  # +1 is the latch only


def test_telemetry_loss_while_latched_faults_at_once_then_recovers_by_token():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.tick(5)
    assert rig.status["freeze"] == "confirmed"
    epoch, attempts = rig.status["epoch"], rig.arm.attempts
    rig.arm.connected = False
    rig.tick()  # one missing reading: no dropout hold once latched
    status = rig.status
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "freeze_unconfirmed", "unconfirmed")
    assert (status["epoch"], status["estop_id"]) == (epoch + 1, "e-1")
    rig.tick(100)
    assert rig.arm.attempts == attempts
    rig.arm.connected = True
    rig.lag(MEASURED_2)
    assert rig.tick_until_recoverable() == TICKS_TO_RECOVERABLE
    assert rig.arm.attempts == attempts
    status = rig.estop("e-2", recover=rig.status["recover_token"])
    assert (status["state"], status["fault"], status["freeze"]) == ("ESTOPPED", None, "confirmed")
    assert rig.arm.attempts == attempts + 1
    assert_frozen(rig.ok[-1:], MEASURED_2, 0.6)


def test_telemetry_loss_after_release_keeps_the_unlatched_grace():
    # The latched case above faults at once; unlatched dropouts (see also
    # test_dropout_without_estop_holds_last_written_then_faults_after_1500ms) hold for 1.5 s.
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.lag(MEASURED)
    rig.estop("e-1")
    rig.release("r-1", "e-1")
    writes = len(rig.ok)
    rig.arm.connected = False
    for _ in range(74):
        rig.tick()
        assert rig.status["state"] == "HOLDING"
    assert_frozen(rig.ok[writes:], MEASURED, 0.6)
    assert len(rig.ok) == writes + 74
    rig.tick()
    assert rig.status["fault"] == "telemetry_lost"


def test_reconfirm_without_fresh_telemetry_spends_token_and_writes_nothing():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.arm.fail_next()
    rig.tick()
    rig.tick_until_recoverable()
    token, epoch, attempts = rig.status["recover_token"], rig.status["epoch"], rig.arm.attempts
    rig.arm.connected = False  # the reading taken by the re-confirmation is not fresh
    status = rig.estop("e-1", recover=token)
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "write_failed", "unconfirmed")
    assert status["recover_token"] is None and status["recoverable"] is False
    assert status["epoch"] == epoch + 1  # the latch only
    assert rig.arm.attempts == attempts
    rig.arm.connected = True
    rig.estop("e-2", recover=token)
    rig.tick(5)
    assert rig.status["state"] == "FAULT" and rig.arm.attempts == attempts


# -- release ----------------------------------------------------------------------


def test_release_requires_matching_estop_id():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    status = rig.release("r-1", "e-1")
    assert (status["state"], status["release_id"], status["freeze"]) == ("HOLDING", "r-1", "confirmed")
    rig.tick()
    rig.estop("e-2")
    epoch = rig.status["epoch"]
    status = rig.release("r-2", "e-1")  # a release of the previous latch
    assert (status["state"], status["release_id"]) == ("ESTOPPED", "r-1")
    rig.send("release", {"id": "r-3"})
    release = {"id": "r-4", "estop_id": "e-2", "latch_id": rig.status.get("latch_id")}
    rig.send_values("release", [json.dumps(release)] * 2)
    assert (rig.status["state"], rig.status["release_id"], rig.status["epoch"]) == ("ESTOPPED", "r-1", epoch)

    rig.estop("e-3")  # a new id while latched replaces the latch id
    assert rig.status["estop_id"] == "e-3" and rig.status["epoch"] == epoch
    rig.send("estop", "not json {")  # a malformed estop keeps the current id and reason
    rig.send_values("estop", [json.dumps({"id": "e-x"}), json.dumps({"id": "e-y"})])
    assert (rig.status["estop_id"], rig.status["estop_reason"]) == ("e-3", "op")
    assert rig.release("r-5", "e-2")["state"] == "ESTOPPED"
    status = rig.release("r-6", "e-3")
    assert (status["state"], status["release_id"], status["epoch"]) == ("HOLDING", "r-6", epoch + 1)


# -- replayed estops and releases (T3-d) ---------------------------------------------


def _frozen_only_since(rig, writes):
    assert all(kind == "frozen" for kind, _, _ in rig.ok[writes:])


def test_replayed_old_estop_never_replaces_a_newer_latch_after_release():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.release("r-1", "e-1")
    rig.tick()
    rig.estop("e-2")
    epoch, writes = rig.status["epoch"], len(rig.ok)
    rig.estop("e-1")  # a replay of the released stop
    rig.tick(5)
    status = rig.status
    assert (status["state"], status["estop_id"], status["epoch"]) == ("ESTOPPED", "e-2", epoch)
    status = rig.release("r-1", "e-1")  # a replay of its release
    assert (status["state"], status["release_id"], status["epoch"]) == ("ESTOPPED", "r-1", epoch)
    rig.tick(5)
    _frozen_only_since(rig, writes)
    assert rig.release("r-2", "e-2")["state"] == "HOLDING"


def test_replayed_replaced_estop_while_latched_keeps_newer_id():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.estop("e-2")  # a new id replaces the latch id
    epoch, writes = rig.status["epoch"], len(rig.ok)
    rig.estop("e-1")
    assert (rig.status["estop_id"], rig.status["epoch"]) == ("e-2", epoch)
    status = rig.release("r-1", "e-1")
    assert (status["state"], status["release_id"]) == ("ESTOPPED", None)
    rig.tick(5)
    _frozen_only_since(rig, writes)
    assert rig.release("r-2", "e-2")["state"] == "HOLDING"


def test_duplicate_release_id_is_ignored():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.release("r-1", "e-1")
    rig.estop("e-3")
    epoch = rig.status["epoch"]
    status = rig.release("r-1", "e-3")  # the same release id again
    assert (status["state"], status["release_id"], status["epoch"]) == ("ESTOPPED", "r-1", epoch)
    status = rig.release("r-3", "e-3")
    assert (status["state"], status["release_id"], status["epoch"]) == ("HOLDING", "r-3", epoch + 1)


def test_replay_that_relatches_cannot_be_released_by_its_old_id():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.release("r-1", "e-1")
    epoch = rig.status["epoch"]
    status = rig.estop("e-1")  # unlatched: a replay still latches at once
    assert (status["state"], status["estop_id"], status["epoch"]) == ("ESTOPPED", "e-1", epoch + 1)
    assert rig.release("r-9", "e-1")["state"] == "ESTOPPED"  # e-1 was already released
    rig.estop("e-4")  # the operator's next Stop, then Release
    assert rig.status["estop_id"] == "e-4"
    assert rig.release("r-4", "e-4")["state"] == "HOLDING"


def test_estop_history_outlives_a_thousand_stops():
    rig = SafetyRig()
    rig.estop("e-old")
    rig.release("r-old", "e-old")
    for i in range(1000):
        rig.send("estop", {"id": f"e-{i}", "reason": "op"})
        latch_id = rig.node.status().get("latch_id")
        rig.send("release", {"id": f"r-{i}", "estop_id": f"e-{i}", "latch_id": latch_id})
    assert (rig.status["state"], rig.status["release_id"]) == ("HOLDING", "r-999")
    rig.estop("e-current")
    rig.estop("e-old")
    assert (rig.status["estop_id"], rig.status["state"]) == ("e-current", "ESTOPPED")
    assert rig.release("r-old", "e-old")["state"] == "ESTOPPED"
    assert rig.arm.attempts == 0  # the overlay is idle throughout


def test_ignored_release_id_cannot_be_reused():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    assert rig.release("r-x", "e-other")["state"] == "ESTOPPED"  # mismatched: ignored
    epoch = rig.status["epoch"]
    status = rig.release("r-x", "e-1")  # the same release id, now matching: still ignored
    assert (status["state"], status["release_id"], status["epoch"]) == ("ESTOPPED", None, epoch)
    assert rig.release("r-y", "e-1")["state"] == "HOLDING"


def test_evicted_estop_replay_with_an_ignored_release_cannot_clear_a_genuine_stop():
    # The reviewer's probe: e-a is replaced while latched and its release is ignored.
    rig = SafetyRig()
    rig.estop("e-a")
    rig.estop("e-b")
    rig.release("r-x", "e-a")  # ignored, but its id is remembered
    rig.release("r-b", "e-b")
    for i in range(rnc1._ID_HISTORY):  # e-a is evicted from the estop history
        rig.send("estop", {"id": f"s-{i}", "reason": "op"})
    rig.release("r-y", f"s-{rnc1._ID_HISTORY - 1}")
    rig.estop("e-genuine")
    epoch = rig.status["epoch"]
    rig.estop("e-a")  # an evicted id counts as new again and names the latch
    assert rig.status["estop_id"] == "e-a"
    status = rig.release("r-x", "e-a")  # the replayed release is still recognised
    assert (status["state"], status["epoch"]) == ("ESTOPPED", epoch)
    assert rig.arm.attempts == 0


# -- the driver-minted latch id (T3-g) ------------------------------------------------


def test_relatched_superseded_stop_rejects_late_release():
    # Review r2: R1(E1) is delayed past E2, R2(E2) and a duplicate E1 that re-latches.
    rig = SafetyRig()
    rig.running()
    first_latch = rig.estop("E1").get("latch_id")  # what R1, sent then, carries
    rig.estop("E2")
    assert rig.release("R2", "E2")["state"] == "HOLDING"
    rig.estop("E1")
    assert rig.status["state"] == "ESTOPPED"
    before = rig.status["epoch"]
    rig.release("R1", "E1", latch_id=first_latch)  # R1's first delivery
    assert rig.status["state"] == "ESTOPPED"
    assert rig.status["epoch"] == before
    assert rig.status["release_id"] == "R2"
    rig.estop("E3")
    assert rig.release("R3", "E3")["state"] == "HOLDING"


def test_evicted_estop_then_delayed_first_release():
    rig = SafetyRig()
    rig.running()
    first_latch = rig.estop("E1").get("latch_id")
    for i in range(rnc1._ID_HISTORY):
        rig.send("estop", {"id": f"new-{i}", "reason": "op"})
    before = rig.status["epoch"]
    rig.estop("E1")  # evicted, so it counts as new and names the latch
    assert rig.status["estop_id"] == "E1"
    writes = len(rig.ok)
    rig.release("R1", "E1", latch_id=first_latch)  # the first delivery of R1
    assert rig.status["state"] == "ESTOPPED"
    assert rig.status["epoch"] == before
    assert rig.status["release_id"] is None
    rig.tick(5)
    _frozen_only_since(rig, writes)


@pytest.mark.parametrize(
    "latch_id", [OMIT, None, "", 7, ["x"], "stale"], ids=["missing", "null", "empty", "int", "list", "stale"],
)
def test_release_without_current_latch_id_is_ignored_but_its_id_is_kept(latch_id):
    rig = SafetyRig()
    rig.running(ticks=16)
    stale = rig.estop("e-1")["latch_id"]
    rig.estop("e-2")  # replaces the latch id, so e-1's latch id is stale
    current = rig.status["latch_id"]
    assert isinstance(stale, str) and isinstance(current, str) and stale != current
    epoch, writes = rig.status["epoch"], len(rig.ok)
    status = rig.release("r-1", "e-2", latch_id=stale if latch_id == "stale" else latch_id)
    assert (status["state"], status["release_id"], status["epoch"]) == ("ESTOPPED", None, epoch)
    assert status["latch_id"] == current
    rig.tick(5)
    _frozen_only_since(rig, writes)
    # The ignored release's id is remembered: reusing it with the right latch id is still ignored.
    assert rig.release("r-1", "e-2")["state"] == "ESTOPPED"
    status = rig.release("r-2", "e-2")
    assert (status["state"], status["release_id"], status["epoch"]) == ("HOLDING", "r-2", epoch + 1)


def test_release_with_latest_estop_and_latch_id_takes_effect():
    rig = SafetyRig()
    rig.running(ticks=16)
    status = rig.estop("e-1")
    epoch = status["epoch"]
    status = rig.release("r-1", status["estop_id"], latch_id=status["latch_id"])
    assert (status["state"], status["release_id"], status["epoch"]) == ("HOLDING", "r-1", epoch + 1)
    assert (status["latch_id"], status["freeze"]) == (None, "confirmed")


def test_release_needs_both_current_estop_id_and_latch_id():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    latch = rig.status["latch_id"]
    assert rig.release("r-1", "e-other", latch_id=latch)["state"] == "ESTOPPED"
    assert rig.release("r-2", "e-1", latch_id=latch.upper())["state"] == "ESTOPPED"
    assert rig.release("r-3", "e-1", latch_id=latch)["state"] == "HOLDING"


def test_replay_relatch_is_cleared_only_by_a_new_stop_and_its_latch_id():
    rig = SafetyRig()
    rig.running(ticks=16)
    l1 = rig.estop("E1")["latch_id"]
    rig.estop("E2")
    l2 = rig.status["latch_id"]
    rig.release("R2", "E2")
    rig.tick()
    status = rig.estop("E1")  # a delayed duplicate re-latches with a new latch id
    l3 = status["latch_id"]
    assert status["state"] == "ESTOPPED" and len({l1, l2, l3}) == 3
    epoch = status["epoch"]
    assert rig.release("R1", "E1", latch_id=l1)["state"] == "ESTOPPED"  # old estop id, old latch id
    assert rig.release("R9", "E2", latch_id=l2)["state"] == "ESTOPPED"
    status = rig.estop("E3")  # the operator's next Stop
    l4 = status["latch_id"]
    assert l4 not in (l1, l2, l3) and status["epoch"] == epoch
    assert rig.release("R3", "E3", latch_id=l3)["state"] == "ESTOPPED"  # latch id before the Stop
    status = rig.release("R4", "E3", latch_id=l4)
    assert (status["state"], status["release_id"], status["epoch"]) == ("HOLDING", "R4", epoch + 1)


def test_latch_id_is_minted_per_latch_and_per_latch_id_change():
    rig = SafetyRig()
    rig.running(ticks=16)
    assert rig.status["latch_id"] is None
    status = rig.estop("e-1")
    l1, epoch = status["latch_id"], status["epoch"]
    assert isinstance(l1, str) and len(l1) == 32 and int(l1, 16) >= 0  # uuid4().hex
    assert rig.estop("e-1")["latch_id"] == l1  # a duplicate keeps it
    rig.send("estop", "not json {")  # a malformed stop keeps the latch and its id
    assert rig.status["latch_id"] == l1
    status = rig.estop("e-2")  # a replacing id mints a new one; the epoch is unchanged
    l2 = status["latch_id"]
    assert l2 not in (None, l1) and status["epoch"] == epoch
    assert rig.estop("e-1")["latch_id"] == l2  # a replay of a seen id changes nothing
    rig.tick(3)
    assert rig.status["latch_id"] == l2  # ticks never re-mint
    assert rig.release("r-2", "e-2")["latch_id"] is None
    status = rig.estop("e-3")
    assert status["latch_id"] not in (None, l1, l2)
    assert rig.release("r-3", "e-3")["latch_id"] is None
    rig.send("estop", "not json {")  # unlatched, a malformed stop latches with a fresh latch id
    assert rig.status["estop_id"] is None and rig.status["latch_id"] not in (None, l1, l2)


def test_latch_id_in_fault_and_on_reconfirm():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.arm.connected = False
    rig.tick(75)
    assert (rig.status["fault"], rig.status["latch_id"]) == ("telemetry_lost", None)  # FAULT, no latch
    rig.arm.connected = True
    rig.lag(MEASURED)
    status = rig.estop("e-1")
    l1 = status["latch_id"]
    assert status["state"] == "FAULT" and isinstance(l1, str)
    assert rig.release("r-1", "e-1")["state"] == "FAULT"  # never in FAULT
    status = rig.estop("e-2")  # a new id in FAULT replaces the latch id
    l2 = status["latch_id"]
    assert status["state"] == "FAULT" and l2 not in (None, l1)
    rig.tick_until_recoverable()
    epoch = rig.status["epoch"]
    status = rig.estop("e-ok", recover=rig.status["recover_token"])
    l3 = status["latch_id"]
    assert (status["state"], status["estop_id"]) == ("ESTOPPED", "e-ok")
    assert l3 not in (None, l1, l2) and status["epoch"] == epoch + 1
    assert rig.release("r-2", "e-ok", latch_id=l2)["state"] == "ESTOPPED"
    status = rig.release("r-3", "e-ok")
    assert (status["state"], status["latch_id"]) == ("HOLDING", None)


def test_estop_latches_before_recording_history():
    rig = SafetyRig()
    seen = []

    class Recorder:
        def __contains__(self, item):
            return False

        def add(self, item, result=None):
            seen.append((rig.node.status()["state"], rig.node.status()["epoch"]))

    epoch = rig.status["epoch"]
    rig.node._estop_ids = Recorder()
    rig.estop("e-1")
    assert seen == [("ESTOPPED", epoch + 1)]


def test_recent_ids_are_bounded_fifo():
    ids = rnc1._RecentIds(rnc1._ID_HISTORY)
    assert rnc1._ID_HISTORY >= 1024
    for i in range(rnc1._ID_HISTORY + 10):
        ids.add(f"x-{i}")
    assert "x-9" not in ids and "x-10" in ids and f"x-{rnc1._ID_HISTORY + 9}" in ids


def test_release_after_interrupted_handback_does_not_resume_ramp_out():
    rig = SafetyRig()
    rig.running(ticks=30)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.tick(10)
    rig.estop("e-1")
    assert rig.status["mode_reject"] == {"id": "hb-1", "reason": "interrupted:estop"}
    rig.release("r-1", "e-1")
    writes = len(rig.ok)
    for _ in range(20):
        rig.tick()
        assert rig.status["mode"] == "arm_sdk" and rig.status["state"] == "HOLDING"
    assert [w for _, _, w in rig.ok[writes:]] == pytest.approx([0.6] * 20)


def test_release_holds_then_floor_drops_old_actions():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.lag(MEASURED)
    rig.estop("e-1")
    rig.tick(3)
    rig.release("r-1", "e-1")
    floor = rig.clock()
    rig.tick()
    rig.grant("g-2")
    writes = len(rig.ok)
    for capture in (floor - 5 * MS, floor):  # captured before the release, delivered after
        action(rig, "g-2", FAR, capture_ns=capture)
        rig.tick()
        assert rig.status["state"] == "HOLDING"
    assert_frozen(rig.ok[writes:], MEASURED, 0.6)
    rig.follow("g-2", 1)
    assert rig.status["state"] == "RUNNING" and rig.status["freeze"] is None
    assert rig.ok[-1][0] == "write"


def test_regrant_while_frozen_continues_from_frozen_weight():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.estop("e-1")
    rig.tick(10)
    rig.release("r-1", "e-1")
    rig.tick(10)
    rig.grant("g-2")
    writes = len(rig.ok)
    rig.follow("g-2", 5, target=FAR)
    weights = [w for _, _, w in rig.ok[writes:]]
    assert weights == pytest.approx([0.6, 0.64, 0.68, 0.72, 0.76])


# -- hand-back and init faults ----------------------------------------------------


def test_write_failure_during_handback_keeps_mode_not_none():
    rig = SafetyRig()
    rig.running(ticks=30)
    rig.send("mode", request(rig, None, id="hb-1"))
    sent = len(rig.statuses())
    rig.tick(26)  # the ramp-out and two of the three zero-weight writes
    assert rig.status["mode"] == "releasing"
    epoch = rig.status["epoch"]
    rig.arm.fail_next()
    rig.tick()
    status = rig.statuses()[-1]
    assert (status["state"], status["fault"], status["mode"]) == ("FAULT", "write_failed", "arm_sdk")
    assert status["mode_reject"] == {"id": "hb-1", "reason": "interrupted:fault"}
    assert status["mode_id"] == "g-1" and status["epoch"] == epoch + 1
    attempts = rig.arm.attempts
    rig.tick(50)
    assert rig.arm.attempts == attempts
    assert all(s["mode"] is not None for s in rig.statuses()[sent - 1:])


class NoRampBackend(RecBackend):
    """A backend without a ramp weight: a hand-back stop writes immediately."""

    ramp_weight = False


def test_handback_stop_write_failure_faults():
    rig = Rig(arm=NoRampBackend)
    rig.grant("g-1")
    rig.follow("g-1", 5)
    epoch, attempts = rig.status["epoch"], rig.arm.attempts
    rig.arm.fail_next()
    rig.send("mode", request(rig, None, id="hb-1"))
    status = rig.statuses()[-1]
    assert rig.arm.attempts == attempts + 1
    assert (status["state"], status["fault"], status["mode"]) == ("FAULT", "write_failed", "arm_sdk")
    assert status["mode_reject"] == {"id": "hb-1", "reason": "interrupted:fault"}
    assert status["epoch"] == epoch + 2  # the accepted hand-back, then the fault entry
    rig.tick(50)
    assert rig.arm.attempts == attempts + 1


def test_init_fault_node_stays_up_and_rejects_mode():
    rig = SafetyRig(init_fault="max_delta_invalid:9")
    status = rig.status
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "max_delta_invalid:9", None)
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    assert rig.status["mode_reject"] == {"id": "g-1", "reason": "fault"}
    rig.estop("e-1", recover="anything")
    rig.tick(100)
    status = rig.status
    assert (status["state"], status["estop_id"], status["recoverable"]) == ("FAULT", "e-1", False)
    assert status["recover_token"] is None and status["freeze"] is None
    assert rig.release("r-1", "e-1")["release_id"] is None
    assert rig.arm.attempts == 0
    assert sum(1 for name, _, _ in rig.sent if name == "joint_state") >= 100


def test_device_change_faults_revokes_and_is_never_recoverable():
    identity = ["fake:g1-r0"]
    rig = SafetyRig(identity=lambda: identity[0])
    rig.running(ticks=16)
    epoch = rig.status["epoch"]
    identity[0] = "fake:g1-r1"
    rig.tick(50)
    status = rig.status
    assert (status["state"], status["fault"], status["grant_id"]) == ("FAULT", "device_changed", None)
    assert status["epoch"] == epoch + 1
    attempts = rig.arm.attempts
    rig.tick(100)
    assert rig.status["recoverable"] is False and rig.arm.attempts == attempts


def test_device_change_in_fault_keeps_first_reason_and_blocks_recovery():
    identity = ["fake:g1-r0"]
    rig = SafetyRig(identity=lambda: identity[0])
    rig.running(ticks=16)
    rig.arm.fail_next()
    rig.tick()
    epoch = rig.status["epoch"]
    identity[0] = "fake:g1-r1"
    rig.tick(100)
    status = rig.status
    assert (status["fault"], status["epoch"], status["recoverable"]) == ("write_failed", epoch, False)
    assert status["device_id"] == "fake:g1-r1"


# -- idle overlay ------------------------------------------------------------------


@pytest.mark.parametrize("history", ["never_enabled", "handed_back", "no_telemetry"])
def test_idle_overlay_estop_latches_without_freezing_or_writing(history):
    rig = SafetyRig()
    if history == "handed_back":
        rig.running(ticks=30)
        rig.send("mode", request(rig, None, id="hb-1"))
        rig.tick(30)
        assert rig.status["mode"] is None
    elif history == "no_telemetry":
        rig.arm.connected = False
        rig.tick(10)
    attempts, epoch = rig.arm.attempts, rig.status["epoch"]
    status = rig.estop("e-1")
    assert (status["state"], status["freeze"], status["fault"]) == ("ESTOPPED", None, None)
    assert (status["estop_id"], status["epoch"], status["mode"]) == ("e-1", epoch + 1, None)
    rig.arm.connected = True
    rig.tick(100)
    assert rig.status["state"] == "ESTOPPED" and rig.arm.attempts == attempts
    status = rig.release("r-1", "e-1")
    assert (status["state"], status["freeze"], status["epoch"]) == ("HOLDING", None, epoch + 2)
    rig.tick(100)
    assert rig.arm.attempts == attempts
    rig.grant("g-2")
    rig.follow("g-2", 3)
    assert rig.status["state"] == "RUNNING"
    assert [w for _, _, w in rig.ok[-3:]] == pytest.approx([0.01, 0.04, 0.08])  # a normal ramp-in


def test_idle_overlay_recovery_relatches_without_writing():
    rig = SafetyRig()
    rig.arm.connected = False
    rig.tick(75)
    assert rig.status["fault"] == "telemetry_lost" and rig.status["freeze"] == "unconfirmed"
    rig.arm.connected = True
    rig.tick_until_recoverable()
    epoch = rig.status["epoch"]
    status = rig.estop("e-1", recover=rig.status["recover_token"])
    assert (status["state"], status["fault"], status["freeze"]) == ("ESTOPPED", None, None)
    assert status["epoch"] == epoch + 2  # the latch and the re-confirmation
    rig.release("r-1", "e-1")
    rig.tick(50)
    assert rig.status["state"] == "HOLDING" and rig.arm.attempts == 0


# -- recovery ---------------------------------------------------------------------


def test_fault_recovery_requires_current_recover_token():
    rig = SafetyRig()
    rig.running(ticks=16)
    pre_fault = rig.ok[-1][1]
    rig.arm.connected = False
    rig.tick(75)
    assert rig.status["fault"] == "telemetry_lost"
    rig.arm.connected = True
    rig.lag(MEASURED)
    attempts = rig.arm.attempts

    def still_fault(status):
        assert (status["state"], status["fault"]) == ("FAULT", "telemetry_lost")
        assert rig.arm.attempts == attempts

    rig.tick(10)
    assert rig.status["recoverable"] is False and rig.status["recover_token"] is None
    still_fault(rig.estop("e-early", recover="anything"))
    assert rig.status["estop_id"] == "e-early"
    sent_before_prompt = {"id": "e-before", "reason": "op", "recover": rig.status["recover_token"]}
    rig.tick(TICKS_TO_RECOVERABLE - 11)
    assert rig.status["recoverable"] is False
    rig.tick()
    status = rig.statuses()[-1]
    assert status["recoverable"] is True
    token = status["recover_token"]
    assert isinstance(token, str) and token
    rig.send("estop", sent_before_prompt)
    still_fault(rig.statuses()[-1])
    still_fault(rig.estop("e-plain"))  # shutdown, timeouts, automatic re-sends carry no token
    assert rig.status["recover_token"] == token

    rig.arm.connected = False  # the window closes and its token is void
    rig.tick()
    assert rig.status["recoverable"] is False and rig.status["recover_token"] is None
    rig.arm.connected = True
    assert rig.tick_until_recoverable() == TICKS_TO_RECOVERABLE
    second = rig.status["recover_token"]
    assert second != token
    still_fault(rig.estop("e-old-window", recover=token))
    still_fault(rig.estop("e-plain", recover=second))  # an id already seen is not a new stop

    rig.arm.fail_next()  # the current token, but the confirming write fails: the token is used up
    status = rig.estop("e-fails", recover=second)
    assert rig.arm.attempts == attempts + 1
    assert (status["state"], status["fault"], status["freeze"]) == ("FAULT", "write_failed", "unconfirmed")
    assert status["recoverable"] is False and status["recover_token"] is None
    attempts = rig.arm.attempts
    rig.tick(5)
    assert rig.arm.attempts == attempts
    rig.estop("e-reuse", recover=second)
    assert rig.status["state"] == "FAULT" and rig.arm.attempts == attempts

    assert rig.tick_until_recoverable() == TICKS_TO_RECOVERABLE - 5  # the window opened 5 ticks ago
    third = rig.status["recover_token"]
    assert third not in (token, second)
    rig.lag(MEASURED_2)
    epoch = rig.status["epoch"]
    writes = len(rig.ok)
    status = rig.estop("e-ok", recover=third)
    assert (status["state"], status["fault"], status["freeze"]) == ("ESTOPPED", None, "confirmed")
    assert (status["estop_id"], status["epoch"]) == ("e-ok", epoch + 1)
    assert status["recoverable"] is False and status["recover_token"] is None
    # The re-confirmation write reached the backend: the pose measured now, at the last written weight.
    assert len(rig.ok) == writes + 1
    assert_frozen(rig.ok[writes:], MEASURED_2, 0.6)
    assert not np.array_equal(pre_fault, MEASURED_2)

    status = rig.release("r-1", "e-ok")
    assert (status["state"], status["freeze"]) == ("HOLDING", "confirmed")
    rig.tick()
    writes = len(rig.ok)
    action(rig, "g-1", FAR)  # the pre-fault grant
    rig.tick()
    assert rig.status["state"] == "HOLDING"
    assert_frozen(rig.ok[writes:], MEASURED_2, 0.6)
    rig.grant("g-2")
    rig.follow("g-2", 3, target=TARGET)
    assert rig.status["state"] == "RUNNING"
    assert [w for _, _, w in rig.ok[-3:]] == pytest.approx([0.6, 0.64, 0.68])


def test_idle_overlay_reconfirm_needs_fresh_telemetry():
    rig = SafetyRig()
    rig.arm.connected = False
    rig.tick(75)
    assert rig.status["fault"] == "telemetry_lost"
    rig.arm.connected = True
    rig.tick_until_recoverable()
    token, epoch = rig.status["recover_token"], rig.status["epoch"]
    rig.arm.connected = False  # feedback is gone by the time the token is used
    status = rig.estop("e-1", recover=token)
    assert (status["state"], status["fault"]) == ("FAULT", "telemetry_lost")
    assert status["recover_token"] is None and status["recoverable"] is False
    assert status["epoch"] == epoch + 1  # the latch only
    rig.arm.connected = True
    rig.tick(10)
    assert rig.status["state"] == "FAULT" and rig.arm.attempts == 0


def test_token_is_void_on_the_first_stale_tick():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.arm.fail_next()
    rig.tick()
    rig.tick_until_recoverable()
    token = rig.status["recover_token"]
    rig.arm.connected = False
    rig.tick()
    assert rig.status["recover_token"] is None and rig.status["recoverable"] is False
    rig.arm.connected = True
    attempts = rig.arm.attempts
    rig.estop("e-1", recover=token)
    assert rig.status["state"] == "FAULT" and rig.arm.attempts == attempts


def test_recovery_needs_fresh_telemetry_after_a_write_fault():
    rig = SafetyRig()
    rig.running(ticks=16)
    rig.arm.fail_next()
    rig.tick()
    assert rig.status["recoverable"] is False
    assert rig.tick_until_recoverable() == TICKS_TO_RECOVERABLE
    token = rig.status["recover_token"]
    rig.lag(MEASURED)
    status = rig.estop("e-ok", recover=token)
    assert (status["state"], status["freeze"]) == ("ESTOPPED", "confirmed")
    assert_frozen(rig.ok[-1:], MEASURED, 0.6)


def test_persistent_telemetry_exception_is_logged_rate_limited(caplog):
    rig = SafetyRig()

    def broken():
        raise OSError("lowstate gone")

    rig.controller.telemetry = broken
    rig.tick(300)  # 6 s
    records = [r for r in caplog.records if "telemetry read failed" in r.getMessage()]
    assert len(records) == 2  # the first occurrence, then once 5 s later
    assert rig.status["fault"] == "telemetry_lost"


# -- never Damp ---------------------------------------------------------------------


def _install_hostile_sdk(monkeypatch):
    def refuse(name):
        def __init__(self, *args, **kwargs):
            raise AssertionError(f"RNC/1 constructed {name}")

        return type(name, (), {"__init__": __init__})

    modules = {
        "unitree_sdk2py": None,
        "unitree_sdk2py.g1": None,
        "unitree_sdk2py.g1.loco": None,
        "unitree_sdk2py.g1.loco.g1_loco_client": {"LocoClient": refuse("LocoClient")},
        "unitree_sdk2py.comm": None,
        "unitree_sdk2py.comm.motion_switcher": None,
        "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": {
            "MotionSwitcherClient": refuse("MotionSwitcherClient"),
        },
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__path__ = []
        for key, value in (attrs or {}).items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    with pytest.raises(AssertionError):
        LocoClient()


def test_rnc1_never_damps_on_any_stop_or_fault_path(monkeypatch):
    source = Path(rnc1.__file__).read_text()
    for word in ("Damp", "StopMove", "LocoClient", "MotionSwitcher"):
        assert word not in source
    _install_hostile_sdk(monkeypatch)

    rig = SafetyRig()
    rig.running(ticks=30)
    rig.estop("e-1")
    rig.release("r-1", "e-1")
    rig.running("g-2", ticks=5)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.tick(40)
    assert rig.status["mode"] is None
    rig.running("g-3", ticks=5)
    rig.arm.fail_next()
    rig.tick()
    assert rig.status["fault"] == "write_failed"
    rig.tick_until_recoverable()
    rig.estop("e-2", recover=rig.status["recover_token"])
    assert rig.status["state"] == "ESTOPPED"
    rig.release("r-2", "e-2")
    rig.arm.connected = False
    rig.tick(80)
    assert rig.status["fault"] == "telemetry_lost"
    rig.estop("e-3")
    rig.arm.connected = True
    rig.tick(40)
    assert rig.status["state"] == "FAULT"
