"""RNC/1 control epoch, grants, revoke, claim (takeover) and explicit hand-back."""

import json

import numpy as np
import pyarrow as pa
import pytest

from test_rnc1_status import Clock
from test_streaming_teleop import StreamBackend
from unitree_g1_node._arm_sdk import ArmSdkDex1Controller, StreamingState
from unitree_g1_node.rnc1 import FsmSample, Rnc1G1Node

MS = 1_000_000
TICK_MS = 20
# Elbows bent, grippers half closed: inside the wrist workspace along the whole path.
TARGET = np.zeros(25, dtype=np.float32)
TARGET[[16, 21]] = 0.6
TARGET[23:] = 0.5
FAR = TARGET.copy()
FAR[[16, 21]] = 1.0
FAR[23:] = 1.0


class ClockedBackend(StreamBackend):
    """StreamBackend whose telemetry is stamped with the test clock."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def read(self):
        if not self.connected:
            return None
        return StreamingState(self.pose.copy(), (1, 0, 0, 0, 0, 0, 0, 0, 0, 9.81), self.clock(), self.clock())

    def write_frozen(self, pose, weight):
        self.writes.append((pose.copy(), weight))


class Rig:
    def __init__(
        self, *, backend_kind="fake", fsm=None, allowlist=frozenset({500}),
        identity=lambda: "fake:g1-r0", max_delta_rad=0.08, init_fault=None, controller=True,
        arm=ClockedBackend,
    ):
        self.clock = Clock(10_000 * MS)
        self.arm = arm(self.clock)
        self.controller = ArmSdkDex1Controller(arm_sdk=self.arm) if controller else None
        self.node = Rnc1G1Node(
            controller=self.controller, backend_kind=backend_kind, identity=identity,
            fsm_sample=None if fsm is None else (lambda: fsm(self.clock)),
            fsm_allowlist=allowlist, max_delta_rad=max_delta_rad, init_fault=init_fault,
            clock=self.clock,
        )
        self.sent = []
        self.tick()  # the first tick reads the device identity

    def out(self, name, value, metadata=None):
        self.sent.append((name, value, metadata))

    def send(self, port, obj):
        text = obj if isinstance(obj, str) else json.dumps(obj)
        self.node.on_event({"type": "INPUT", "id": port, "value": pa.array([text]), "metadata": {}}, self.out)

    def tick(self, n=1):
        for _ in range(n):
            self.clock.advance(TICK_MS)
            self.node.on_event(
                {"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}, self.out,
            )

    def statuses(self):
        return [json.loads(v[0].as_py()) for n, v, _ in self.sent if n == "robot_status"]

    @property
    def status(self):
        return self.node.status()

    @property
    def writes(self):
        return self.arm.writes

    def grant(self, id):
        self.send("mode", request(self, "arm_sdk", id=id))
        assert self.status["grant_id"] == id, self.status["mode_reject"]

    def follow(self, grant_id, ticks, target=TARGET):
        for _ in range(ticks):
            action(self, grant_id, target)
            self.tick()


def request(rig, mode, *, id, epoch=None, boot_id=None, issued_ns=None):
    status = rig.node.status()
    return {
        "id": id,
        "mode": mode,
        "epoch": status["epoch"] if epoch is None else epoch,
        "boot_id": status["boot_id"] if boot_id is None else boot_id,
        "issued_ns": rig.clock() if issued_ns is None else issued_ns,
    }


def action(rig, grant_id, target=TARGET, *, age_ms=0, capture_ns=None):
    capture = rig.clock() - int(age_ms * MS) if capture_ns is None else capture_ns
    metadata = {
        "source_id": "xr", "calibration_id": "room", "tracking_state": "OK",
        "capture_monotonic_ns": capture, "capture_utc_ns": capture,
    }
    if grant_id is not None:
        metadata["grant_id"] = grant_id
    rig.node.on_event({
        "type": "INPUT", "id": "action_joint",
        "value": pa.array(target, type=pa.float32()), "metadata": metadata,
    }, rig.out)
    return capture


def assert_holds(writes, pose, weight):
    assert writes, "expected hold writes"
    for written, w in writes:
        np.testing.assert_array_equal(written, pose)
        assert w == weight


# -- grants ---------------------------------------------------------------


def test_mode_request_enables_and_echoes_id():
    rig = Rig()
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    status = rig.statuses()[-1]
    assert status["mode"] == "arm_sdk"
    assert status["grant_id"] == status["mode_id"] == "g-1"
    assert status["epoch"] == epoch + 1 and status["mode_reject"] is None
    assert not rig.writes  # the ramp-in starts with the first accepted action
    rig.follow("g-1", 1)
    assert rig.writes[-1][1] == pytest.approx(0.01)
    assert rig.status["state"] == "RUNNING"


@pytest.mark.parametrize("age_ms", [0, 1000])
def test_hardware_grant_needs_fresh_allowed_fsm(age_ms):
    rig = Rig(backend_kind="hardware", fsm=lambda clock: FsmSample(500, clock() - age_ms * MS))
    rig.grant("g-1")
    assert rig.status["mode"] == "arm_sdk"


def _malformed(rig):
    return [
        {**request(rig, "lowcmd_sim", id="g-1")},
        {k: v for k, v in request(rig, "arm_sdk", id="g-1").items() if k != "epoch"},
        {k: v for k, v in request(rig, "arm_sdk", id="g-1").items() if k != "mode"},
        {**request(rig, "arm_sdk", id="g-1"), "epoch": True},
        {**request(rig, "arm_sdk", id="g-1"), "epoch": "0"},
        {**request(rig, "arm_sdk", id="g-1"), "issued_ns": 1.5},
        {**request(rig, "arm_sdk", id="g-1"), "boot_id": 7},
    ]


PRECONDITIONS = [
    ("telemetry_unavailable", {}, lambda rig: setattr(rig.arm, "connected", False)),
    ("backend_unavailable", {"controller": False}, None),
    ("fsm_allowlist_empty",
     {"backend_kind": "hardware", "allowlist": frozenset(), "fsm": lambda c: FsmSample(500, c())}, None),
    ("fsm_unavailable", {"backend_kind": "hardware", "fsm": lambda c: None}, None),
    ("fsm_unavailable", {"backend_kind": "hardware", "fsm": lambda c: FsmSample(None, c())}, None),
    ("fsm_unavailable", {"backend_kind": "hardware", "fsm": lambda c: FsmSample(500, c() - 1001 * MS)}, None),
    ("fsm_unavailable", {"backend_kind": "hardware"}, None),
    ("fsm_not_allowed:3", {"backend_kind": "hardware", "fsm": lambda c: FsmSample(3, c())}, None),
    ("device_unidentified", {"identity": lambda: None}, None),
    ("estopped", {}, lambda rig: rig.send("estop", {"id": "e-1", "reason": "op"})),
    ("fault", {"init_fault": "backend_init_failed: x"}, None),
]


@pytest.mark.parametrize(
    "reason, kwargs, setup", PRECONDITIONS, ids=[f"{p[0]}-{i}" for i, p in enumerate(PRECONDITIONS)],
)
def test_mode_preconditions_reject_with_reason(reason, kwargs, setup):
    rig = Rig(**kwargs)
    if setup is not None:
        setup(rig)
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    status = rig.statuses()[-1]
    assert status["mode_reject"] == {"id": "g-1", "reason": reason}
    assert status["mode"] is None and status["grant_id"] is None and status["mode_id"] is None
    assert status["epoch"] == epoch
    rig.tick(5)
    assert not rig.writes


@pytest.mark.parametrize("index", range(7))
def test_malformed_mode_rejected_when_id_readable(index):
    rig = Rig()
    epoch = rig.status["epoch"]
    rig.send("mode", _malformed(rig)[index])
    status = rig.statuses()[-1]
    assert status["mode_reject"] == {"id": "g-1", "reason": "malformed"}
    assert status["mode"] is None and status["grant_id"] is None and status["epoch"] == epoch


@pytest.mark.parametrize(
    "payload", ["not json {", "[1]", '"g-1"', '{"mode": "arm_sdk"}', '{"id": "", "mode": null}', '{"id": 5}'],
)
def test_malformed_mode_without_id_only_logs(payload, caplog):
    rig = Rig()
    before = rig.status
    rig.send("mode", payload)
    after = rig.status
    assert after["mode_reject"] is None and after["epoch"] == before["epoch"]
    assert "mode" in caplog.text and "malformed" in caplog.text


# -- request freshness ------------------------------------------------------


STALE = [
    ("stale_boot", {"boot_id": "another-boot"}),
    ("stale_epoch", {"epoch_delta": -1}),
    ("stale_epoch", {"epoch_delta": +1}),
    ("expired", {"issued_delta_ms": -2001}),
    ("expired", {"issued_delta_ms": +51}),
]


@pytest.mark.parametrize("mode", ["arm_sdk", None])
@pytest.mark.parametrize("reason, change", STALE, ids=[f"{r}-{i}" for i, (r, _) in enumerate(STALE)])
def test_stale_boot_epoch_or_expired_requests_rejected(mode, reason, change):
    rig = Rig()
    rig.grant("g-0")
    rig.follow("g-0", 10)
    epoch = rig.status["epoch"]
    writes = len(rig.writes)
    msg = request(
        rig, mode, id="r-1", boot_id=change.get("boot_id"),
        epoch=epoch + change.get("epoch_delta", 0),
        issued_ns=rig.clock() + change.get("issued_delta_ms", 0) * MS,
    )
    rig.send("mode", msg)
    status = rig.statuses()[-1]
    assert len(rig.writes) == writes
    assert status["mode_reject"] == {"id": "r-1", "reason": reason}
    assert (status["mode"], status["mode_id"], status["grant_id"]) == ("arm_sdk", "g-0", "g-0")
    assert status["epoch"] == epoch
    last_pose, last_weight = rig.writes[-1]
    rig.tick(10)
    assert rig.status["mode"] == "arm_sdk"
    assert_holds(rig.writes[writes:], last_pose, last_weight)


@pytest.mark.parametrize("issued_delta_ms", [-2000, +50])
def test_request_age_boundaries_accepted(issued_delta_ms):
    rig = Rig()
    rig.send("mode", request(rig, "arm_sdk", id="g-1", issued_ns=rig.clock() + issued_delta_ms * MS))
    assert rig.status["grant_id"] == "g-1"


def test_queued_handback_after_estop_and_rearm_is_stale():
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 10)
    held = request(rig, None, id="hb-1")
    epoch = rig.status["epoch"]
    rig.send("estop", {"id": "e-1", "reason": "op"})
    rig.send("release", {"id": "r-1", "estop_id": "e-1", "latch_id": rig.status.get("latch_id")})
    assert rig.status["epoch"] == epoch + 2
    rig.tick(50)  # 1000 ms after issue
    writes = len(rig.writes)
    rig.send("mode", held)
    assert rig.status["mode_reject"] == {"id": "hb-1", "reason": "stale_epoch"}
    rig.tick(20)
    assert rig.status["mode"] == "arm_sdk"
    assert {w for _, w in rig.writes[writes:]} == {rig.writes[writes - 1][1]}


# -- claim -------------------------------------------------------------------


def test_claim_bumps_epoch_revokes_grant_without_motion():
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 16)
    last_pose, last_weight = rig.writes[-1]
    assert last_weight == pytest.approx(0.6)
    epoch = rig.status["epoch"]
    rig.send("claim", {"id": "c-1"})
    status = rig.statuses()[-1]
    assert status["epoch"] == epoch + 1
    assert status["grant_id"] is None and status["claim_id"] == "c-1" and status["mode"] == "arm_sdk"
    writes = len(rig.writes)
    rig.follow("g-1", 50, target=FAR)
    assert len(rig.writes) == writes + 50
    assert_holds(rig.writes[writes:], last_pose, last_weight)
    assert rig.status["state"] == "HOLDING"
    rig.send("claim", {"id": "c-1"})
    assert rig.status["epoch"] == epoch + 1

    rig.send("estop", {"id": "e-1", "reason": "op"})
    latched = rig.status
    rig.send("claim", {"id": "c-2"})
    after = rig.status
    assert after["epoch"] == latched["epoch"] + 1 and after["claim_id"] == "c-2"
    assert (after["state"], after["estop_id"], after["mode"]) == ("ESTOPPED", "e-1", "arm_sdk")


def test_claim_in_fault_keeps_fault_and_bumps_epoch():
    rig = Rig(init_fault="backend_init_failed: x")
    epoch = rig.status["epoch"]
    rig.send("claim", {"id": "c-1"})
    status = rig.status
    assert (status["state"], status["fault"]) == ("FAULT", "backend_init_failed: x")
    assert status["epoch"] == epoch + 1 and status["claim_id"] == "c-1"


@pytest.mark.parametrize("held_mode", [None, "arm_sdk"])
def test_old_handback_after_takeover_is_stale_and_motionless(held_mode):
    rig = Rig()
    rig.grant("g-old")
    rig.follow("g-old", 10)
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-old"})
    assert rig.status["mode"] == "arm_sdk" and rig.status["grant_id"] is None
    held = request(rig, held_mode, id="old-1")
    rig.send("claim", {"id": "c-new"})
    rig.tick(70)  # 1400 ms after issue
    writes = len(rig.writes)
    last_pose, last_weight = rig.writes[-1]
    rig.send("mode", held)
    assert rig.status["mode_reject"] == {"id": "old-1", "reason": "stale_epoch"}
    for _ in range(50):
        action(rig, "old-1", FAR)
        rig.tick()
        assert rig.status["mode"] == "arm_sdk"
    assert rig.status["grant_id"] is None
    assert_holds(rig.writes[writes:], last_pose, last_weight)


@pytest.mark.parametrize("order", ["old_first", "new_first"])
def test_request_from_restarted_gate_crossing(order):
    rig = Rig()
    old = request(rig, "arm_sdk", id="Y")
    rig.send("claim", {"id": "c-new"})
    assert rig.statuses()[-1]["claim_id"] == "c-new"
    new = request(rig, "arm_sdk", id="X")
    for msg in ([old, new] if order == "old_first" else [new, old]):
        rig.send("mode", msg)
        if msg is old:
            assert rig.status["mode_reject"] == {"id": "Y", "reason": "stale_epoch"}
    assert rig.status["grant_id"] == "X" and rig.status["mode_id"] == "X"


# -- duplicate ids -------------------------------------------------------------


def test_duplicate_id_not_reexecuted():
    rig = Rig()
    calls = []
    enable = rig.controller.enable
    rig.controller.enable = lambda *a: (calls.append(a), enable(*a))[1]
    msg = request(rig, "arm_sdk", id="g-1")
    rig.send("mode", msg)
    epoch, sent = rig.status["epoch"], len(rig.statuses())
    rig.send("mode", msg)
    assert len(calls) == 1 and rig.status["epoch"] == epoch
    assert len(rig.statuses()) == sent + 1  # the original result is re-sent once
    assert rig.statuses()[-1]["mode_reject"] is None

    rejected = request(rig, "arm_sdk", id="r-1", epoch=epoch - 1)
    rig.send("mode", rejected)
    rig.send("mode", request(rig, "arm_sdk", id="r-2", boot_id="other"))
    assert rig.status["mode_reject"] == {"id": "r-2", "reason": "stale_boot"}
    sent = len(rig.statuses())
    rig.send("mode", {**rejected, "epoch": epoch})  # same id, now valid: still not executed
    assert len(rig.statuses()) == sent + 1
    # Its original result is re-sent, not a new rejection or an execution.
    assert rig.statuses()[-1]["mode_reject"] == {"id": "r-1", "reason": "stale_epoch"}
    assert rig.status["grant_id"] == "g-1" and rig.status["epoch"] == epoch


def test_duplicate_ids_remembered_for_the_last_64():
    rig = Rig()
    first = request(rig, "arm_sdk", id="g-0")
    rig.send("mode", first)
    for i in range(63):
        rig.send("mode", request(rig, "arm_sdk", id=f"x-{i}", boot_id="other"))
    rig.send("mode", first)
    assert rig.status["mode_reject"]["id"] == "x-62"  # still remembered
    rig.send("mode", request(rig, "arm_sdk", id="x-63", boot_id="other"))
    rig.send("mode", first)  # now forgotten: evaluated again, its epoch is stale
    assert rig.status["mode_reject"] == {"id": "g-0", "reason": "stale_epoch"}


# -- action gating ---------------------------------------------------------------


def test_actions_need_current_grant_id():
    rig = Rig()
    action(rig, "g-1")  # before any grant
    rig.tick()
    rig.grant("g-1")
    rig.tick()
    assert not rig.writes
    action(rig, None)
    rig.tick()
    action(rig, "g-other")
    rig.tick()
    assert not rig.writes
    rig.grant("g-2")
    action(rig, "g-1")  # the previous grant
    rig.tick()
    assert not rig.writes and rig.status["state"] == "HOLDING"
    action(rig, "g-2")
    rig.tick()
    assert len(rig.writes) == 1 and rig.status["state"] == "RUNNING"


def test_revoke_drops_queued_actions_of_that_grant():
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 3)
    poses = [p for p, _ in rig.writes]
    assert len(poses) == 3 and not np.array_equal(poses[0], poses[2])
    epoch = rig.status["epoch"]
    rig.send("revoke", {"id": "rv-0", "grant_id": "g-other"})
    assert rig.status["grant_id"] == "g-1" and rig.status["epoch"] == epoch
    action(rig, "g-1", FAR)  # queued before the revoke is processed
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    status = rig.statuses()[-1]
    assert status["grant_id"] is None and status["epoch"] == epoch + 1 and status["mode"] == "arm_sdk"
    last_pose, last_weight = rig.writes[-1]
    writes = len(rig.writes)
    rig.tick()
    rig.follow("g-1", 5, target=FAR)
    assert_holds(rig.writes[writes:], last_pose, last_weight)
    assert rig.status["state"] == "HOLDING"
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    assert rig.status["epoch"] == epoch + 1


@pytest.mark.parametrize("age_ms, applied", [(50, True), (80, True), (90, False)])
def test_action_ages_from_capture_until_applied(age_ms, applied):
    rig = Rig()
    rig.grant("g-1")
    action(rig, "g-1", age_ms=age_ms)  # fresh on arrival; the next tick is 20 ms later
    rig.tick()
    assert len(rig.writes) == int(applied)
    assert rig.status["state"] == ("RUNNING" if applied else "HOLDING")


@pytest.mark.parametrize("age_ms, kept", [(100, True), (101, False), (-50, True), (-51, False)])
def test_action_freshness_checked_on_receipt(age_ms, kept):
    rig = Rig()
    rig.grant("g-1")
    action(rig, "g-1", age_ms=age_ms)
    assert (rig.node._pending is not None) == kept


def test_stale_future_or_non_monotonic_action_dropped():
    rig = Rig()
    rig.grant("g-1")
    action(rig, "g-1", age_ms=80)  # boundary: exactly 100 ms old when applied
    rig.tick()
    assert len(rig.writes) == 1
    rig.follow("g-1", 2)
    last = action(rig, "g-1", age_ms=-50)  # boundary: 50 ms in the future is accepted
    rig.tick()
    assert len(rig.writes) == 4 and rig.status["state"] == "RUNNING"
    hold_pose, hold_weight = rig.writes[-1]

    def dropped(**kw):
        writes = len(rig.writes)
        action(rig, "g-1", FAR, **kw)
        rig.tick()
        assert_holds(rig.writes[writes:], hold_pose, hold_weight)

    dropped(capture_ns=last)
    dropped(capture_ns=last - 1)
    dropped(age_ms=101)
    dropped(age_ms=-51)
    action(rig, "g-1", FAR)
    rig.tick()
    assert not np.array_equal(rig.writes[-1][0], hold_pose)


@pytest.mark.parametrize("max_delta, clamped", [(0.08, 12), (0.02, 20)])
def test_legs_always_measured_and_step_limited(max_delta, clamped):
    rig = Rig(max_delta_rad=max_delta)
    measured_legs = np.linspace(0.0, 0.1, 12, dtype=np.float32)
    rig.arm.pose[:12] = measured_legs
    target = FAR.copy()
    target[:12] = 0.4
    rig.grant("g-1")
    previous = rig.arm.pose.copy()
    rig.follow("g-1", 20, target=target)
    assert len(rig.writes) == 20
    for pose, _ in rig.writes:
        np.testing.assert_array_equal(pose[:12], measured_legs)
        assert np.abs(pose - previous).max() <= max_delta + 1e-6
        previous = pose
    assert rig.status["limits"]["clamp_ticks"] == clamped


def test_clamp_ticks_count_only_step_limited_arm_joints():
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 12)  # the arms have reached TARGET
    clamped = rig.status["limits"]["clamp_ticks"]
    rig.arm.pose[:12] = 0.5  # the measured legs jump: only the legs are step-limited
    rig.follow("g-1", 3)
    assert rig.status["limits"]["clamp_ticks"] == clamped
    rig.follow("g-1", 2, target=FAR)
    assert rig.status["limits"]["clamp_ticks"] == clamped + 2


def test_running_only_after_an_action_is_applied():
    rig = Rig()
    rig.grant("g-1")
    rig.arm.connected = False  # the accepted action cannot be applied on the next tick
    action(rig, "g-1")
    rig.tick()
    assert rig.status["state"] == "HOLDING" and not rig.writes
    rig.arm.connected = True
    rig.follow("g-1", 1)
    assert rig.status["state"] == "RUNNING"


def test_hold_after_100ms_without_action_reports_holding():
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 3)
    action(rig, "g-1")
    accepted_ns = rig.clock()
    rig.tick()
    pose, weight = rig.writes[-1]
    writes = len(rig.writes)
    while rig.clock() - accepted_ns < 100 * MS:
        assert rig.status["state"] == "RUNNING"
        rig.tick()
    assert rig.clock() - accepted_ns == 100 * MS and rig.status["state"] == "RUNNING"
    rig.tick()
    assert rig.status["state"] == "HOLDING"
    rig.tick(10)
    assert_holds(rig.writes[writes:], pose, weight)


# -- hand-back -------------------------------------------------------------------


def _following(rig, grant_id="g-1", ticks=30):
    rig.grant(grant_id)
    rig.follow(grant_id, ticks)
    assert rig.writes[-1][1] == 1.0


def test_handback_revokes_grant_and_actions_dropped_during_ramp():
    rig = Rig()
    _following(rig)
    pose = rig.writes[-1][0]
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, None, id="hb-1"))
    status = rig.statuses()[-1]
    assert (status["mode"], status["grant_id"], status["epoch"]) == ("releasing", None, epoch + 1)
    assert status["mode_id"] == "g-1" and status["state"] == "HOLDING"
    writes = len(rig.writes)
    rig.follow("g-1", 27, target=FAR)
    ramp = rig.writes[writes:]
    for written, _ in ramp:
        np.testing.assert_array_equal(written, pose)
    weights = [w for _, w in ramp]
    assert weights == sorted(weights, reverse=True) and weights[-3:] == [0.0] * 3
    assert rig.status["mode"] is None


def test_enable_rejected_while_releasing():
    rig = Rig()
    _following(rig)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.tick(5)
    rig.send("mode", request(rig, "arm_sdk", id="g-2"))
    status = rig.statuses()[-1]
    assert status["mode_reject"] == {"id": "g-2", "reason": "releasing"}
    assert status["mode"] == "releasing" and status["grant_id"] is None
    rig.tick(22)
    assert rig.status["mode"] is None and rig.status["mode_id"] == "hb-1"
    assert rig.writes[-1][1] == 0.0


def test_handback_rejected_while_releasing_estopped_or_fault():
    rig = Rig()
    _following(rig)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.send("mode", request(rig, None, id="hb-2"))
    assert rig.status["mode_reject"] == {"id": "hb-2", "reason": "releasing"}
    rig.tick(27)
    rig.send("estop", {"id": "e-1", "reason": "op"})
    rig.send("mode", request(rig, None, id="hb-3"))
    assert rig.status["mode_reject"] == {"id": "hb-3", "reason": "estopped"}
    faulted = Rig(init_fault="backend_unset")
    faulted.send("mode", request(faulted, None, id="hb-4"))
    assert faulted.status["mode_reject"] == {"id": "hb-4", "reason": "fault"}


def test_handback_receipt_only_after_final_zero_write():
    rig = Rig()
    _following(rig)
    rig.send("mode", request(rig, None, id="hb-1"))
    epoch = rig.status["epoch"]
    writes = len(rig.writes)
    for i in range(1, 28):
        rig.tick()
        status = rig.statuses()[-1]
        assert len(rig.writes) == writes + i
        if i < 27:
            assert (status["mode"], status["mode_id"], status["epoch"]) == ("releasing", "g-1", epoch)
    assert [w for _, w in rig.writes[-3:]] == [0.0, 0.0, 0.0]
    assert (status["mode"], status["mode_id"], status["epoch"]) == (None, "hb-1", epoch + 1)
    rig.tick(10)
    assert len(rig.writes) == writes + 27


def test_handback_before_any_write_completes_at_once():
    rig = Rig()
    rig.grant("g-1")
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, None, id="hb-1"))
    status = rig.statuses()[-1]
    assert (status["mode"], status["mode_id"], status["epoch"]) == (None, "hb-1", epoch + 2)
    rig.tick(5)
    assert not rig.writes


def test_handback_when_already_none_echoes_without_writes():
    rig = Rig()
    epoch = rig.status["epoch"]
    rig.send("mode", request(rig, None, id="hb-1"))
    status = rig.statuses()[-1]
    assert (status["mode"], status["mode_id"], status["epoch"]) == (None, "hb-1", epoch + 1)
    assert status["mode_reject"] is None
    rig.tick(10)
    assert not rig.writes


@pytest.mark.parametrize("ticks, weight", [(30, 1.0), (16, 0.6)])
def test_regrant_after_revoke_keeps_weight(ticks, weight):
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", ticks)
    assert rig.writes[-1][1] == pytest.approx(weight)
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    rig.tick(5)
    writes = len(rig.writes)
    rig.grant("g-2")
    rig.follow("g-2", 5, target=FAR)
    steps = np.diff([weight, *(w for _, w in rig.writes[writes:])])
    assert len(steps) == 5 and (steps >= -1e-9).all() and (steps <= 0.04 + 1e-9).all()


# -- epoch rule (PF3) ---------------------------------------------------------


def test_epoch_bumps_exactly_once_per_accepted_event(caplog):
    rig = Rig()
    epochs = [rig.status["epoch"]]

    def bump(port, obj):
        rig.send(port, obj)
        epochs.append(rig.status["epoch"])
        return epochs[-1] - epochs[-2]

    assert bump("release", {"id": "r-0", "estop_id": "none"}) == 0  # nothing latched
    assert bump("mode", request(rig, "arm_sdk", id="g-1")) == 1
    assert bump("claim", {"id": "c-1"}) == 1  # also revokes g-1, no extra bump
    assert rig.status["grant_id"] is None
    assert bump("claim", {"id": "c-1"}) == 0
    assert bump("claim", {"id": ""}) == 0
    assert bump("claim", "c-bare") == 0
    assert bump("mode", request(rig, "arm_sdk", id="g-2")) == 1
    assert bump("revoke", {"id": "rv-0", "grant_id": "g-1"}) == 0
    assert bump("revoke", {"id": "rv-1"}) == 0
    assert bump("estop", {"id": "e-1", "reason": "op"}) == 1  # also revokes g-2
    assert rig.status["grant_id"] is None
    assert bump("estop", {"id": "e-2", "reason": "op"}) == 0
    assert bump("mode", request(rig, "arm_sdk", id="g-3")) == 0  # rejected: estopped
    latch_id = rig.status.get("latch_id")
    assert bump("release", {"id": "r-1", "estop_id": "e-2", "latch_id": latch_id}) == 1
    assert bump("release", {"id": "r-2", "estop_id": "e-2", "latch_id": latch_id}) == 0
    assert rig.status["state"] == "HOLDING"
    assert "claim" in caplog.text and "revoke" in caplog.text
