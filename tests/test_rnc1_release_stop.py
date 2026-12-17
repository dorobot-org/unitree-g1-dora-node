"""Stop on Grip release in the RNC/1 driver (design stop-on-release r4 + r4.1 + r4.2; §5, driver items 1–8).

The real Rnc1G1Node with its action_joint and tick inputs, and a fake actuator that keeps every write with its two
times: the decide time (the clock when the write entered the backend: nothing in these rigs moves the clock between a
tick's start and its write) and the return time (the clock after it; later only when ``SlowWriteBackend`` makes a write
slow). Every case is judged on those writes and on the published ``robot_status``, never on the node's internals.
"""

import itertools
import json
import random
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pytest
from test_rnc1_mode import MS, ClockedBackend, Rig, request
from test_rnc1_workspace import arm_pose
from test_rnc1_write_rate import RHYTHMS

from unitree_g1_node import release_stop as rs
from unitree_g1_node.g1_23dof_dex1 import JOINT_MAX_25, SafetyGuard

LEFT, RIGHT = slice(13, 18), slice(18, 23)
A = rs.DECEL_RAD_S2
TICK_MS = 20
ABSENT = object()
EPS = 2e-6  # float32 commands
BASE = arm_pose(-0.4, 0.7, 0.0)  # both wrists well inside the box for every motion below


class Write(NamedTuple):
    decide_ns: int
    return_ns: int
    pose: np.ndarray
    weight: float


class SlowWriteBackend(ClockedBackend):
    """``write()`` first moves the injected clock on by ``delays_ms[n]`` (the n-th write, from 0), then records."""

    def __init__(self, clock):
        super().__init__(clock)
        self.delays_ms: dict[int, float] = {}
        self.log: list[Write] = []

    def _timed(self, original, pose, weight, **kwargs):
        entered = self.clock()
        delay = self.delays_ms.get(len(self.log))
        if delay:
            self.clock.advance(delay)
        original(pose, weight, **kwargs)
        self.log.append(Write(entered, self.clock(), np.asarray(pose, dtype=float).copy(), weight))

    def write(self, pose, weight, *, hold_grippers=False):
        self._timed(super().write, pose, weight, hold_grippers=hold_grippers)

    def write_frozen(self, pose, weight):
        self._timed(super().write_frozen, pose, weight)


# -- frames, ticks and rigs ------------------------------------------------------------------------------------


def frame(rig, *, clutch=(1, 1), seq=(0, 0), gen=0, target=None, capture_age_ms=0, tracking="OK", grant_id=None,
          capture_ns=None):
    """One action_joint frame received now. The keys go out as dora 1.1 gives them (lists); ``ABSENT`` leaves one
    out, any other value is sent as it is. A fresh frame at the clock reading of the last one comes 1 ms later, so
    that its capture is newer, as xr's are."""
    if capture_ns is None and capture_age_ms == 0 and rig.clock() <= getattr(rig, "last_capture", -1):
        rig.clock.advance(1)
    capture = rig.clock() - int(capture_age_ms * MS) if capture_ns is None else capture_ns
    rig.last_capture = max(capture, getattr(rig, "last_capture", -1))
    metadata = {
        "source_id": "xr", "calibration_id": "room", "tracking_state": tracking,
        "capture_monotonic_ns": capture, "capture_utc_ns": capture,
        "grant_id": rig.status["grant_id"] if grant_id is None else grant_id,
    }
    for name, value in (("clutch", clutch), ("release_seq", seq), ("forward_gen", gen)):
        if value is not ABSENT:
            metadata[name] = list(value) if isinstance(value, tuple) else value
    target = here(rig) if target is None else target
    rig.node.on_event({
        "type": "INPUT", "id": "action_joint",
        "value": pa.array(np.asarray(target, dtype=np.float32), type=pa.float32()), "metadata": metadata,
    }, rig.out)
    return capture


def tick_at(rig, gap_ms=0.0):
    """A tick ``gap_ms`` after now (0: at the same clock reading)."""
    rig.clock.advance(gap_ms)
    rig.node.on_event({"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}, rig.out)


def here(rig):
    """The command written last (the measured pose before the first write), as the 25-value stream."""
    return (rig.arm.log[-1].pose if rig.arm.log else rig.arm.pose).astype(np.float32).copy()


def arms(rig):
    return rig.status["arms"]


def states(rig):
    return [arm["state"] for arm in arms(rig)]


def writes_after(rig, index):
    return [w.pose for w in rig.arm.log[index:]]


def granted(*, pose=BASE, grant="g-1", **kwargs):
    rig = Rig(arm=SlowWriteBackend, **kwargs)
    rig.arm.pose[:] = pose
    rig.grant(grant)
    return rig


def engaged(rig, *, gen=0, ticks=3, seq=(0, 0)):
    """Frames with both arms engaged, holding where they are: the session is `on`, both arms FOLLOW."""
    for _ in range(ticks):
        frame(rig, gen=gen, seq=seq)
        rig.tick()
    assert rig.status["release_mode"] == "on" and states(rig) == ["follow", "follow"], rig.status
    return rig


def on_rig(**kwargs):
    return engaged(granted(**kwargs))


def drive(rig, v, ticks=3, *, lag=(4,), gen=0, seq=(0, 0), right=None):
    """Follow with the left arm's five joints at ``v`` rad/s, one 20 ms tick per frame: the ``lag`` joints chase a
    target far ahead at the step limit, the others land on targets ``v`` x 20 ms ahead. The right arm holds, or its
    joints chase ``right`` (rad, relative) at the step limit."""
    v = np.asarray(v, dtype=float)
    for _ in range(ticks):
        target = here(rig)
        target[LEFT] += v * TICK_MS / 1000
        for joint in lag:
            target[13 + joint] += np.sign(v[joint]) * 1.0
        if right is not None:
            target[RIGHT] += right
        frame(rig, gen=gen, seq=seq, target=target)
        rig.tick()
    return rig


def release(rig, *, seq=(1, 0), gen=0, clutch=(0, 1), phase_ms=7.0, target=None):
    """The left arm's release frame ``phase_ms`` after now: returns its receipt time, the latch T_L. The writes from
    ``rig.latched_at`` on are the ones after it (a write decided at the same clock reading came before it)."""
    rig.clock.advance(phase_ms)
    rig.latched_at = len(rig.arm.log)
    frame(rig, clutch=clutch, seq=seq, gen=gen, target=target)
    return rig.clock()


def released_ticks(rig, ticks, *, seq=(1, 0), gen=0, frames=True, gap_ms=TICK_MS):
    """Ticks after a release; each one gets a frame first, in which the released left arm's target is far away
    (the driver must not look at it) and the right arm holds."""
    for _ in range(ticks):
        rig.clock.advance(gap_ms)
        if frames:
            target = here(rig)
            target[LEFT] += 0.5
            frame(rig, clutch=(0, 1), seq=seq, gen=gen, target=target)
        tick_at(rig)


def held_rig(*, gen=0, seq=1, **kwargs):
    """The left arm followed at 4 rad/s, was released with ``seq`` and is HELD; returns the rig and held position."""
    rig = engaged(granted(**kwargs), gen=gen)
    drive(rig, [0, 0, 0, 0, 4], 2, gen=gen)
    release(rig, seq=(seq, 0), gen=gen)
    released_ticks(rig, 8, seq=(seq, 0), gen=gen)
    assert states(rig)[0] == "held", arms(rig)
    held = np.array(arms(rig)[0]["held"])
    np.testing.assert_array_equal(here(rig)[LEFT], held.astype(np.float32))
    return rig, held


def assert_left_at(poses, held):
    assert poses, "expected writes"
    for pose in poses:
        np.testing.assert_array_equal(pose[LEFT], np.asarray(held, dtype=np.float32))


def status_counts(rig):
    limits = rig.status["limits"]
    return {name: limits[f"release_{name}"] for name in ("stops", "refusals", "malformed", "stale")}


# -- advertised ----------------------------------------------------------------------------------------------------


def _released_to_the_target(keys):
    rig = granted()
    engaged_keys = {"clutch": (1, 1), "seq": (0, 0), "gen": 0} if keys else {"clutch": ABSENT, "seq": ABSENT,
                                                                            "gen": ABSENT}
    released_keys = {"clutch": (0, 1), "seq": (1, 0), "gen": 0} if keys else engaged_keys
    far = here(rig)
    far[17] += 0.6
    for _ in range(3):
        frame(rig, target=here(rig), **engaged_keys)
        rig.tick()
    for _ in range(2):
        frame(rig, target=far, **engaged_keys)
        rig.tick()
    for _ in range(10):  # xr goes on sending the last target after the release, as today
        frame(rig, target=far, **released_keys)
        rig.tick()
    return rig


def test_release_stop_advertised_when_enabled():
    """§4.1: the capability is always advertised, with no switch left (R23). A grant whose frames carry the keys
    decides `on` and the released arm stops short of the last target; one whose frames carry none is `legacy` and
    goes on to it, as before this design."""
    assert not hasattr(rs, "RELEASE_STOP_ADVERTISED")
    with_keys, without = _released_to_the_target(True), _released_to_the_target(False)
    for rig, mode, reason in ((with_keys, "on", None), (without, "legacy", "no_clutch_keys")):
        statuses = rig.statuses()
        assert all(status["release_hold"] == rs.CAPABILITY for status in statuses)
        assert statuses[0]["release_mode"] is None
        assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == (mode, reason)
        assert {f"release_{name}" for name in ("stops", "refusals", "malformed", "stale")} <= set(rig.status["limits"])
    start = with_keys.arm.log[0].pose[17]
    assert states(with_keys) == ["held", "follow"] and status_counts(with_keys)["stops"] == 1
    assert with_keys.arm.log[-1].pose[17] - start < 0.6 - 0.1  # held short of the far target
    assert states(without) == ["init", "init"] and status_counts(without)["stops"] == 0
    assert without.arm.log[-1].pose[17] == pytest.approx(start + 0.6, abs=1e-6)  # it went on to the last target


# -- 1. a release is never lost ---------------------------------------------------------------------------------


def _assert_stopped_without_chasing(rig, start, latch_ns, v0=4.0):
    """The left arm stopped within its bound and never took the far targets of later frames."""
    assert states(rig)[0] == "held"
    stop = arms(rig)[0]["stop"]
    assert stop["latch_ns"] == latch_ns
    moved = np.abs(here(rig)[LEFT] - start[LEFT])
    assert moved.max() <= v0 * v0 / (2 * A) + EPS


def test_burst_zero_then_release_between_ticks_stops():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    start = here(rig)
    latch = release(rig, seq=(1, 0), clutch=(0, 1))
    far = here(rig)
    far[LEFT] += 0.5
    rig.clock.advance(2)
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)  # pressed again before the tick: `_pending` is overwritten
    assert states(rig)[0] == "stopping"
    released_ticks(rig, 8)
    _assert_stopped_without_chasing(rig, start, latch)
    assert arms(rig)[0]["stop"]["seq"] == 1


def test_lost_release_frames_next_engaged_with_larger_seq_stops():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    start = here(rig)
    far = here(rig)
    far[LEFT] += 0.5
    latch = release(rig, seq=(1, 0), clutch=(1, 1), target=far)  # the clutch-0 frames were all lost
    released_ticks(rig, 8)
    _assert_stopped_without_chasing(rig, start, latch)
    assert (arms(rig)[0]["release_seq"], arms(rig)[0]["stop"]["seq"]) == (1, 1)


def test_out_of_order_keys_take_max():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    start = here(rig)
    latch = release(rig, seq=(2, 0))
    rig.clock.advance(1)
    frame(rig, clutch=(0, 1), seq=(1, 0), capture_ns=latch - MS)  # older and smaller: dropped, as malformed
    assert status_counts(rig)["malformed"] == 1
    released_ticks(rig, 8, seq=(2, 0))
    _assert_stopped_without_chasing(rig, start, latch)
    assert (arms(rig)[0]["release_seq"], arms(rig)[0]["stop"]["seq"]) == (2, 2)
    assert status_counts(rig)["stops"] == 1


def test_smaller_seq_in_same_gen_is_malformed():
    """xr restarted inside one generation: its frames are dropped, the arms hold where the last write left them."""
    rig = on_rig()
    frame(rig, seq=(0, 3))
    rig.tick()
    assert arms(rig)[1]["release_seq"] == 3
    before = len(rig.arm.log)
    held = here(rig)
    far = here(rig)
    far[17] += 0.5
    for _ in range(5):
        frame(rig, seq=(0, 1), target=far)
        rig.tick()
    assert status_counts(rig)["malformed"] == 5
    assert rig.status["release_mode"] == "on" and arms(rig)[1]["release_seq"] == 3
    for pose in writes_after(rig, before):
        np.testing.assert_array_equal(pose[LEFT], held[LEFT])


# -- 2. re-engaging ---------------------------------------------------------------------------------------------


def test_reengage_conditions_each_counterexample():
    # 2: not engaged, or the adopted frame's key is smaller than the arm's: HELD, no motion
    rig, held = held_rig()
    index = len(rig.arm.log)
    near = here(rig)
    near[17] += 0.05
    frame(rig, clutch=(0, 1), seq=(1, 0), target=near)
    rig.tick()
    assert states(rig)[0] == "held"
    rig.clock.advance(5)
    pressed = frame(rig, clutch=(1, 1), seq=(1, 0), target=near)  # adopted at the tick, with key (0, 1)
    rig.clock.advance(1)
    frame(rig, clutch=(0, 1), seq=(2, 0), capture_ns=pressed - MS)  # released again: older, so not adopted
    rig.tick()
    assert states(rig)[0] == "held" and arms(rig)[0]["release_seq"] == 2
    assert_left_at(writes_after(rig, index), held)
    # 3: one joint more than 0.1 rad away: REFUSED, no motion
    rig, held = held_rig()
    index = len(rig.arm.log)
    far = here(rig)
    far[LEFT] += [0.0, 0.0, 0.0, 0.0, 0.101]
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    assert states(rig)[0] == "refused" and status_counts(rig)["refusals"] == 1
    # 4: that key was refused: near or not, it never engages
    for _ in range(3):
        frame(rig, clutch=(1, 1), seq=(1, 0), target=here(rig))
        rig.tick()
    assert states(rig)[0] == "refused" and status_counts(rig)["refusals"] == 1
    assert_left_at(writes_after(rig, index), held)
    # all four: HELD, engaged, the same key, every joint within 0.1 rad -> FOLLOW, this tick
    rig, held = held_rig()
    near = here(rig)
    near[LEFT] += [0.099, -0.099, 0.05, 0.0, 0.099]
    frame(rig, clutch=(1, 1), seq=(1, 0), target=near)
    rig.tick()
    assert states(rig)[0] == "follow"
    np.testing.assert_allclose(here(rig)[LEFT] - held, [0.08, -0.08, 0.05, 0.0, 0.08], atol=1e-6)  # on its way


def test_press_during_stopping_waits_for_held():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    start = here(rig)
    latch = release(rig)
    rig.tick()
    assert states(rig)[0] == "stopping"
    near = here(rig)
    for _ in range(3):  # pressed again at once, the hand where the arm is: it decelerates all the same
        frame(rig, clutch=(1, 1), seq=(1, 0), target=near)
        rig.tick()
    assert states(rig)[0] in ("stopping", "held")
    while states(rig)[0] == "stopping":
        frame(rig, clutch=(1, 1), seq=(1, 0), target=near)
        rig.tick()
    stop = arms(rig)[0]["stop"]
    assert stop["held_ns"] >= latch + 100 * MS - 20 * MS and stop["end"] == "rest"
    assert np.abs(here(rig)[LEFT] - start[LEFT]).max() <= 0.2 + EPS
    # the first press adopted after HELD decides: the hand moved on meanwhile, more than 0.1 rad away
    far = here(rig)
    far[17] += 0.3
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    assert states(rig)[0] == "refused"


def test_refused_unlocks_paths():
    rig, held = held_rig()
    index = len(rig.arm.log)
    far = here(rig)
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    assert states(rig)[0] == "refused"
    frame(rig, clutch=(1, 1), seq=(1, 0), target=here(rig))  # the same key, now near: still REFUSED
    rig.tick()
    assert states(rig)[0] == "refused"
    frame(rig, clutch=(0, 1), seq=(2, 0))  # released (a larger seq): HELD again, nothing moves
    rig.tick()
    assert states(rig)[0] == "held" and arms(rig)[0]["release_seq"] == 2
    assert_left_at(writes_after(rig, index), held)
    near = here(rig)
    near[17] += 0.08
    frame(rig, clutch=(1, 1), seq=(2, 0), target=near)
    rig.tick()
    assert states(rig)[0] == "follow"
    np.testing.assert_allclose(here(rig)[17], near[17], atol=1e-6)

    # REFUSED, its release frames all lost, the next frame a press with a larger seq
    for offset, want, refusals in ((0.05, "follow", 1), (0.5, "refused", 2)):
        rig, held = held_rig()
        far = here(rig)
        far[17] += 0.5
        frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
        rig.tick()
        assert states(rig)[0] == "refused"
        target = here(rig)
        target[17] += offset
        frame(rig, clutch=(1, 1), seq=(2, 0), target=target)
        assert states(rig)[0] == "held"  # phase (i), on receipt: unlocked only
        rig.tick()
        assert states(rig)[0] == want and status_counts(rig)["refusals"] == refusals
    # ... and if that press frame is stale it only unlocks: no engagement is decided on it
    rig, held = held_rig()
    far = here(rig)
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    index = len(rig.arm.log)
    near = here(rig)
    near[17] += 0.05
    frame(rig, clutch=(1, 1), seq=(2, 0), target=near, capture_age_ms=140)
    rig.tick()
    assert states(rig)[0] == "held" and status_counts(rig)["refusals"] == 1
    assert_left_at(writes_after(rig, index), held)


def test_other_arm_follows_at_full_rate():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2, right=np.array([0, 0, 0, 0, 1.0]))
    release(rig)
    index = len(rig.arm.log)
    for _ in range(10):
        target = here(rig)
        target[22] += 1.0  # the right wrist chases a target far ahead
        rig.clock.advance(TICK_MS)
        frame(rig, clutch=(0, 1), seq=(1, 0), target=target)
        tick_at(rig)
    assert states(rig) == ["held", "follow"]
    log = rig.arm.log[index - 1:]
    for before, after in itertools.pairwise(log):  # the full step limit on every tick, 0.08 rad per 20 ms
        assert after.pose[22] - before.pose[22] == pytest.approx(0.08, abs=1e-6)


# -- 3. the two phases (m6.py) ------------------------------------------------------------------------------------


def _assert_no_motion(rig, index, held):
    assert_left_at(writes_after(rig, index), held)


def test_stale_near_then_fresh_far_refuses_without_motion():
    rig, held = held_rig()
    index = len(rig.arm.log)
    near, far = here(rig), here(rig)
    near[17] += 0.05
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(1, 0), target=near, capture_age_ms=140)
    rig.tick()
    assert states(rig)[0] == "held" and status_counts(rig)["refusals"] == 0
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    assert states(rig)[0] == "refused" and status_counts(rig)["refusals"] == 1
    _assert_no_motion(rig, index, held)


def test_stale_far_then_fresh_near_follows():
    rig, _ = held_rig()
    near, far = here(rig), here(rig)
    near[17] += 0.05
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far, capture_age_ms=140)
    rig.tick()
    assert states(rig)[0] == "held"
    frame(rig, clutch=(1, 1), seq=(1, 0), target=near)
    rig.tick()
    assert states(rig)[0] == "follow"
    np.testing.assert_allclose(here(rig)[17], near[17], atol=1e-6)


def test_out_of_order_near_frame_not_adopted():
    rig, held = held_rig()
    index = len(rig.arm.log)
    near, far = here(rig), here(rig)
    near[17] += 0.05
    far[17] += 0.5
    fresh = frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.clock.advance(5)
    frame(rig, clutch=(1, 1), seq=(1, 0), target=near, capture_ns=fresh - 50 * MS)
    rig.tick()
    assert states(rig)[0] == "refused"
    _assert_no_motion(rig, index, held)


@pytest.mark.parametrize("tracking", ["DEGRADED", "LOST"])
def test_release_frame_with_tracking_not_ok_latches_on_receipt(tracking):
    """§4.2 phase (i) runs before the tracking check: xr's tracking_lost auto-release reaches the driver on exactly
    such frames. The latch is the frame's receipt; the arm stops by the law from there and is never re-engaged."""
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    start = here(rig)
    rig.clock.advance(7)
    rig.latched_at = len(rig.arm.log)
    latch = rig.clock()
    frame(rig, clutch=(0, 1), seq=(1, 0), tracking=tracking)
    assert states(rig)[0] == "stopping"  # on receipt, before any tick
    stop = arms(rig)[0]["stop"]
    assert (stop["latch_ns"], stop["cause"], stop["v0_max"]) == (latch, "seq", pytest.approx(4.0, rel=1e-5))
    for _ in range(8):
        rig.clock.advance(TICK_MS)
        frame(rig, clutch=(0, 1), seq=(1, 0), tracking=tracking)
        tick_at(rig)
    assert states(rig)[0] == "held"
    assert np.abs(here(rig)[LEFT] - start[LEFT]).max() <= 4.0 * 4.0 / (2 * A) + EPS
    check_writes(rig, latch)


def test_tracking_not_ok_near_frame_keeps_held():
    rig, held = held_rig()
    index = len(rig.arm.log)
    near = here(rig)
    near[17] += 0.05
    for tracking in ("DEGRADED", "LOST"):
        frame(rig, clutch=(1, 1), seq=(1, 0), target=near, tracking=tracking)
        rig.tick()
        assert states(rig)[0] == "held"
    _assert_no_motion(rig, index, held)


@pytest.mark.parametrize("offset", [0.05, 0.5], ids=["near", "far"])
def test_frame_fresh_on_receipt_but_aged_at_the_tick_is_not_adopted(offset):
    """§4.2 step 8: phase (ii) runs only on the frame the tick adopted. A press frame fresh on receipt that is
    more than 100 ms old when the next tick comes is never adopted: near, it does not re-engage (no FOLLOW); far,
    it does not refuse (no REFUSED). The held arm's writes stay at ``held``."""
    rig, held = held_rig()
    target = here(rig)
    target[17] += offset
    rig.clock.advance(TICK_MS)
    frame(rig, clutch=(1, 1), seq=(1, 0), target=target)  # fresh on receipt: it waits in _pending
    index = len(rig.arm.log)
    tick_at(rig, 101)  # the tick comes 101 ms after its capture: too old to adopt
    assert states(rig)[0] == "held"
    tick_at(rig, TICK_MS)
    assert states(rig)[0] == "held" and rig.status["limits"]["release_refusals"] == 0
    _assert_no_motion(rig, index, held)


def test_first_cross_generation_stop_latches_at_receipt():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    t = release(rig, gen=1, seq=(0, 0), clutch=(0, 0))  # generation B's first frame, release_seq 0
    after = rig.latched_at
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["cause"], stop["latch_ns"]) == ("stopping", "gen", t)
    released_ticks(rig, 1, seq=(0, 0), gen=1, gap_ms=13)
    rig.clock.advance(TICK_MS + 10 - 13)  # 30 ms after T: the key changes while STOPPING
    frame(rig, clutch=(0, 0), seq=(1, 0), gen=1)
    assert arms(rig)[0]["stop"]["latch_ns"] == t and arms(rig)[0]["release_seq"] == 1
    released_ticks(rig, 8, seq=(1, 0), gen=1)
    stop = arms(rig)[0]["stop"]
    assert stop["latch_ns"] == t and stop["end"] == "rest"
    assert any(w.decide_ns == stop["held_ns"] for w in rig.arm.log)
    assert 100 * MS <= stop["held_ns"] - t < 100 * MS + TICK_MS * MS  # T + V/A, not T + 30 ms + V/A
    check_writes(rig, t)
    assert rig.arm.log[after:] and stop["last_move_decide_ns"] - t < 100 * MS


# -- 4. generations (m6.py) ------------------------------------------------------------------------------------------


def _a_then_b_held():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig, gen=1, seq=(0, 0), clutch=(0, 0))
    released_ticks(rig, 8, seq=(0, 0), gen=1)
    assert states(rig)[0] == "held" and arms(rig)[0]["gen"] == 1
    return rig, np.array(arms(rig)[0]["held"])


def test_late_old_generation_press_after_b_held():
    rig, held = _a_then_b_held()
    index = len(rig.arm.log)
    stale = status_counts(rig)["stale"]
    far = here(rig)
    far[17] += 0.5
    far[22] -= 0.3
    waiting = here(rig)
    waiting[22] += 0.05
    frame(rig, clutch=(0, 1), seq=(0, 0), gen=1, target=waiting)  # a B frame, pending: the right arm engages
    rig.clock.advance(1)
    frame(rig, clutch=(1, 1), seq=(0, 0), gen=0, target=far)
    rig.clock.advance(1)
    frame(rig, clutch=(1, 1), seq=(9, 0), gen=0, target=far)
    assert status_counts(rig)["stale"] == stale + 2
    assert (states(rig)[0], arms(rig)[0]["gen"], arms(rig)[0]["release_seq"]) == ("held", 1, 0)
    rig.tick()
    assert here(rig)[22] == pytest.approx(waiting[22], abs=1e-6)  # the B frame stayed in `_pending`
    assert states(rig) == ["held", "follow"]
    _assert_no_motion(rig, index, held)
    assert not any(np.allclose(pose[LEFT], far[LEFT], atol=1e-3) for pose in writes_after(rig, index))


def test_held_survives_generation():
    rig, held = held_rig(gen=0)
    index = len(rig.arm.log)
    frame(rig, clutch=(0, 0), seq=(0, 0), gen=3)  # a new generation: xr released both arms at its start
    rig.tick()
    assert states(rig)[0] == "held" and arms(rig)[0]["gen"] == 3
    _assert_no_motion(rig, index, held)
    near = here(rig)
    near[17] += 0.05
    frame(rig, clutch=(1, 1), seq=(0, 0), gen=3, target=near)
    rig.tick()
    assert states(rig)[0] == "follow"
    rig, held = held_rig(gen=0)
    frame(rig, clutch=(0, 0), seq=(0, 0), gen=3)
    rig.tick()
    far = here(rig)
    far[17] += 0.3
    frame(rig, clutch=(1, 1), seq=(0, 0), gen=3, target=far)
    rig.tick()
    assert states(rig)[0] == "refused"


def test_refused_unlocks_on_generation():
    rig, held = held_rig()
    far = here(rig)
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(1, 0), target=far)
    rig.tick()
    assert states(rig)[0] == "refused"
    index = len(rig.arm.log)
    frame(rig, clutch=(0, 0), seq=(0, 0), gen=1)
    rig.tick()
    assert states(rig)[0] == "held" and arms(rig)[0]["gen"] == 1
    _assert_no_motion(rig, index, held)


def test_init_across_generation_jump_of_two():
    rig = granted()
    hold = here(rig)
    frame(rig, clutch=(0, 0), gen=0, target=hold)  # INIT follows the hold target, as today
    rig.tick()
    weights = [w.weight for w in rig.arm.log]
    moved = hold.copy()
    moved[17] += 0.05  # the gate's new start: a new hold target
    for _ in range(3):
        frame(rig, clutch=(0, 0), gen=2, target=moved)
        rig.tick()
    assert states(rig) == ["init", "init"] and arms(rig)[0]["gen"] == 2
    np.testing.assert_allclose(here(rig)[17], moved[17], atol=1e-6)
    weights = [w.weight for w in rig.arm.log]
    assert weights == sorted(weights) and weights[0] < weights[-1] < 0.2  # the ramp-in goes on, it does not restart


def test_missing_forward_gen_in_on_session_is_malformed():
    rig = on_rig()
    before = len(rig.arm.log)
    held = here(rig)
    far = here(rig)
    far[17] += 0.5
    for _ in range(3):
        frame(rig, gen=ABSENT, target=far)
        rig.tick()
    assert status_counts(rig)["malformed"] == 3 and rig.status["release_mode"] == "on"
    for pose in writes_after(rig, before):
        np.testing.assert_array_equal(pose, held)


# -- #400: the stop's identity is frozen at the latch -------------------------------------------------------------


def test_key_advance_during_stopping_keeps_latch_identity():
    rig = granted()
    engaged(rig, gen=5)
    drive(rig, [0, 0, 0, 0, 4], 2, gen=5)
    latch = release(rig, gen=5, seq=(1, 0))
    rig.clock.advance(20)
    frame(rig, clutch=(1, 1), seq=(1, 0), gen=5)  # pressed again
    rig.clock.advance(5)
    frame(rig, clutch=(0, 1), seq=(2, 0), gen=5)  # and released again, before any tick
    status = rig.statuses()[-1]
    arm = status["arms"][0]
    assert arm["state"] == "stopping" and arm["release_seq"] == 2
    stop = arm["stop"]
    assert (stop["seq"], stop["gen"], stop["latch_ns"], stop["cause"]) == (1, 5, latch, "seq")
    assert (stop["session"], stop["boot"]) == (status["grant_id"], status["boot_id"])


def test_cross_generation_stop_records_gen_cause():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig, gen=4, seq=(0, 0), clutch=(0, 0))
    stop = arms(rig)[0]["stop"]
    assert (stop["cause"], stop["gen"], stop["seq"], stop["from_state"]) == ("gen", 4, 0, "follow")
    rig = granted()
    frame(rig, clutch=(0, 0), seq=(2, 0), gen=0)  # INIT, the first frame already has seq 2
    stop = arms(rig)[0]["stop"]
    assert (stop["cause"], stop["seq"], stop["from_state"]) == ("seq", 2, "init")


# -- the session's identity (#398 P1-1) ---------------------------------------------------------------------------


def test_late_frame_of_previous_grant_never_touches_new_grant():
    rig = engaged(granted(grant="A"))
    drive(rig, [0, 0, 0, 0, 4], 2)
    rig.send("revoke", {"id": "rv-1", "grant_id": "A"})
    rig.grant("B")
    engaged(rig)
    drive(rig, [0, 0, 0, 0, 4], 2)
    release(rig)
    released_ticks(rig, 8)
    assert states(rig)[0] == "held"
    before = (rig.status["arms"], status_counts(rig))
    index = len(rig.arm.log)
    held = np.array(arms(rig)[0]["held"])
    far = here(rig)
    far[17] += 0.5
    frame(rig, clutch=(1, 1), seq=(0, 0), gen=0, target=far, grant_id="A")
    rig.tick()
    after = (rig.status["arms"], status_counts(rig))
    assert _without_offsets(after[0]) == _without_offsets(before[0]) and after[1] == before[1]
    _assert_no_motion(rig, index, held)
    assert not any(np.allclose(pose[17], far[17], atol=1e-3) for pose in writes_after(rig, index))


def _without_offsets(arm_list):
    return [{**arm, "stop": arm["stop"] and {k: v for k, v in arm["stop"].items() if k != "mono_to_utc_ns"}}
            for arm in arm_list]


# -- 5. the session (m7.py) ------------------------------------------------------------------------------------------

V = {"clutch": (1, 1), "seq": (0, 0), "gen": 0}
FIRST_FRAMES = {
    "X2+GP": ({}, "on", None),
    "X0+GP": ({"clutch": ABSENT, "seq": ABSENT}, "legacy", "no_clutch_keys"),
    "X2+GA": ({"gen": ABSENT}, "legacy", "no_forward_gen"),
    "X0+GA": ({"clutch": ABSENT, "seq": ABSENT, "gen": ABSENT}, "legacy", "no_clutch_keys"),
    "X1+GP": ({"seq": ABSENT}, "pending", "partial_clutch_keys"),
    "X1+GA": ({"clutch": ABSENT, "gen": ABSENT}, "pending", "partial_clutch_keys"),
    "X1+GM": ({"clutch": ABSENT, "gen": 1.0}, "pending", "malformed"),
    "X0+GM": ({"clutch": ABSENT, "seq": ABSENT, "gen": -1}, "pending", "malformed"),
    "X2+GM": ({"gen": 1.0}, "pending", "malformed"),
    "XM+GP clutch length 3": ({"clutch": [1, 1, 1]}, "pending", "malformed"),
    "XM+GA clutch value 2": ({"clutch": [1, 2], "gen": ABSENT}, "pending", "malformed"),
    "XM+GM release_seq -1": ({"seq": [-1, 0], "gen": -1}, "pending", "malformed"),
}


@pytest.mark.parametrize("name", FIRST_FRAMES)
def test_first_frame_classes(name):
    keys, mode, reason = FIRST_FRAMES[name]
    rig = granted()
    assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == ("pending", None)
    target = here(rig)
    target[17] += 0.05
    for _ in range(3):
        frame(rig, target=target, **{**V, **keys})
        rig.tick()
    status = rig.status
    assert (status["release_mode"], status["release_mode_reason"]) == (mode, reason)
    if mode == "pending":  # dropped: the arms stay where they are, nothing is written
        assert rig.arm.log == [] and status_counts(rig)["malformed"] == 3
        assert status["state"] == "HOLDING"
    else:
        assert status_counts(rig)["malformed"] == 0
        assert here(rig)[17] == pytest.approx(target[17], abs=1e-6)


def test_drop_then_valid_frame_decides_on():
    rig = granted()
    frame(rig, seq=ABSENT)
    rig.tick()
    assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == ("pending", "partial_clutch_keys")
    frame(rig)
    rig.tick()
    assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == ("on", None)
    assert states(rig) == ["follow", "follow"] and status_counts(rig)["malformed"] == 1


def test_on_never_downgrades():
    rig = on_rig()
    before = len(rig.arm.log)
    held = here(rig)
    far = here(rig)
    far[17] += 0.5
    for keys in ({"clutch": ABSENT, "seq": ABSENT}, {"gen": ABSENT}, {"seq": ABSENT}):
        frame(rig, target=far, **{**V, **keys})
        rig.tick()
    assert rig.status["release_mode"] == "on" and status_counts(rig)["malformed"] == 3
    for pose in writes_after(rig, before):
        np.testing.assert_array_equal(pose, held)


def test_legacy_never_upgrades_and_follows_as_today():
    rig = granted()
    frame(rig, clutch=ABSENT, seq=ABSENT, gen=ABSENT)
    rig.tick()
    assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == ("legacy", "no_clutch_keys")
    far = here(rig)
    far[17] += 0.4
    for _ in range(10):  # keys now, a release among them: still legacy, it walks on to the last target
        frame(rig, clutch=(0, 1), seq=(1, 0), gen=0, target=far)
        rig.tick()
    assert rig.status["release_mode"] == "legacy" and states(rig) == ["init", "init"]
    assert here(rig)[17] == pytest.approx(far[17], abs=1e-6)
    assert status_counts(rig) == {"stops": 0, "refusals": 0, "malformed": 0, "stale": 0}


def test_status_release_fields():
    rig = Rig(arm=SlowWriteBackend)
    status = rig.statuses()[-1]
    assert status["release_hold"] == {"version": 1, "decel_rad_s2": 40.0, "gap_ms": 60, "reengage_rad": 0.1}
    assert (status["release_mode"], status["release_mode_reason"], status["arms"]) == (None, None, None)
    assert status_counts(rig) == {"stops": 0, "refusals": 0, "malformed": 0, "stale": 0}
    rig.arm.pose[:] = BASE
    rig.grant("g-1")
    status = rig.statuses()[-1]
    assert status["release_mode"] == "pending"
    assert status["arms"] == [
        {"state": "init", "gen": 0, "release_seq": 0, "held": None, "stop": None},
        {"state": "init", "gen": 0, "release_seq": 0, "held": None, "stop": None},
    ]
    engaged(rig, gen=2)
    drive(rig, [0, 0, 0, 0, 4], 2, gen=2)
    sent = len(rig.statuses())
    latch = release(rig, gen=2)
    assert len(rig.statuses()) == sent + 1  # the latch is published at once, before the next tick
    released_ticks(rig, 8, gen=2)
    status = rig.statuses()[-1]
    left = status["arms"][0]
    assert (left["state"], left["gen"], left["release_seq"]) == ("held", 2, 1)
    assert left["held"] == pytest.approx(list(here(rig)[LEFT].astype(float)))
    stop = left["stop"]
    assert set(stop) == {
        "session", "boot", "gen", "arm", "seq", "cause", "from_state", "latch_ns", "v0_max", "last_move_decide_ns",
        "last_move_return_ns", "held_ns", "first_zero_return_ns", "end", "max_return_ms", "mono_to_utc_ns",
    }
    assert (stop["session"], stop["boot"], stop["gen"], stop["arm"], stop["seq"]) == (
        "g-1", status["boot_id"], 2, "left", 1)
    assert stop["latch_ns"] == latch and stop["v0_max"] == pytest.approx(4.0, rel=1e-5)
    assert abs(stop["mono_to_utc_ns"] - (status["ts_ns"] - rig.clock())) < 10**9
    assert status_counts(rig)["stops"] == 1
    # the clock offset alone never forces a status (a counter alone: test_a_release_counter_alone_never_forces...)
    sent = len(rig.statuses())
    for _ in range(5):  # 30 ms apart: 150 ms, less than the 200 ms period
        rig.clock.advance(30)
        frame(rig, clutch=(0, 1), seq=(1, 0), gen=2, target=here(rig))
        tick_at(rig)
    frame(rig, clutch=(0, 1), seq=(1, 0), gen=1)  # stale, counted
    assert status_counts(rig)["stale"] == 1
    assert len(rig.statuses()) - sent <= 1


@pytest.mark.parametrize("counter", ["stale", "malformed"])
def test_a_release_counter_alone_never_forces_a_status(counter):
    """Like clamp_ticks: a release counter that changed rides along with the next status that is due; a tick inside
    the 200 ms period publishes nothing for it."""
    rig, _ = held_rig(gen=2)
    for _ in range(20):  # tick until a status goes out: the next 200 ms are its period
        sent = len(rig.statuses())
        rig.clock.advance(TICK_MS)
        frame(rig, clutch=(0, 1), seq=(1, 0), gen=2)
        tick_at(rig)
        if len(rig.statuses()) > sent:
            break
    else:
        raise AssertionError("no periodic status")
    published = rig.statuses()[-1]
    sent = len(rig.statuses())
    rig.clock.advance(TICK_MS)
    if counter == "stale":
        frame(rig, clutch=(0, 1), seq=(1, 0), gen=1)  # an older generation: dropped and counted
    else:
        frame(rig, clutch=(0, 1), seq=(1, 0), gen="2")  # forward_gen malformed in an `on` session: dropped, counted
    assert len(rig.statuses()) == sent  # the frame touched no arm
    tick_at(rig)  # 40 ms into the period
    assert len(rig.statuses()) == sent, "a counter forced a status"
    assert status_counts(rig)[counter] == published["limits"][f"release_{counter}"] + 1


# -- 6. the law, on the writes ---------------------------------------------------------------------------------------


def _s42():
    rng = random.Random(42)
    return [(TICK_MS, 0.0)] + [(rng.choice([0, 1, 3, 8, 12, 20, 20, 25, 35, 45]), 0.0) for _ in range(14)]


def _s44():
    rng = random.Random(44)
    return [(TICK_MS, rng.randint(1, 19) if rng.random() < 0.35 else 0.0) for _ in range(15)]


def _from_rhythm(name):
    gaps, stall = RHYTHMS[name]
    return [(gap + (stall if i == 0 else 0), 0.0) for i, gap in enumerate(gaps)]


SCHEDULES = {
    "normal": _from_rhythm("normal"),
    "dense_after_a_stall": _from_rhythm("dense_after_a_stall"),
    "s42": _s42(),  # random intervals, a zero one among them (b = 0)
    "s44": _s44(),  # 20 ms ticks, a third of the writes 1-19 ms slow inside the backend
}


def _case_five_joints():
    rig = drive(on_rig(), [4, 1, 0.3, -2, 0.5], 3, lag=(0,))
    return rig, "rest"


def _case_target_reverses():
    """The fourth joint's last target turned back onto the command: it stops at once, the first decelerates."""
    rig = drive(on_rig(), [4, 0, 0, -2, 0], 2, lag=(0,))
    target = here(rig)
    target[13] += 1.0
    target[16] += 0.01
    frame(rig, target=target)
    rig.tick()
    return rig, "rest"


def _case_target():
    """The last target 0.02 rad ahead: the arm stops on it."""
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    target = here(rig)
    target[17] += 0.1
    frame(rig, target=target)
    rig.tick()
    return rig, "target"


def _case_joint_limit():
    pose = BASE.copy()
    pose[17] = JOINT_MAX_25[17] - 0.12
    rig = drive(on_rig(pose=pose), [0, 0, 0, 0, 4], 1)  # 0.042 rad short of the wrist's limit, its target beyond
    return rig, "limit"


def _case_workspace():
    pose = arm_pose(0.6, 0.0, 0.3)  # the left wrist crosses the box's back face at pitch 0.80
    rig = drive(on_rig(pose=pose), [4, 0, 0, 0, 0], 1, lag=(0,))
    return rig, "workspace"


def _case_catch_up():
    """The box held the left arm while its target ran ahead; now it catches up at 0.3 rad/s."""
    pose = arm_pose(0.7, 0.0, 0.3)
    rig = on_rig(pose=pose)
    out = here(rig)
    out[13] = 1.3
    for _ in range(20):
        frame(rig, target=out)
        rig.tick()
    assert rig.status["limits"]["workspace_refusals"]
    back = here(rig)
    back[13] -= 0.4
    for _ in range(3):
        frame(rig, target=back)
        rig.tick()
    step = rig.arm.log[-1].pose[13] - rig.arm.log[-2].pose[13]
    assert step == pytest.approx(-0.3 * 0.02, abs=1e-6)
    return rig, "rest"


def _case_bring_up():
    rig = drive(on_rig(max_delta_rad=0.02), [1, -0.5, 0.25, 0, 0.1], 3, lag=(0,))
    return rig, "rest"


CASES = {
    "five_joints": _case_five_joints, "target_reverses": _case_target_reverses, "target": _case_target,
    "joint_limit": _case_joint_limit, "workspace": _case_workspace, "catch_up": _case_catch_up,
    "bring_up": _case_bring_up,
}
# The latch's phase after the last write; at 0.3 rad/s the stop takes 7.5 ms, so it latches 4 ms before a tick.
PHASES = {"catch_up": 16.0}


def run_schedule(rig, schedule, *, phase_ms=7.0, frames=True, more=30):
    """Release the left arm ``phase_ms`` after the last write, then tick by ``schedule`` (gap from the last write's
    return, in-write delay), then every 20 ms until it is HELD. Returns T_L."""
    phase_ms = min(phase_ms, schedule[0][0] - 1)  # the latch comes before the first tick
    latch = release(rig, phase_ms=phase_ms)
    for i, (gap, delay) in enumerate([*schedule, *[(TICK_MS, 0.0)] * more]):
        if states(rig)[0] == "held" and i >= len(schedule):
            break
        if delay:
            rig.arm.delays_ms[len(rig.arm.log)] = delay
        rig.clock.advance(gap - (phase_ms if i == 0 else 0))
        if frames:
            target = here(rig)
            target[LEFT] += 0.5
            frame(rig, clutch=(0, 1), seq=(1, 0), target=target)
        tick_at(rig)
    return latch


def check_writes(rig, latch, *, arm=LEFT, stop=None):
    """G1–G4 (§4.3) on the backend's writes of one released arm, and its published stop against them."""
    log = rig.arm.log
    pre, post = log[:rig.latched_at], log[rig.latched_at:]
    stop = arms(rig)[0]["stop"] if stop is None else stop
    budget = min(pre[-1].decide_ns - pre[-2].return_ns, 20 * MS)
    v0 = (pre[-1].pose[arm] - pre[-2].pose[arm]) / (budget / 1e9)
    if pre[-1].return_ns < latch - rs.V0_MAX_AGE_NS:
        v0 = np.zeros(5)
    V = np.abs(v0).max()
    assert stop["latch_ns"] == latch and stop["v0_max"] == pytest.approx(V, abs=1e-3)
    held_ns = stop["held_ns"]
    assert held_ns is not None and stop["end"] is not None
    start = pre[-1].pose[arm]
    prev, prev_decide, prev_return, prev_plan = pre[-1].pose[arm], pre[-1].decide_ns, pre[-1].return_ns, np.abs(v0)
    moving = []
    for w in post:
        step = w.pose[arm] - prev
        s = 0.0 if V == 0 else max(0.0, 1 - A * (w.decide_ns - latch) / 1e9 / V)
        plan = s * np.abs(v0)
        if np.abs(step).max() > EPS:
            moving.append(w)
            assert w.decide_ns <= held_ns, "G2: no motion after HELD"
            assert w.decide_ns - prev_decide <= rs.GAP_NS, "G2: no motion after a gap"
            assert (w.decide_ns - latch) * A < V * 1e9, "G1: decided before T_L + V/A"
            assert np.all(step * np.sign(v0) >= -EPS), "only along v0"
            dt = (w.return_ns - prev_return) / 1e9
            assert np.all(np.abs(step) <= plan * dt + EPS), "G4: actual rate <= this step's plan"
            assert np.all(np.abs(step) <= prev_plan * dt + EPS), "G4: <= the last step's plan"
        assert np.all(plan <= prev_plan + 1e-12)
        prev, prev_decide, prev_return, prev_plan = w.pose[arm], w.decide_ns, w.return_ns, plan
    total = np.abs([w.pose[arm] for w in post][-1] - start) if post else np.zeros(5)
    assert np.all(total <= np.abs(v0) * V / (2 * A) + EPS), "G3"
    # the published stop is the write record
    in_stop = [w for w in post if w.decide_ns <= held_ns]
    assert stop["max_return_ms"] == pytest.approx(max(w.return_ns - w.decide_ns for w in in_stop) / 1e6)
    if moving:
        assert (stop["last_move_decide_ns"], stop["last_move_return_ns"]) == (moving[-1].decide_ns,
                                                                              moving[-1].return_ns)
    else:
        assert stop["last_move_decide_ns"] is None
    # §4.3 rule 5 (R28): the first zero write is the first one decided at or after HELD; a b = 0 write while still
    # STOPPING does not count.
    poses = [pre[-1].pose[arm], *[w.pose[arm] for w in post]]
    zero = [
        w for w, a, b in zip(post, poses, poses[1:])
        if w.decide_ns >= held_ns and np.abs(b - a).max() <= EPS
    ]
    assert stop["first_zero_return_ns"] == (zero[0].return_ns if zero else None)
    assert any(w.decide_ns == held_ns for w in post) or stop["end"] == "dropout"
    return v0, moving


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("case", CASES)
def test_stop_law_on_writes(case, schedule):
    rig, end = CASES[case]()
    latch = run_schedule(rig, SCHEDULES[schedule], phase_ms=PHASES.get(case, 7.0))
    assert states(rig)[0] == "held", arms(rig)
    v0, moving = check_writes(rig, latch)
    stop = arms(rig)[0]["stop"]
    if schedule == "normal":
        assert stop["end"] == end
        assert moving  # it did decelerate before it held
    elif schedule == "dense_after_a_stall":
        assert stop["end"] == "gap" and not moving  # the first decide 65 ms after the last: held where it is
    else:
        assert stop["end"] in {end, "rest", "gap"}
    if end == "target" and stop["end"] == "target":
        assert moving[-1].decide_ns == stop["held_ns"]  # the HELD write lands on the target (R25)
    if case == "five_joints":
        np.testing.assert_allclose(v0, [4, 1, 0.3, -2, 0.5], atol=1e-4)
    if case == "joint_limit":
        assert all(w.pose[17] <= JOINT_MAX_25[17] for w in rig.arm.log)
    if case in ("target_reverses", "five_joints"):
        post = [w for w in rig.arm.log if w.decide_ns >= latch]
        for joint in (1, 2, 3, 4) if case == "five_joints" else (3,):  # on their targets: they never move
            assert len({float(w.pose[13 + joint]) for w in post}) <= 1
    # HELD is not a freeze: the actions go on, the right arm still follows
    assert rig.status["state"] == "RUNNING" and rig.status["freeze"] is None


@pytest.mark.parametrize(("schedule", "moving_writes"), [("normal", 5), ("s44", 4)])
def test_five_joints_decelerate_together_with_one_shared_scale(schedule, moving_writes):
    """dorobot-review #406: all five left-arm targets lead (each joint chases a target 1 rad ahead at the step
    limit, ±4 rad/s), so after the release every joint moves under the law, not only one. One scale s for the arm
    keeps v0's direction: per moving write, each joint's displacement over its own latch velocity is the same time
    for all five (within 1e-8 s)."""
    rig = drive(on_rig(), [4, -4, 4, -4, 4], ticks=2, lag=range(5))
    latch = run_schedule(rig, SCHEDULES[schedule])
    v0, moving = check_writes(rig, latch)  # G1–G4 and the stop record, on the writes
    np.testing.assert_allclose(v0, [4, -4, 4, -4, 4], rtol=1e-5)
    assert arms(rig)[0]["stop"]["end"] == "rest"
    post = rig.arm.log[rig.latched_at - 1:]
    total = post[-1].pose[LEFT] - post[0].pose[LEFT]
    assert np.all(np.abs(total) > EPS), f"every joint moves after the latch: {total}"
    assert len(moving) == moving_writes
    for before, after in itertools.pairwise(post):
        step = after.pose[LEFT] - before.pose[LEFT]
        if np.abs(step).max() <= EPS:
            continue
        times = step / v0  # seconds at each joint's own latch velocity
        assert np.all(times > 0), f"every joint moves along its v0 in each moving write: {times}"
        assert times.max() - times.min() < 1e-8, f"one shared scale: {times}"


def test_last_move_can_be_decided_before_held():
    rig, _ = _case_target_reverses()
    latch = run_schedule(rig, SCHEDULES["normal"])
    check_writes(rig, latch)
    stop = arms(rig)[0]["stop"]
    assert stop["end"] == "rest" and stop["last_move_decide_ns"] < stop["held_ns"]


def test_catch_up_ends_with_hold():
    """§4.5: a held arm is no longer catching up. Held by a dropout (no guard step in between), then pressed again
    near where it holds, it follows at the ordinary step limit, not at 0.3 rad/s."""
    rig, _ = _case_catch_up()
    release(rig, phase_ms=5)
    rig.arm.connected = False
    tick_at(rig, 1)
    assert (states(rig)[0], arms(rig)[0]["stop"]["end"]) == ("held", "dropout")
    rig.arm.connected = True
    near = here(rig)
    near[13] -= 0.09
    rig.clock.advance(TICK_MS)
    frame(rig, clutch=(1, 1), seq=(1, 0), target=near)
    tick_at(rig)
    assert states(rig)[0] == "follow"
    assert rig.arm.log[-1].pose[13] - rig.arm.log[-2].pose[13] == pytest.approx(-0.08, abs=1e-6)


def test_other_arms_catch_up_goes_on_while_a_stop_steps_without_actions():
    """A tick without an action steps the stopping left arm through the guard; the right arm, catching up after
    the box held it, had no target in that step, so it still catches up at 0.3 rad/s afterwards."""
    pose = arm_pose(0.7, 0.0, 0.3)
    rig = on_rig(pose=pose)
    out = here(rig)
    out[18] = 1.3  # the right wrist out of the box behind the torso: held
    for _ in range(20):
        frame(rig, target=out)
        rig.tick()
    back = here(rig)
    back[18] -= 0.4
    back[17] += 1.0  # meanwhile the left wrist roll chases a far target at 4 rad/s
    for _ in range(2):
        frame(rig, target=back)
        rig.tick()
    assert rig.arm.log[-1].pose[18] - rig.arm.log[-2].pose[18] == pytest.approx(-0.006, abs=1e-6)
    release(rig, target=back)
    tick_at(rig, 13)  # the release frame is adopted: the left arm's first stop step
    tick_at(rig, TICK_MS)  # no action: the stop steps on alone
    assert states(rig)[0] == "stopping"
    rig.clock.advance(TICK_MS)
    frame(rig, clutch=(0, 1), seq=(1, 0), target=back)
    tick_at(rig)
    assert rig.arm.log[-1].pose[18] - rig.arm.log[-2].pose[18] == pytest.approx(-0.006, abs=1e-6)


@pytest.mark.parametrize("gap_ms", [10, 5])
def test_v0_is_the_last_step_over_its_budget(gap_ms):
    """Ticks 10 or 5 ms apart: each step spends only that much time, so v0 is still 4 rad/s, not 2 or 1."""
    rig = on_rig()
    for _ in range(3):
        target = here(rig)
        target[17] += 1.0
        frame(rig, target=target)
        tick_at(rig, gap_ms)
    assert rig.arm.log[-1].pose[17] - rig.arm.log[-2].pose[17] == pytest.approx(0.004 * gap_ms, abs=1e-6)
    release(rig, phase_ms=1)
    assert arms(rig)[0]["stop"]["v0_max"] == pytest.approx(4.0, rel=1e-4)


def test_stop_edges_on_writes():
    # V = 0: the last write before the latch did not move the arm: HELD at the first tick, nothing moves
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    frame(rig, target=here(rig))
    rig.tick()  # a write that holds
    latch = release(rig)
    index = len(rig.arm.log)
    released_ticks(rig, 1)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["held_ns"], stop["v0_max"]) == ("held", "v0", latch + 20 * MS, 0.0)
    assert_left_at(writes_after(rig, index - 1), here(rig)[LEFT])
    # v0 is 0 when the last write returned more than 40 ms before the latch (no tick for 41 ms)
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    latch = release(rig, phase_ms=41)
    index = len(rig.arm.log)
    released_ticks(rig, 1, gap_ms=1)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["v0_max"]) == ("held", "v0", 0.0)
    assert_left_at(writes_after(rig, index - 1), here(rig)[LEFT])
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig, phase_ms=40)  # exactly 40 ms: still the last step's v0
    assert arms(rig)[0]["stop"]["v0_max"] == pytest.approx(4.0, rel=1e-5)
    # b = 0: two ticks read the same clock: the second step is zero and the arm is still STOPPING
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    latch = release(rig)
    released_ticks(rig, 1, gap_ms=13)
    tick_at(rig, 0)
    assert states(rig)[0] == "stopping"
    np.testing.assert_array_equal(rig.arm.log[-1].pose, rig.arm.log[-2].pose)
    assert arms(rig)[0]["stop"]["first_zero_return_ns"] is None  # §4.3 rule 5 (R28): not the stop's zero write
    released_ticks(rig, 8)
    stop = arms(rig)[0]["stop"]
    held_write = next(w for w in rig.arm.log if w.decide_ns == stop["held_ns"])
    assert stop["first_zero_return_ns"] == held_write.return_ns  # the HELD write is the first zero write
    check_writes(rig, latch)
    # the clock went back: HELD at once, where it is
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    latch = release(rig)
    released_ticks(rig, 1, gap_ms=13)
    index = len(rig.arm.log)
    rig.clock.advance(-5)
    tick_at(rig)
    assert (states(rig)[0], arms(rig)[0]["stop"]["end"]) == ("held", "clock")
    assert_left_at(writes_after(rig, index - 1), here(rig)[LEFT])
    # the telemetry dropped: HELD at once, at the last write
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    latch = release(rig)
    released_ticks(rig, 1, gap_ms=13)
    index = len(rig.arm.log)
    rig.arm.connected = False
    tick_at(rig, TICK_MS)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["held_ns"]) == ("held", "dropout", rig.clock())
    assert_left_at(writes_after(rig, index - 1), here(rig)[LEFT])


# -- 7. slow writes (#392) ------------------------------------------------------------------------------------------


def _slow_write(delays):
    """m5's sample: latched at the last write's return, ticks on the 20 ms grid from there, each one as soon as
    the thread is free; ``delays`` maps a tick after the latch (1 = the first) to its write's delay."""
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 3)
    latch = release(rig, phase_ms=0)
    for k in range(1, 9):
        if states(rig)[0] == "held":
            break
        if k in delays:
            rig.arm.delays_ms[len(rig.arm.log)] = delays[k]
        rig.clock.t = max(latch + k * TICK_MS * MS, rig.clock())
        tick_at(rig)
    assert states(rig)[0] == "held"
    stop = arms(rig)[0]["stop"]
    return rig, latch, stop


def _relative(stop, latch):
    return {
        name: None if stop[f"{name}_ns"] is None else (stop[f"{name}_ns"] - latch) / MS
        for name in ("last_move_decide", "last_move_return", "held", "first_zero_return")
    } | {"end": stop["end"], "max_return_ms": stop["max_return_ms"]}


def test_slow_write_100ms_after_decide():
    rig, latch, stop = _slow_write({1: 100})
    first = rig.arm.log[rig.latched_at:]
    assert first[0].decide_ns == latch + 20 * MS and first[0].return_ns == latch + 120 * MS
    pre = rig.arm.log[rig.latched_at - 1]
    assert first[0].pose[17] - pre.pose[17] == pytest.approx(0.8 * 4.0 * 0.020, abs=1e-6)  # 0.064 rad, s = 0.8
    assert first[1].decide_ns == latch + 120 * MS
    np.testing.assert_array_equal(first[1].pose, first[0].pose)  # it writes where it stopped
    assert _relative(stop, latch) == {
        "last_move_decide": 20, "last_move_return": 120, "held": 120, "first_zero_return": 120, "end": "gap",
        "max_return_ms": 100,
    }
    check_writes(rig, latch)


@pytest.mark.parametrize(("delays", "want"), [
    ({1: 101}, {"last_move_decide": 20, "last_move_return": 121, "held": 121, "first_zero_return": 121,
                "end": "gap", "max_return_ms": 101}),
    # 45 ms does not cross 60 ms, so it decelerates on. From the law, with v0 = 4 rad/s, A = 40 rad/s², so
    # V/A = 100 ms; s = 1 - A·(T_d - T_L)/V, b = min(T_d - max(T_r', T_L), 20 ms), times relative to T_L:
    #   tick 1: T_d 20, s 0.8, b 20, step 0.064 rad; the write returns at 20 + 45 = 65.
    #   ticks 2, 3: grid slots 40 and 60 are past, so both decide at 65: b = 65 - 65 = 0, no step, still STOPPING
    #     (rule 5: not the first zero write). Decide gaps 45 and 0 ms, both <= 60: no `gap`.
    #   tick 4: T_d 80, s 0.2, b = 80 - 65 = 15, step 0.2·4·0.015 = 0.012 rad: the last move, returned at 80.
    #   tick 5: T_d 100 = T_L + V/A, s = 0: `rest`, HELD at 100, and that HELD write is the first zero write.
    #   max_return: tick 1's 45 ms.
    ({1: 45}, {"last_move_decide": 80, "last_move_return": 80, "held": 100, "first_zero_return": 100,
               "end": "rest", "max_return_ms": 45}),
    # the last moving step is the slow one: decided before T_L + 100 ms, back after it
    ({4: 30}, {"last_move_decide": 80, "last_move_return": 110, "held": 110, "first_zero_return": 110,
               "end": "rest", "max_return_ms": 30}),
], ids=["101ms", "45ms", "on_the_last_step"])
def test_slow_write_variants(delays, want):
    rig, latch, stop = _slow_write(delays)
    assert _relative(stop, latch) == want
    check_writes(rig, latch)


# -- 8. interactions ----------------------------------------------------------------------------------------------


def test_hold_is_not_freeze():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    epoch = rig.status["epoch"]
    release(rig)
    released_ticks(rig, 8)
    status = rig.status
    assert states(rig)[0] == "held"
    assert (status["state"], status["freeze"], status["epoch"], status["latch_id"]) == ("RUNNING", None, epoch, None)
    weights = [w.weight for w in rig.arm.log[-8:]]
    assert weights == sorted(weights)  # ordinary writes: the ramp-in goes on, no frozen weight


def test_estop_during_stopping():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    epoch = rig.status["epoch"]
    release(rig)
    released_ticks(rig, 1, gap_ms=13)
    assert states(rig)[0] == "stopping"
    rig.send("estop", {"id": "e-1", "reason": "op"})
    status = rig.statuses()[-1]
    assert (status["state"], status["freeze"], status["epoch"]) == ("ESTOPPED", "confirmed", epoch + 1)
    assert status["arms"][0]["stop"]["end"] == "dropped" and status["release_mode"] is None
    index = len(rig.arm.log)
    released_ticks(rig, 10)
    frozen = rig.arm.log[index - 1].pose
    for pose in writes_after(rig, index):
        np.testing.assert_array_equal(pose, frozen)
    assert rig.status["epoch"] == epoch + 1


@pytest.mark.parametrize("how", ["revoke", "claim"])
def test_revoke_or_claim_holds_at_current_command(how):
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig)
    released_ticks(rig, 1, gap_ms=13)
    assert states(rig)[0] == "stopping"
    if how == "revoke":
        rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    else:
        rig.send("claim", {"id": "c-1"})
    assert rig.statuses()[-1]["arms"][0]["stop"]["end"] == "dropped"
    index = len(rig.arm.log)
    current = here(rig)
    released_ticks(rig, 10)
    for pose in writes_after(rig, index):
        np.testing.assert_array_equal(pose, current)


def test_handback_during_held_completes():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    for _ in range(25):  # the ramp-in finishes
        frame(rig)
        rig.tick()
    release(rig)
    released_ticks(rig, 8)
    assert states(rig)[0] == "held"
    rig.send("mode", request(rig, None, id="hb-1"))
    index = len(rig.arm.log)
    rig.tick(40)
    log = rig.arm.log[index - 1:]
    assert rig.status["mode"] is None and log[-1].weight == 0.0
    for before, after in itertools.pairwise(log):
        assert abs(after.weight - before.weight) / ((after.return_ns - before.return_ns) / 1e9) <= 2.0 + 1e-9


def test_actions_end_after_release_frame_stop_finishes_in_ticks():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    latch = release(rig)
    released_ticks(rig, 10, frames=False)
    stop = arms(rig)[0]["stop"]
    assert states(rig)[0] == "held" and stop["end"] == "rest"
    _, moving = check_writes(rig, latch)
    assert len(moving) >= 3  # it decelerated tick by tick, with no action at all


def test_gripper_keeps_going_to_last_command():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig)
    index = len(rig.arm.log)
    for _ in range(15):
        rig.clock.advance(TICK_MS)
        target = here(rig)
        target[[23, 24]] = 1.0  # the grippers' last command, closed
        frame(rig, clutch=(0, 1), seq=(1, 0), target=target)
        tick_at(rig)
    assert states(rig)[0] == "held"
    log = rig.arm.log[index - 1:]
    for before, after in itertools.pairwise(log):
        assert np.abs(after.pose[[23, 24]] - before.pose[[23, 24]]).max() <= 0.18
    assert log[-1].pose[23] == pytest.approx(1.0) and log[-1].pose[24] == pytest.approx(1.0)


# -- R5: a stop dropped with its grant is published --------------------------------------------------------------


@pytest.mark.parametrize("order", ["drop_then_publish", "drop_and_regrant"])
def test_dropped_stop_is_published_once(order):
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig)
    released_ticks(rig, 1, gap_ms=13)
    assert states(rig)[0] == "stopping"
    sent = len(rig.statuses())
    if order == "drop_then_publish":
        rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
        new = rig.statuses()[sent:]
        assert [s["arms"][0]["stop"]["end"] for s in new] == ["dropped"]
        assert new[0]["grant_id"] is None and new[0]["release_mode"] is None
        rig.tick(11)  # 220 ms: the next status
        assert rig.statuses()[-1]["arms"] is None
    else:
        rig.grant("g-2")  # the re-grant drops the old session in the same event
        new = rig.statuses()[sent:]
        assert len(new) == 2
        assert new[0]["arms"][0]["stop"]["end"] == "dropped" and new[0]["grant_id"] is None
        assert new[1]["grant_id"] == "g-2" and [a["state"] for a in new[1]["arms"]] == ["init", "init"]


# -- Review Focus 2 and 3 --------------------------------------------------------------------------------------------


def test_estop_during_stopping_then_regrant_starts_init_without_jump():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    release(rig)
    released_ticks(rig, 1, gap_ms=13)
    rig.send("estop", {"id": "e-1", "reason": "op"})
    assert rig.statuses()[-1]["arms"][0]["stop"]["end"] == "dropped"
    rig.send("release", {"id": "r-1", "estop_id": "e-1", "latch_id": rig.status["latch_id"]})
    rig.tick(3)
    rig.grant("g-2")
    assert states(rig) == ["init", "init"] and rig.statuses()[-1]["arms"][0]["stop"] is None
    index = len(rig.arm.log)
    far = here(rig)
    far[LEFT] += 0.5
    far[RIGHT] -= 0.5
    for _ in range(10):
        frame(rig, clutch=(1, 1), seq=(0, 0), gen=1, target=far)
        rig.tick()
    log = rig.arm.log[index - 1:]
    assert len(log) == 11
    for before, after in itertools.pairwise(log):
        assert np.abs(after.pose[13:23] - before.pose[13:23]).max() <= 0.08 + EPS


def _first_frame_released_before_any_tick(rig, at_grant):
    """The new grant's first frame carries a larger release_seq for the left arm (Review Focus 3) and arrives before
    any tick: the INIT arm latches with the v0 of the writes before the grant, if those were kept. Then 8 ticks."""
    index = len(rig.arm.log)
    frame(rig, clutch=(0, 1), seq=(1, 0), gen=1)
    assert states(rig)[0] == "stopping"
    assert arms(rig)[0]["stop"]["v0_max"] == 0.0  # no step of the previous grant
    for _ in range(8):
        rig.clock.advance(TICK_MS)
        frame(rig, clutch=(0, 1), seq=(1, 0), gen=1)
        tick_at(rig)
    assert states(rig)[0] == "held" and arms(rig)[0]["stop"]["end"] == "v0"
    assert_left_at(writes_after(rig, index), at_grant[LEFT])


def test_regrant_while_following_starts_without_the_previous_grants_v0():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    at_grant = here(rig)
    rig.clock.advance(5)
    rig.grant("g-2")  # within 40 ms of the last moving write, no tick in between
    _first_frame_released_before_any_tick(rig, at_grant)


def test_revoke_then_grant_starts_without_the_previous_grants_v0():
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    at_grant = here(rig)
    rig.clock.advance(3)
    rig.send("revoke", {"id": "rv-1", "grant_id": "g-1"})
    rig.grant("g-2")
    _first_frame_released_before_any_tick(rig, at_grant)


def test_estop_then_grant_starts_without_the_freeze_writes_step():
    """The freeze write steps from the last command to the pose measured at the stop (here 0.05 rad behind it):
    that is no commanded motion, and no later latch takes a v0 from it."""
    rig = drive(on_rig(), [0, 0, 0, 0, 4], 2)
    rig.arm.pose[17] -= 0.05  # the measured wrist lags the command
    frozen = rig.arm.pose.copy()
    rig.clock.advance(3)
    rig.send("estop", {"id": "e-1", "reason": "op"})
    np.testing.assert_array_equal(rig.arm.log[-1].pose[LEFT], frozen[LEFT].astype(float))  # the freeze write
    rig.send("release", {"id": "r-1", "estop_id": "e-1", "latch_id": rig.status["latch_id"]})
    rig.grant("g-2")
    _first_frame_released_before_any_tick(rig, frozen)


def test_first_frame_with_nonzero_seq_stops_init_arm_without_motion():
    rig = granted()
    granted_at = rig.arm.pose.copy()
    target = here(rig)
    target[22] += 1.0
    for _ in range(4):
        frame(rig, clutch=(0, 1), seq=(2, 0), target=target)
        rig.tick()
        if len(rig.arm.log) == 2:
            assert states(rig)[0] == "held"
    assert rig.status["release_mode"] == "on" and states(rig) == ["held", "follow"]
    assert arms(rig)[0]["stop"]["end"] == "v0"
    for pose in writes_after(rig, 0):
        np.testing.assert_array_equal(pose[LEFT], granted_at[LEFT])
    assert rig.arm.log[-1].pose[22] > rig.arm.log[0].pose[22] + 0.2  # the right arm follows as usual


# -- the guard's per-arm results (R3) -------------------------------------------------------------------------------


def test_guard_reports_the_held_arm_and_keeps_an_untargeted_arms_catch_up():
    guard = SafetyGuard(writes_reported=True)
    pose = arm_pose(0.76, 0.0, 0.3)  # the left wrist 1 cm in front of the back face
    guard.wrote(pose, 0)
    out = pose.copy()
    out[13] = 1.3
    result = guard.filter_command(out, pose, tracking_state="OK", now_ns=20 * MS, frame_ts_ns=20 * MS)
    assert result.held_arms == ("left",) and result.reason == "workspace:left"
    guard.wrote(result.command_25, 20 * MS)
    # the left arm catches up; a call where only the right arm has a target leaves the left one catching up
    back = result.command_25.copy()
    back[13] -= 0.4
    same = result.command_25.copy()
    same[21] -= 0.01
    result = guard.filter_command(same, same, tracking_state="OK", now_ns=40 * MS, frame_ts_ns=40 * MS,
                                  untargeted_arms=[0])
    guard.wrote(result.command_25, 40 * MS)
    result = guard.filter_command(back, back, tracking_state="OK", now_ns=60 * MS, frame_ts_ns=60 * MS)
    assert result.command_25[13] - same[13] == pytest.approx(-0.3 * 0.02, abs=1e-6)  # still at 0.3 rad/s
    guard.wrote(result.command_25, 60 * MS)
    guard.clear_catch_up(0)
    result = guard.filter_command(back, back, tracking_state="OK", now_ns=80 * MS, frame_ts_ns=80 * MS)
    assert result.command_25[13] - same[13] == pytest.approx(-0.006 - 0.08, abs=1e-6)  # the ordinary step


def test_status_json_round_trips():
    rig, _ = held_rig()
    status = rig.status
    assert json.loads(json.dumps(status)) == status
