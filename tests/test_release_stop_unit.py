"""The pure release-stop logic (design stop-on-release r4 + r4.1 + r4.2, §4.1–§4.3), without the node.

The numbers come from the design's model scripts: ``m7.py`` (the first-frame table), ``m6.py`` (the two phases and
``enter_stopping``) and ``m5.py`` (the stop law judged by decide times).
"""

import itertools
import random

import numpy as np
import pytest

from unitree_g1_node import release_stop as rs
from unitree_g1_node.release_stop import (
    ArmRelease,
    ReleaseSession,
    StopLaw,
    StopRecord,
    decide_session,
    frame_classes,
)

SWITCH_AT_IMPORT = rs.RELEASE_STOP_ADVERTISED
MS = 1_000_000
S, B = "grant-S", "boot-B"
LEFT, RIGHT = slice(13, 18), slice(18, 23)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    """The switch is on for every test here; the disabled test turns it off again itself."""
    monkeypatch.setattr(rs, "RELEASE_STOP_ADVERTISED", True)


def md(clutch=(1, 1), seq=(0, 0), gen=0):
    """A frame's release keys as dora 1.1 delivers them: ``ListInt`` as a list, ``Integer`` as an int."""
    out = {}
    if clutch is not None:
        out["clutch"] = list(clutch)
    if seq is not None:
        out["release_seq"] = list(seq)
    if gen is not None:
        out["forward_gen"] = gen
    return out


def v0_of(value=0.0):
    return lambda arm: np.full(5, value)


def stream(left=0.0, right=0.0):
    """A 25-value action stream with each arm's five joints at one value."""
    out = np.zeros(25)
    out[LEFT], out[RIGHT] = left, right
    return out


def snapshot(arm):
    return (
        arm.state, arm.key, arm.refused,
        None if arm.held is None else arm.held.tolist(),
        arm.stop, arm.law,
    )


def following(gen=0, t_ns=0, session=None):
    """An `on` session whose two arms follow at 0 from (gen, 0)."""
    session = session or ReleaseSession(S, B)
    assert session.on_frame(md(gen=gen), t_ns, v0_of())
    session.on_adopted((1, 1), ((gen, 0), (gen, 0)), stream())
    assert [arm.state for arm in session.arms] == ["follow", "follow"]
    return session


def held_left(gen=0, seq=1, at=0.0):
    """m6 ``held_arm``: FOLLOW at ``at``, a release frame latches the left arm, its stop ends at rest."""
    session = following(gen)
    assert session.on_frame(md(clutch=(0, 1), seq=(seq, 0), gen=gen), 10 * MS, v0_of(4.0))
    left = session.arms[0]
    assert left.state == "stopping"
    left.hold(np.full(5, at), "rest", 110 * MS)
    assert left.state == "held"
    return session


# --- constants --------------------------------------------------------------------------------------------------


def test_constants_match_the_global_constraints():
    assert rs.DECEL_RAD_S2 == 40.0
    assert rs.GAP_NS == 60_000_000
    assert rs.REENGAGE_RAD == 0.1
    assert rs.V0_MAX_AGE_NS == 40_000_000
    assert rs.BUDGET_CAP_NS == 20_000_000
    assert rs.CAPABILITY == {"version": 1, "decel_rad_s2": 40.0, "gap_ms": 60, "reengage_rad": 0.1}


def test_switch_is_off_by_default():
    assert SWITCH_AT_IMPORT is False  # ruling P12: Task 2's second commit turns it on


# --- §4.1 the first-frame table (m7.py) -------------------------------------------------------------------------

ABSENT = object()
VAL = {"clutch": ([1, 0], [1, 2]), "release_seq": ([0, 3], [-1, 0]), "forward_gen": (2, "2")}
TABLE = {
    ("X2", "GP"): ("on", None),
    ("X2", "GA"): ("legacy", "no_forward_gen"),
    ("X0", "GP"): ("legacy", "no_clutch_keys"),
    ("X0", "GA"): ("legacy", "no_clutch_keys"),
    ("X1", "GP"): ("drop", "partial_clutch_keys"),
    ("X1", "GA"): ("drop", "partial_clutch_keys"),
    ("XM", "GP"): ("drop", "malformed"),
    ("XM", "GA"): ("drop", "malformed"),
    ("XM", "GM"): ("drop", "malformed"),
    ("X2", "GM"): ("drop", "malformed"),
    ("X0", "GM"): ("drop", "malformed"),
    ("X1", "GM"): ("drop", "malformed"),
}
COMBOS_PER_CLASS = {
    ("X0", "GA"): 1, ("X0", "GM"): 1, ("X0", "GP"): 1, ("X1", "GA"): 2, ("X1", "GM"): 2, ("X1", "GP"): 2,
    ("X2", "GA"): 1, ("X2", "GM"): 1, ("X2", "GP"): 1, ("XM", "GA"): 5, ("XM", "GM"): 5, ("XM", "GP"): 5,
}
MALFORMED = {
    "clutch length 3": ({"clutch": [1, 0, 0], "release_seq": [0, 0], "forward_gen": 1}, ("XM", "GP")),
    "clutch value 2": ({"clutch": [1, 2], "release_seq": [0, 0], "forward_gen": 1}, ("XM", "GP")),
    "clutch bool": ({"clutch": [True, False], "release_seq": [0, 0], "forward_gen": 1}, ("XM", "GP")),
    "release_seq -1": ({"clutch": [0, 0], "release_seq": [-1, 0], "forward_gen": 1}, ("XM", "GP")),
    "release_seq 2**63": ({"clutch": [0, 0], "release_seq": [0, 2**63], "forward_gen": 1}, ("XM", "GP")),
    "forward_gen -1": ({"clutch": [0, 0], "release_seq": [0, 0], "forward_gen": -1}, ("X2", "GM")),
    "forward_gen 1.0": ({"clutch": [0, 0], "release_seq": [0, 0], "forward_gen": 1.0}, ("X2", "GM")),
    "forward_gen 2**63": ({"clutch": [0, 0], "release_seq": [0, 0], "forward_gen": 2**63}, ("X2", "GM")),
}


def test_metadata_lists_may_arrive_as_tuples():
    """dora gives ``ListInt`` as a list; a tuple is the same value (R25). Strings, bytes and bools never are."""
    assert frame_classes({"clutch": (1, 0), "release_seq": (0, 3), "forward_gen": 2}) == ("X2", "GP")
    assert frame_classes({"clutch": [1, 0], "release_seq": (0, 3), "forward_gen": 2}) == ("X2", "GP")
    for clutch in ("10", b"\x01\x00", (True, False), (1, 0, 0), (1,), (1, 2)):
        assert frame_classes({"clutch": clutch, "release_seq": (0, 0), "forward_gen": 2})[0] == "XM", clutch
    for seq in ("00", (0, -1), (0, 2**63), (0.0, 1)):
        assert frame_classes({"clutch": (0, 0), "release_seq": seq, "forward_gen": 2})[0] == "XM", seq
    session = ReleaseSession(S, B)
    assert session.on_frame({"clutch": (1, 1), "release_seq": (0, 0), "forward_gen": 0}, 0, v0_of())
    assert session.mode == "on"
    assert session.on_frame({"clutch": (0, 1), "release_seq": (1, 0), "forward_gen": 0}, MS, v0_of(4.0))
    assert session.arms[0].state == "stopping"


def test_session_table_is_exclusive_and_exhaustive():
    seen = {}
    for states in itertools.product(("absent", "valid", "malformed"), repeat=3):
        metadata = {"grant_id": "g", "tracking_state": "OK"}  # other keys never matter
        for key, state in zip(("clutch", "release_seq", "forward_gen"), states):
            if state != "absent":
                metadata[key] = VAL[key][0 if state == "valid" else 1]
        cls = frame_classes(metadata)
        seen.setdefault(cls, []).append(states)
        assert decide_session(metadata) == TABLE[cls], (states, cls)
        session = ReleaseSession(S, B)
        before = [snapshot(arm) for arm in session.arms]
        used = session.on_frame(metadata, 0, v0_of())
        outcome, reason = TABLE[cls]
        assert used == (outcome != "drop")
        assert session.mode == ("pending" if outcome == "drop" else outcome)
        assert session.reason == reason
        assert session.malformed == (1 if outcome == "drop" else 0)
        if outcome != "on":
            assert [snapshot(arm) for arm in session.arms] == before
    assert {cls: len(v) for cls, v in seen.items()} == COMBOS_PER_CLASS
    assert sum(len(v) for v in seen.values()) == 27
    for name, (metadata, cls) in MALFORMED.items():
        assert frame_classes(metadata) == cls, name
        assert decide_session(metadata) == ("drop", "malformed"), name
    chains = [
        ({"clutch": [1, 0], "release_seq": [0, 0], "forward_gen": 0}, ("on", None)),
        ({"forward_gen": 0}, ("legacy", "no_clutch_keys")),
        ({"clutch": [1, 0], "release_seq": [0, 0]}, ("legacy", "no_forward_gen")),
        ({}, ("legacy", "no_clutch_keys")),
    ]
    for metadata, result in chains:
        assert decide_session(metadata) == result


def test_a_dropped_first_frame_keeps_the_session_pending_until_a_valid_one():
    session = ReleaseSession(S, B)
    assert not session.on_frame({"clutch": [1, 0], "forward_gen": 0}, 0, v0_of())
    assert (session.mode, session.reason, session.malformed) == ("pending", "partial_clutch_keys", 1)
    assert not session.on_frame(md(gen=-1), 0, v0_of())
    assert (session.mode, session.reason, session.malformed) == ("pending", "malformed", 2)
    assert session.on_frame(md(gen=4), 0, v0_of())
    assert (session.mode, session.reason, session.gen_max) == ("on", None, 4)
    assert [arm.key for arm in session.arms] == [(4, 0), (4, 0)]


def test_disabled_session_is_always_legacy(monkeypatch):
    monkeypatch.setattr(rs, "RELEASE_STOP_ADVERTISED", False)
    session = ReleaseSession(S, B)
    before = [snapshot(arm) for arm in session.arms]
    assert session.on_frame(md(clutch=(0, 1), seq=(2, 0), gen=3), 0, v0_of(4.0))
    assert session.mode == "legacy"
    assert session.on_frame(md(clutch=(0, 0), seq=(5, 5), gen=9), MS, v0_of(4.0))
    session.on_adopted((1, 1), ((9, 5), (9, 5)), stream(0.3, 0.3))
    assert [snapshot(arm) for arm in session.arms] == before
    assert (session.gen_max, session.malformed, session.stale, session.stops, session.refusals) == (None, 0, 0, 0, 0)


def test_on_never_downgrades_and_legacy_never_upgrades():
    on = following(gen=2)
    others = [
        {"forward_gen": 2},  # X0 + GP
        {"clutch": [0, 0], "release_seq": [1, 1]},  # X2 + GA
        {"clutch": [0, 0], "forward_gen": 2},  # X1
        {"clutch": [0, 0], "release_seq": [1, 1], "forward_gen": "2"},  # X2 + GM
        {"clutch": [0, 0, 0], "release_seq": [1, 1], "forward_gen": 2},  # XM
        {},
    ]
    before = [snapshot(arm) for arm in on.arms]
    for i, metadata in enumerate(others, start=1):
        assert not on.on_frame(metadata, i * MS, v0_of(4.0))
        assert (on.mode, on.malformed) == ("on", i)
    assert [snapshot(arm) for arm in on.arms] == before
    # a smaller release_seq in the same generation (xr restarted) is malformed too, and touches nothing
    assert on.on_frame(md(clutch=(0, 1), seq=(3, 0), gen=2), 20 * MS, v0_of(4.0))
    before = [snapshot(arm) for arm in on.arms]
    assert not on.on_frame(md(clutch=(1, 1), seq=(1, 0), gen=2), 30 * MS, v0_of(4.0))
    assert on.malformed == len(others) + 1
    assert [snapshot(arm) for arm in on.arms] == before

    legacy = ReleaseSession(S, B)
    assert legacy.on_frame({"forward_gen": 0}, 0, v0_of())
    assert (legacy.mode, legacy.reason) == ("legacy", "no_clutch_keys")
    before = [snapshot(arm) for arm in legacy.arms]
    for i, metadata in enumerate([md(gen=0), md(clutch=(0, 0), seq=(4, 4), gen=7), {"clutch": [9]}]):
        assert legacy.on_frame(metadata, i * MS, v0_of(4.0))
        assert (legacy.mode, legacy.reason) == ("legacy", "no_clutch_keys")
    legacy.on_adopted((1, 1), ((7, 4), (7, 4)), stream(0.5, 0.5))
    assert [snapshot(arm) for arm in legacy.arms] == before
    assert (legacy.malformed, legacy.stale, legacy.stops, legacy.gen_max) == (0, 0, 0, None)


# --- §4.2 the two phases (m6.py) --------------------------------------------------------------------------------


def _session_in(state):
    """An `on` session at gen 1 whose left arm is in ``state``; the right arm follows."""
    if state == "init":
        session = ReleaseSession(S, B)
        assert session.on_frame(md(clutch=(0, 1), gen=1), 0, v0_of())
        session.on_adopted((0, 1), ((1, 0), (1, 0)), stream())
    elif state == "follow":
        session = following(gen=1)
    else:
        session = held_left(gen=1, seq=1)
        if state == "refused":
            session.on_adopted((1, 1), ((1, 1), (1, 0)), stream(0.5, 0.0))
            assert session.refusals == 1
    assert session.arms[0].state == state
    return session


@pytest.mark.parametrize("start", ["follow", "init", "held", "refused"])
def test_phase_one_only_stops(start):
    rng = random.Random(f"phase-one-{start}")
    for _ in range(300):
        session = _session_in(start)
        refusals = session.refusals
        for _ in range(rng.randint(1, 6)):
            gen = rng.choice([0, 1, 1, 1, 2, 3])
            metadata = md(
                clutch=(rng.randint(0, 1), rng.randint(0, 1)),
                seq=(rng.choice([0, 0, 1, 1, 2, 5]), rng.choice([0, 1, 3])),
                gen=gen,
            )
            if rng.random() < 0.1:
                metadata.pop(rng.choice(sorted(metadata)))
            session.on_frame(metadata, rng.randint(0, 10_000) * MS, v0_of(rng.uniform(-4, 4)))
            assert session.arms[0].state in {start, "stopping", "held"}
            assert session.refusals == refusals
            assert session.arms[1].state in {"follow", "stopping", "held"}


class Adopter:
    """042e450's adoption of a frame into ``_pending`` (tracking OK, newer capture, age <= 100 ms) and the tick's
    own age check, as in m6.py. Phase one runs on every frame; phase two only on the frame this tick adopted."""

    AGE_NS = 100 * MS

    def __init__(self, session):
        self.session, self.pending, self.last_capture = session, None, -1

    def frame(self, t_ms, capture_ms, ok, gen, clutch, seq, left):
        t, capture = t_ms * MS, capture_ms * MS
        metadata = md(clutch=clutch, seq=seq, gen=gen)
        if not self.session.on_frame(metadata, t, v0_of()):
            return
        if ok and capture > self.last_capture and t - capture <= self.AGE_NS:
            keys = tuple((gen, s) for s in seq)
            self.pending, self.last_capture = (capture, clutch, keys, stream(left, 0.0)), capture

    def tick(self, t_ms):
        pending, self.pending = self.pending, None
        if pending is not None and t_ms * MS - pending[0] <= self.AGE_NS:
            self.session.on_adopted(pending[1], pending[2], pending[3])


def test_stale_near_then_fresh_far_refuses_only_on_fresh():
    session = held_left(gen=0, seq=1, at=0.0)
    rig = Adopter(session)
    left = session.arms[0]
    rig.frame(200, 60, True, 0, (1, 1), (1, 0), 0.05)  # same key, near, but 140 ms old: not adopted
    rig.tick(220)
    assert left.state == "held" and session.refusals == 0
    rig.frame(230, 230, True, 0, (1, 1), (1, 0), 0.5)  # fresh and far
    rig.tick(240)
    assert left.state == "refused" and left.refused == (0, 1) and session.refusals == 1
    assert left.held.tolist() == [0.0] * 5


def test_stale_far_then_fresh_near_follows():
    session = held_left(gen=0, seq=1, at=0.0)
    rig = Adopter(session)
    left = session.arms[0]
    rig.frame(200, 60, True, 0, (1, 1), (1, 0), 0.5)  # stale far: must not refuse
    rig.tick(220)
    assert left.state == "held" and session.refusals == 0
    rig.frame(230, 230, True, 0, (1, 1), (1, 0), 0.05)  # fresh near
    rig.tick(240)
    assert left.state == "follow" and session.refusals == 0


def test_out_of_order_near_frame_and_tracking_not_ok_keep_the_far_or_held_result():
    session = held_left(gen=0, seq=1)
    rig = Adopter(session)
    rig.frame(200, 200, True, 0, (1, 1), (1, 0), 0.5)
    rig.frame(205, 150, True, 0, (1, 1), (1, 0), 0.05)  # older capture: not adopted
    rig.tick(220)
    assert session.arms[0].state == "refused"
    session = held_left(gen=0, seq=1)
    rig = Adopter(session)
    rig.frame(200, 200, False, 0, (1, 1), (1, 0), 0.05)  # tracking not OK
    rig.tick(220)
    assert session.arms[0].state == "held"


def test_reengage_needs_held_clutch_equal_key_and_every_joint_within_0_1():
    session = held_left(gen=0, seq=1, at=0.2)
    left = session.arms[0]
    session.on_adopted((0, 1), ((0, 1), (0, 0)), stream(0.2, 0.0))  # not engaged
    assert left.state == "held"
    session.on_adopted((1, 1), ((0, 0), (0, 0)), stream(0.2, 0.0))  # smaller key: unusable
    assert left.state == "held"
    target = stream(0.2, 0.0)
    target[LEFT] = [0.3, 0.1, 0.2, 0.2, 0.2]  # 0.1 off on two joints: still within
    session.on_adopted((1, 1), ((0, 1), (0, 0)), target)
    assert left.state == "follow" and left.held is None
    # one joint just over 0.1 is a refusal
    session = held_left(gen=0, seq=1, at=0.2)
    target = stream(0.2, 0.0)
    target[13 + 4] = 0.2 + 0.1 + 1e-9
    session.on_adopted((1, 1), ((0, 1), (0, 0)), target)
    assert session.arms[0].state == "refused" and session.refusals == 1
    # INIT: engaged, key equal -> FOLLOW; key smaller -> stays INIT
    init = ReleaseSession(S, B)
    assert init.on_frame(md(clutch=(0, 0), seq=(0, 0), gen=5), 0, v0_of())
    init.on_adopted((1, 1), ((4, 9), (5, 0)), stream())
    assert [arm.state for arm in init.arms] == ["init", "follow"]
    # STOPPING: an engaged frame waits for HELD
    session = following()
    assert session.on_frame(md(clutch=(0, 1), seq=(1, 0)), 0, v0_of(1.0))
    session.on_adopted((1, 1), ((0, 1), (0, 0)), stream())
    assert session.arms[0].state == "stopping"


def test_enter_stopping_is_the_only_entry(monkeypatch):
    session = following(gen=0, t_ns=0)
    left = session.arms[0]
    calls = []
    original = left.enter_stopping

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(left, "enter_stopping", spy)
    assert session.on_frame(md(clutch=(0, 0), seq=(0, 0), gen=1), 1000 * MS, v0_of(4.0))  # gen B, seq 0
    assert left.state == "stopping"
    assert left.stop.cause == "gen" and left.stop.latch_ns == 1000 * MS and len(calls) == 1
    assert left.law is not None and left.law.latch_ns == 1000 * MS
    assert session.stops == 2  # both arms followed: both latched
    assert session.on_frame(md(clutch=(0, 0), seq=(1, 0), gen=1), 1030 * MS, v0_of(4.0))  # key changes 30 ms later
    assert left.key == (1, 1)
    assert left.stop.latch_ns == 1000 * MS and len(calls) == 1 and session.stops == 2


def test_stop_record_identity_frozen_at_latch():
    session = following(gen=3)
    left = session.arms[0]
    assert session.on_frame(md(clutch=(0, 1), seq=(1, 0), gen=3), 50 * MS, v0_of(2.0))
    stop = left.stop
    identity = (stop.session, stop.boot, stop.gen, stop.arm, stop.seq, stop.cause, stop.from_state)
    assert identity == (S, B, 3, "left", 1, "seq", "follow")
    assert (stop.latch_ns, stop.v0_max) == (50 * MS, 2.0)
    assert session.on_frame(md(clutch=(1, 1), seq=(2, 0), gen=3), 60 * MS, v0_of(4.0))
    assert session.on_frame(md(clutch=(0, 1), seq=(0, 0), gen=4), 70 * MS, v0_of(4.0))
    assert left.key == (4, 0) and left.state == "stopping"
    assert left.stop is stop
    assert (stop.session, stop.boot, stop.gen, stop.arm, stop.seq, stop.cause, stop.from_state) == identity
    assert (stop.latch_ns, stop.v0_max) == (50 * MS, 2.0)
    for name in ("session", "boot", "gen", "arm", "seq", "cause", "from_state"):
        with pytest.raises(AttributeError):
            setattr(stop, name, getattr(stop, name))


def test_first_frame_with_a_nonzero_seq_latches_the_init_arm():
    session = ReleaseSession(S, B)
    assert session.on_frame(md(clutch=(0, 1), seq=(2, 0), gen=7), 5 * MS, v0_of(0.0))
    left, right = session.arms
    assert (session.mode, session.gen_max) == ("on", 7)
    assert left.state == "stopping" and left.key == (7, 2) and right.state == "init" and right.key == (7, 0)
    stop = left.stop
    assert (stop.gen, stop.seq, stop.cause, stop.from_state, stop.v0_max) == (7, 2, "seq", "init", 0.0)


def test_cross_generation_stop_records_the_first_frame_seq():
    session = following(gen=1)
    assert session.on_frame(md(clutch=(1, 1), seq=(3, 0), gen=4), 9 * MS, v0_of(1.0))
    left = session.arms[0]
    assert left.key == (4, 3)
    assert (left.stop.gen, left.stop.seq, left.stop.cause, left.stop.from_state) == (4, 3, "gen", "follow")


def test_old_generation_frame_touches_nothing():
    session = following(gen=0)
    assert session.on_frame(md(clutch=(0, 0), seq=(0, 0), gen=1), 10 * MS, v0_of(4.0))  # A -> B
    for arm in session.arms:
        arm.hold(np.zeros(5), "rest", 110 * MS)
    before = [snapshot(arm) for arm in session.arms]
    counters = (session.malformed, session.stops, session.refusals, session.gen_max)
    assert not session.on_frame(md(clutch=(1, 1), seq=(0, 0), gen=0), 130 * MS, v0_of(4.0))
    assert not session.on_frame(md(clutch=(1, 1), seq=(9, 9), gen=0), 131 * MS, v0_of(4.0))
    assert session.stale == 2
    assert [snapshot(arm) for arm in session.arms] == before
    assert (session.malformed, session.stops, session.refusals, session.gen_max) == counters


def test_held_stays_held_across_a_generation():
    session = held_left(gen=0, seq=1, at=0.1)
    assert session.on_frame(md(clutch=(1, 1), seq=(0, 0), gen=1), 200 * MS, v0_of(4.0))
    left = session.arms[0]
    assert left.state == "held" and left.key == (1, 0) and left.held.tolist() == [0.1] * 5


def test_refused_unlocks_only_on_larger_key():
    session = held_left(gen=0, seq=1, at=0.0)
    left = session.arms[0]
    session.on_adopted((1, 1), ((0, 1), (0, 0)), stream(0.5, 0.0))
    assert left.state == "refused" and left.refused == (0, 1) and session.refusals == 1
    # equal keys never unlock, and the refused key never engages again, near or not
    assert session.on_frame(md(clutch=(1, 1), seq=(1, 0), gen=0), 200 * MS, v0_of())
    session.on_adopted((1, 1), ((0, 1), (0, 0)), stream(0.0, 0.0))
    assert left.state == "refused" and session.refusals == 1
    # a larger seq unlocks to HELD; the held position does not change; it is not yet a press
    assert session.on_frame(md(clutch=(1, 1), seq=(2, 0), gen=0), 210 * MS, v0_of(4.0))
    assert left.state == "held" and left.key == (0, 2) and left.held.tolist() == [0.0] * 5
    assert left.stop.latch_ns == 10 * MS  # no new stop
    session.on_adopted((1, 1), ((0, 2), (0, 0)), stream(0.05, 0.0))
    assert left.state == "follow" and session.refusals == 1
    # a generation switch unlocks too; an old generation never does
    session = held_left(gen=1, seq=1, at=0.0)
    left = session.arms[0]
    session.on_adopted((1, 1), ((1, 1), (1, 0)), stream(0.5, 0.0))
    assert left.state == "refused"
    assert not session.on_frame(md(clutch=(1, 1), seq=(9, 0), gen=0), 200 * MS, v0_of())
    assert left.state == "refused"
    assert session.on_frame(md(clutch=(1, 1), seq=(0, 0), gen=2), 210 * MS, v0_of())
    assert left.state == "held" and left.key == (2, 0)
    # a larger engaged key far away refuses again, counted again
    session.on_adopted((1, 1), ((2, 0), (2, 0)), stream(0.5, 0.0))
    assert left.state == "refused" and left.refused == (2, 0) and session.refusals == 2


def test_a_refused_key_never_engages_even_when_near():
    """§4.2 re-engage condition 4, on the arm itself: through a session a REFUSED arm reaches HELD only with a larger
    key, so this guards the condition directly."""
    arm = ArmRelease("left", session=S, boot=B)
    arm.state, arm.key, arm.refused, arm.held = "held", (0, 1), (0, 1), np.zeros(5)
    arm.on_adopted(1, (0, 1), np.zeros(5))
    assert arm.state == "refused"


def test_arms_are_independent():
    session = following()
    assert session.on_frame(md(clutch=(0, 1), seq=(1, 0)), 10 * MS, v0_of(4.0))
    session.on_adopted((0, 1), ((0, 1), (0, 0)), stream(0.3, 0.3))
    assert [arm.state for arm in session.arms] == ["stopping", "follow"]
    assert session.stops == 1


def test_hold_stamps_the_stop_once():
    session = following()
    assert session.on_frame(md(clutch=(0, 1), seq=(1, 0)), 10 * MS, v0_of(4.0))
    left = session.arms[0]
    left.hold(np.full(5, 0.2), "workspace", 40 * MS)
    assert (left.state, left.stop.end, left.stop.held_ns, left.law) == ("held", "workspace", 40 * MS, None)
    assert left.held.tolist() == [0.2] * 5


def _record():
    return StopRecord(
        session=S, boot=B, gen=0, arm="left", seq=1, cause="seq", from_state="follow", latch_ns=10 * MS, v0_max=4.0,
    )


def test_record_write_keeps_the_stop_times_by_one_rule():
    """§4.3: the last moving write, the first zero write after the latch and the longest write among those decided
    in [T_L, HELD], the HELD write included (R25). Later writes change nothing but a missing first zero write."""
    stop = _record()
    stop.record_write(5 * MS, 9 * MS, moved=True, end_reached=False)  # decided before the latch: not this stop's
    assert (stop.last_move_decide_ns, stop.max_return_ns) == (None, 0)
    stop.record_write(30 * MS, 130 * MS, moved=True, end_reached=False)  # the reviewer's 100 ms write
    stop.end, stop.held_ns = "gap", 130 * MS
    stop.record_write(130 * MS, 130 * MS + 500_000, moved=False, end_reached=True)  # the HELD write
    stop.record_write(150 * MS, 300 * MS, moved=False, end_reached=False)  # after HELD: not counted
    stop.record_write(170 * MS, 171 * MS, moved=True, end_reached=False)  # re-engaged later: not this stop's motion
    assert (stop.last_move_decide_ns, stop.last_move_return_ns) == (30 * MS, 130 * MS)
    assert stop.first_zero_return_ns == 130 * MS + 500_000
    assert stop.max_return_ns == 100 * MS and stop.as_status(0)["max_return_ms"] == 100.0


def test_record_write_after_a_target_end_counts_the_held_write_as_moving():
    """``end == "target"``: the HELD write lands on the target, so it moves; the first zero write comes after it."""
    stop = _record()
    stop.record_write(20 * MS, 20 * MS + 300_000, moved=True, end_reached=False)
    stop.end, stop.held_ns = "target", 40 * MS
    stop.record_write(40 * MS, 41 * MS, moved=True, end_reached=True)
    assert (stop.last_move_decide_ns, stop.last_move_return_ns, stop.first_zero_return_ns) == (40 * MS, 41 * MS, None)
    stop.record_write(60 * MS, 60 * MS + 200_000, moved=False, end_reached=False)
    assert stop.first_zero_return_ns == 60 * MS + 200_000
    assert stop.max_return_ns == MS  # the HELD write's 1 ms; the later one is not counted


def test_a_zero_budget_write_while_stopping_is_not_the_first_zero_write():
    """§4.3 rule 5 (R28): a b = 0 write leaves the arm where it was but the arm is still STOPPING; that is not the
    zero write that ends the stop. The first zero write is the first one decided at or after HELD."""
    stop = _record()
    stop.record_write(30 * MS, 75 * MS, moved=True, end_reached=False)  # a 45 ms write
    stop.record_write(75 * MS, 75 * MS + 100_000, moved=False, end_reached=False)  # b = 0: no step, still stopping
    stop.record_write(75 * MS, 75 * MS + 200_000, moved=False, end_reached=False)  # the same clock again: b = 0
    assert stop.first_zero_return_ns is None
    stop.record_write(90 * MS, 90 * MS + 300_000, moved=True, end_reached=False)
    stop.end, stop.held_ns = "rest", 110 * MS
    stop.record_write(110 * MS, 110 * MS + 400_000, moved=False, end_reached=True)  # the HELD write
    assert stop.first_zero_return_ns == 110 * MS + 400_000
    assert (stop.last_move_decide_ns, stop.last_move_return_ns, stop.max_return_ns) == (90 * MS, 90 * MS + 300_000,
                                                                                         45 * MS)


def test_stop_record_as_status():
    stop = StopRecord(
        session=S, boot=B, gen=3, arm="right", seq=2, cause="seq", from_state="follow", latch_ns=10 * MS, v0_max=4.0,
    )
    stop.last_move_decide_ns, stop.last_move_return_ns, stop.held_ns = 100 * MS, 101 * MS, 120 * MS
    stop.first_zero_return_ns, stop.end, stop.max_return_ns = 121 * MS, "rest", 2_500_000
    assert stop.as_status(7) == {
        "session": S, "boot": B, "gen": 3, "arm": "right", "seq": 2, "cause": "seq", "from_state": "follow",
        "latch_ns": 10 * MS, "v0_max": 4.0, "last_move_decide_ns": 100 * MS, "last_move_return_ns": 101 * MS,
        "held_ns": 120 * MS, "first_zero_return_ns": 121 * MS, "end": "rest", "max_return_ms": 2.5,
        "mono_to_utc_ns": 7,
    }
    fresh = ArmRelease("left", session=S, boot=B)
    with pytest.raises(TypeError):
        ArmRelease("left")  # only a session builds arms, and it always names itself
    assert (fresh.arm, fresh.state, fresh.refused, fresh.held, fresh.stop, fresh.law) == (
        "left", "init", None, None, None, None
    )


# --- §4.3 the stop law (m5.py) ----------------------------------------------------------------------------------

A, GAP, CAP, TICK = 40.0, 0.060, 0.020, 0.020
NS = 1e9
VECS = {
    "single 4": [4.0],
    "five joints": [4.0, 1.0, 0.3, -2.0, 0.5],
    "catch-up 0.3": [0.3, -0.1, 0.2, 0.0, 0.05],
    "bring-up 1": [1.0, -0.5, 0.25, 0.0, 0.1],
}


def _lat(rng, kind):
    if kind == "fast":
        return rng.uniform(0.0002, 0.001)
    if kind == "s44":
        return rng.uniform(0.0002, 0.001) + (rng.randint(1, 19) / 1000 if rng.random() < 0.35 else 0)
    return 0.1 if rng.random() < 0.05 else rng.uniform(0.0002, 0.001)  # rare100


def _stall(rng, kind):
    if kind == "none":
        return rng.uniform(-0.002, 0.002)
    return rng.choice([0, 0, 0, 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2])


def to_ns(seconds):
    return round(seconds * NS)


def run(v0, latencies, stalls, t_latch, last_decide=0.0, last_return=0.0005, target=None, n=40):
    """m5's single-threaded tick model with StopLaw deciding each step. Times in seconds, converted to ns."""
    v0 = np.asarray(v0, float)
    target = np.full(len(v0), 10.0) * np.sign(v0) if target is None else np.asarray(target, float)
    latch = to_ns(t_latch)
    law = StopLaw(v0, latch)
    x = np.zeros(len(v0))
    td_prev, tr_prev = to_ns(last_decide), to_ns(last_return)
    out, end = [], None
    for k in range(1, n + 1):
        td = max(to_ns(k * TICK + stalls[k - 1]), tr_prev)
        if td < latch:
            continue
        nxt, end = law.step(td, td_prev, tr_prev, x.copy(), target)
        tr = td + to_ns(latencies[k - 1])
        budget = min(max(td - max(tr_prev, latch), 0), to_ns(CAP))  # §4.3 rule 5, computed here, not by the law
        out.append((td, tr, np.abs(nxt - x), budget))
        x = nxt
        td_prev, tr_prev = td, tr
        if end is not None:
            break
    return x, out, end, latch


def check(v0, x, out, end, latch):
    """G1–G4 by decide times: displacement bound, no moving decide at or after T_L + V/A, nothing moves after a
    gap > 60 ms or after HELD, the law's own rate (each step over its budget) non-increasing and at most |v0|, the
    actual rate between returns <= this and last plan."""
    v0 = np.abs(np.asarray(v0, float))
    V = v0.max()
    bad = set()
    if end is None:
        bad.add("never_held")
    if np.any(np.abs(x) > v0 * V / (2 * A) + 1e-12):
        bad.add("disp")
    prev_planned, tr_prev, td_prev = v0, None, None
    prev_rate = v0
    last_move = None
    for td, tr, step, budget in out:
        s = 0.0 if V == 0 else max(0.0, 1 - A * (td - latch) / NS / V)
        planned = s * v0
        if budget > 0:
            rate = step / (budget / NS)  # the rate the law itself planned for this step
            if np.any(rate > prev_rate + 1e-9) or np.any(rate > v0 + 1e-9):
                bad.add("planned_up")
            prev_rate = rate
        elif step.max() > 0:
            bad.add("planned_up")  # no budget, no motion
        moved = step.max() > 1e-12
        if moved:
            last_move = td
            if tr_prev is not None:
                actual = step / ((tr - tr_prev) / NS) if tr > tr_prev else np.full_like(step, np.inf)
                if np.any(actual > planned + 1e-9) or np.any(actual > prev_planned + 1e-9):
                    bad.add("actual")
            if td_prev is not None and td - td_prev > GAP * NS:
                bad.add("move_after_gap")
        prev_planned, tr_prev, td_prev = planned, tr, td
    if last_move is not None and V and (last_move - latch) / NS >= V / A - 1e-12:
        bad.add("decide_late")
    if out and end is not None and out[-1][2].max() > 1e-12 and end != "target":
        bad.add("move_on_held")
    return bad


@pytest.mark.parametrize("name", VECS)
@pytest.mark.parametrize("latency", ["fast", "s44", "rare100"])
@pytest.mark.parametrize("rhythm", ["none", "stalls"])
def test_stop_law_g1_to_g4(name, latency, rhythm):
    rng = random.Random(f"m5-{name}-{latency}-{rhythm}")
    v = VECS[name]
    ends = {}
    for _ in range(500):
        t_latch = rng.uniform(0.0006, 0.02)
        x, out, end, latch = run(v, [_lat(rng, latency) for _ in range(40)], [_stall(rng, rhythm) for _ in range(40)],
                                 t_latch)
        assert not check(v, x, out, end, latch), (check(v, x, out, end, latch), out)
        ends[end] = ends.get(end, 0) + 1
    assert set(ends) <= {"rest", "gap"}
    if rhythm == "none" and latency == "fast":
        assert ends == {"rest": 500}


def test_stop_law_edges():
    # V = 0: HELD at the first tick after the latch, no motion
    law = StopLaw(np.zeros(5), 5 * MS)
    cmd, end = law.step(20 * MS, 0, MS, np.full(5, 0.3), None)
    assert end == "v0" and cmd.tolist() == [0.3] * 5
    # b = 0: a decide at the latch itself (or at the previous return) moves nothing and stays STOPPING
    law = StopLaw(np.array([4.0]), 20 * MS)
    cmd, end = law.step(20 * MS, 0, MS, np.array([0.0]), None)
    assert end is None and cmd.tolist() == [0.0]
    cmd, end = law.step(30 * MS, 20 * MS, 30 * MS, np.array([0.0]), None)
    assert end is None and cmd.tolist() == [0.0]
    # T_d < T_d' or T_d < T_L: the clock went back
    law = StopLaw(np.array([4.0]), 20 * MS)
    assert law.step(25 * MS, 30 * MS, 21 * MS, np.array([0.0]), None)[1] == "clock"
    law = StopLaw(np.array([4.0]), 20 * MS)
    assert law.step(19 * MS, 10 * MS, 11 * MS, np.array([0.0]), None)[1] == "clock"
    # the last target 0.002 ahead: the joint stops on it; behind: it stops where it is
    law = StopLaw(np.array([4.0]), 0)
    cmd, end = law.step(20 * MS, 0, 0, np.array([0.0]), np.array([0.002]))
    assert end == "target" and cmd.tolist() == [0.002]
    law = StopLaw(np.array([4.0]), 0)
    cmd, end = law.step(20 * MS, 0, 0, np.array([0.01]), np.array([-0.01]))
    assert end == "target" and cmd.tolist() == [0.01]
    # one joint on its target, the other keeps decelerating; the stopped one never moves again
    law = StopLaw(np.array([4.0, 1.0]), 0)
    cmd, end = law.step(20 * MS, 0, 0, np.zeros(2), np.array([0.03, 5.0]))
    assert end is None and cmd[0] == 0.03 and cmd[1] == pytest.approx(0.8 * 1.0 * 0.02)
    cmd2, end = law.step(40 * MS, 20 * MS, 20 * MS + 500_000, cmd, np.array([0.03, 5.0]))
    assert end is None and cmd2[0] == 0.03 and cmd2[1] > cmd[1]
    # the reviewer's counter-example: latch 0, decide 20 ms (s = 0.8, 0.064 rad), that write returns at 120 ms
    law = StopLaw(np.array([4.0]), 1)
    cmd, end = law.step(20 * MS, 0, 0, np.array([0.0]), None)
    assert end is None and cmd[0] == pytest.approx(0.064)
    cmd2, end = law.step(120 * MS, 20 * MS, 120 * MS, cmd, None)
    assert end == "gap" and cmd2.tolist() == cmd.tolist()
    # s = 0 exactly at T_L + V/A: rest, with no motion
    law = StopLaw(np.array([4.0]), 0)
    cmd, end = law.step(100 * MS, 80 * MS, 80 * MS + 500_000, np.array([0.1]), None)
    assert end == "rest" and cmd.tolist() == [0.1]
    # the budget is capped at 20 ms
    law = StopLaw(np.array([4.0]), 0)
    cmd, end = law.step(50 * MS, 0, 0, np.array([0.0]), None)
    assert end is None and cmd[0] == pytest.approx(0.5 * 4.0 * 0.020)


def test_stop_law_reviewer_samples_match_m5():
    """m5.out's per-sample table: the first post-latch write (decided at 20 ms) takes d ms to return."""
    for d, held_ms, end_want in ((0.100, 120.0, "gap"), (0.101, 121.0, "gap"), (0.045, 120.0, "rest"),
                                 (0.020, 120.0, "rest"), (0.0005, 120.0, "rest")):
        x, out, end, latch = run([4.0], [d] + [0.0005] * 39, [0.0] * 40, 1e-9, last_decide=0.0, last_return=0.0)
        assert end == end_want, d
        assert out[-1][0] / MS == pytest.approx(held_ms), d
        assert out[0][2][0] == pytest.approx(0.064)
        assert not check([4.0], x, out, end, latch)
