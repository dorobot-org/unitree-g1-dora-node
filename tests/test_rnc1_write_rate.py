"""The written arm rate is bounded by real time, not by the number of calls (dorobot-review #380, ruling F-r).

The real Rnc1G1Node with its normal action_joint and tick inputs and a fake actuator. Each case judges
consecutive written values by the clock at which they were written: after a scheduling stall, a backlog of
action+tick pairs handled 5 ms apart must not spend more motion than the time that passed.
"""

import itertools

import numpy as np
import pyarrow as pa
import pytest
from test_rnc1_mode import MS, Rig, action, request
from test_rnc1_workspace import _outward, arm_pose

ARM = slice(13, 23)
CATCH_UP_RATE = 0.3  # rad/s, the gate's approach rate
SLEW_RATE = 0.08 / 0.020  # rad/s: 0.08 rad per nominal 20 ms tick
EPS = 1e-4


def _pair(rig, target, gap_ms, capture_ns, grant_id="g-1"):
    rig.clock.advance(gap_ms)
    action(rig, grant_id, target, capture_ns=capture_ns)
    rig.node.on_event({"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}, rig.out)
    return rig.clock(), rig.writes[-1][0][ARM].astype(float)


def _rates(rig, target, gaps, stall_ms):
    """Write ``target`` in action+tick pairs ``gaps`` ms apart after a ``stall_ms`` stall: the highest joint rate
    of each write against the one before, in rad/s, by the times they were written."""
    base, last = rig.clock(), rig.writes[-1][0][ARM].astype(float)
    rig.clock.advance(stall_ms)
    previous_ns, rates = base, []
    for i, gap in enumerate(gaps, 1):
        now_ns, value = _pair(rig, target, gap, base + i * 20 * MS)
        rates.append(np.abs(value - last).max() / ((now_ns - previous_ns) / 1e9))
        previous_ns, last = now_ns, value
    return rates, last


def _held_then_ahead(lead):
    """The box holds the left arm while its target runs ahead, then the target leads ``lead`` rad inward."""
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.follow("g-1", 40, target=rig.arm.pose.copy())
    rig.follow("g-1", 40, target=_outward(rig.arm.pose))
    assert rig.status["limits"]["workspace_refusals"]
    target = rig.writes[-1][0].copy()
    target[13] -= lead
    return rig, target


RHYTHMS = {"normal": ([20] * 6, 0), "dense_after_a_stall": ([5] * 6, 60)}


@pytest.mark.parametrize("rhythm", RHYTHMS)
def test_the_catch_up_after_a_box_hold_runs_at_0_3_rad_s_by_real_time(rhythm):
    """Before: 0.3 rad/s at 20 ms, but 1.2 rad/s for the writes 5 ms apart after a 60 ms stall."""
    gaps, stall = RHYTHMS[rhythm]
    rig, target = _held_then_ahead(0.4)
    rates, _ = _rates(rig, target, gaps, stall)
    assert max(rates) <= CATCH_UP_RATE + EPS, rates
    if rhythm == "normal":
        assert min(rates) == pytest.approx(CATCH_UP_RATE, abs=EPS)  # and it does catch up


@pytest.mark.parametrize("rhythm", RHYTHMS)
def test_the_last_small_step_of_a_catch_up_is_bounded_too(rhythm):
    """A target 1.7 catch-up steps ahead: the step that lands on it obeys the same rate.

    Before: the last 0.004 rad went out with the ordinary step limit, 0.8 rad/s 5 ms after the one before."""
    gaps, stall = RHYTHMS[rhythm]
    rig, target = _held_then_ahead(0.010)
    rates, last = _rates(rig, target, gaps, stall)
    assert max(rates) <= CATCH_UP_RATE + EPS, rates
    assert last[0] == pytest.approx(target[13], abs=1e-6)  # it gets there


@pytest.mark.parametrize("rhythm", RHYTHMS)
def test_the_ordinary_step_limit_is_bounded_by_real_time(rhythm):
    """0.08 rad per nominal 20 ms tick, never per call: before, 16 rad/s for writes 5 ms apart after a stall."""
    gaps, stall = RHYTHMS[rhythm]
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.follow("g-1", 40, target=rig.arm.pose.copy())
    target = rig.writes[-1][0].copy()
    target[16] -= 0.6  # the left elbow, inside the box
    rates, _ = _rates(rig, target, gaps, stall)
    assert max(rates) <= SLEW_RATE + EPS, rates
    if rhythm == "normal":
        assert min(rates) == pytest.approx(SLEW_RATE, rel=1e-3)


def _after_a_freeze(spacing_ms):
    """Motion of the left elbow in the first 20 and 80 ms after a FROZEN_LOST, toward a far target in
    action+tick pairs ``spacing_ms`` apart."""
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.follow("g-1", 40, target=rig.arm.pose.copy())
    start = rig.writes[-1][0].copy()
    rig.follow("g-1", 1, target=np.full(25, np.nan, dtype=np.float32))  # a non-finite target freezes the guard
    assert rig.node._guard.safety_state == "FROZEN_LOST"
    frozen_ns = rig.clock()
    target = start.copy()
    target[16] -= 0.6
    moved = {}
    for i in range(1, 80 // spacing_ms + 1):
        now_ns, value = _pair(rig, target, spacing_ms, rig.clock())
        for window_ms in (20, 80):
            if now_ns - frozen_ns <= window_ms * MS:
                moved[window_ms] = abs(float(value[16 - 13]) - float(start[16]))
    return moved


@pytest.mark.parametrize("spacing_ms", [5, 1])
def test_the_soft_start_after_a_freeze_ramps_by_real_time(spacing_ms):
    """The 4-step soft start takes 80 ms however close the calls come (ruling F-t).

    At 20 ms the arm moves 0.020 rad in the first 20 ms and 0.200 rad in 80 ms (0.02 + 0.04 + 0.06 + 0.08). Denser
    calls may only be one tick ahead of that: the first step after the freeze is credited with the frozen tick.
    Before: 0.065 / 0.305 rad at 5 ms and 0.093 / 0.333 rad at 1 ms, the ramp used up by the call count."""
    assert _after_a_freeze(20) == pytest.approx({20: 0.020, 80: 0.200}, abs=1e-5)
    one_tick_later = {20: 0.020 + 0.040, 80: 0.200 + 0.080}
    moved = _after_a_freeze(spacing_ms)
    for window_ms, bound in one_tick_later.items():
        assert moved[window_ms] <= bound + 1e-5, moved


# -- every backend write counts: hold writes between actions (dorobot-review #382, ruling F-v) --------------------


def _record_writes(rig):
    """Every write that reaches the backend, at the clock it happened: (ns, the ten arm joints, weight)."""
    log = []
    write, write_frozen = rig.arm.write, rig.arm.write_frozen

    def timed_write(pose, weight, **kwargs):
        write(pose, weight, **kwargs)
        log.append((rig.clock(), pose[ARM].astype(float), weight))

    def timed_write_frozen(pose, weight):
        write_frozen(pose, weight)
        log.append((rig.clock(), pose[ARM].astype(float), weight))

    rig.arm.write, rig.arm.write_frozen = timed_write, timed_write_frozen
    return log


def _tick(rig, gap_ms):
    rig.clock.advance(gap_ms)
    rig.node.on_event({"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}, rig.out)


def _peak(log, column):
    """The highest rate between consecutive backend writes, per second: joints (1) or weight (2)."""
    rates = []
    for (t0, *a), (t1, *b) in itertools.pairwise(log):
        change = float(np.abs(np.asarray(b[column - 1]) - np.asarray(a[column - 1])).max())
        rates.append(change / ((t1 - t0) / 1e9) if t1 > t0 else (0.0 if change == 0 else np.inf))
    return max(rates)


def _hold_then_act(rig, target, rounds):
    """Each round: a tick with no new action (the backend gets the old target again), 5 ms later action+tick."""
    for _ in range(rounds):
        before = len(rig.writes)
        _tick(rig, 15)
        assert len(rig.writes) == before + 1  # the hold write happened
        _pair(rig, target, 5, rig.clock())


def _ordinary_ahead(lead):
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.follow("g-1", 40, target=rig.arm.pose.copy())
    target = rig.writes[-1][0].copy()
    target[16] -= lead
    return rig, target


@pytest.mark.parametrize(("case", "lead", "rate"), [
    ("catch_up", 0.4, CATCH_UP_RATE),
    ("last_small_step", 0.004, CATCH_UP_RATE),
    ("ordinary", 0.4, SLEW_RATE),
])
def test_a_hold_write_between_two_actions_counts_as_a_write(case, lead, rate):
    """The step after a hold write spends the time since that write, not since the guard's last step.

    Before: 1.2 rad/s (catch-up), 0.8 rad/s (last small step) and 16 rad/s (ordinary) 5 ms after the hold write."""
    rig, target = (_ordinary_ahead if case == "ordinary" else _held_then_ahead)(lead)
    log = _record_writes(rig)
    _hold_then_act(rig, target, 10)
    assert _peak(log, 1) <= rate + EPS
    assert np.abs(log[-1][1] - log[0][1]).max() > 0  # it still moves
    if case == "last_small_step":
        assert log[-1][1][0] == pytest.approx(target[13], abs=1e-6)  # and lands on its target


WEIGHT_RATE = 1 / 0.5  # the overlay weight ramps over 0.5 s, in and out


@pytest.mark.parametrize("rhythm", RHYTHMS)
def test_the_hand_back_ramp_runs_by_real_time(rhythm):
    """The ramp-out lowers the weight by 1/25 per 20 ms tick of real time, not per tick event."""
    gaps, stall = RHYTHMS[rhythm]
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 30)
    assert rig.writes[-1][1] == 1.0
    rig.send("mode", request(rig, None, id="hb-1"))
    log = _record_writes(rig)
    rig.clock.advance(stall)
    for gap in [*gaps, *[20] * 40]:
        _tick(rig, gap)
    assert _peak(log, 2) <= WEIGHT_RATE + EPS
    assert rig.status["mode"] is None and log[-1][2] == 0.0  # it still completes


@pytest.mark.parametrize("rhythm", RHYTHMS)
def test_the_ramp_in_runs_by_real_time(rhythm):
    """The ramp-in raises the weight over 0.5 s of real time, not over 25 applied actions."""
    gaps, stall = RHYTHMS[rhythm]
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    hold = rig.arm.pose.copy()
    rig.follow("g-1", 3, target=hold)
    log = _record_writes(rig)
    base = rig.clock()
    rig.clock.advance(stall)
    for i, gap in enumerate(gaps, 1):
        _pair(rig, hold, gap, base + i * MS)
    assert _peak(log, 2) <= WEIGHT_RATE + EPS
    assert log[-1][2] > log[0][2]  # it still ramps in


def test_frozen_writes_count_and_a_new_grant_starts_from_the_last_write():
    """After a stop the frozen pose is written every tick; the first step of the next grant 5 ms after one of those
    writes spends 5 ms. Before: the new guard credited a whole tick, 0.08 rad in 5 ms (16 rad/s)."""
    rig, target = _ordinary_ahead(0.4)
    rig.send("estop", {"id": "e-1", "reason": "op"})
    rig.send("release", {"id": "r-1", "estop_id": "e-1", "latch_id": rig.status.get("latch_id")})
    rig.tick(50)
    rig.grant("g-2")
    log = _record_writes(rig)
    _tick(rig, 15)  # a frozen write
    _pair(rig, target, 5, rig.clock(), grant_id="g-2")
    assert len(log) == 2
    assert _peak(log, 1) <= SLEW_RATE + EPS


def test_a_tick_that_wrote_nothing_does_not_count():
    """Granted but not yet holding, ticks write nothing: the first step still gets a whole tick."""
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    rig.tick(3)
    assert not rig.writes
    start = rig.arm.pose.copy()
    target = start.copy()
    target[16] -= 0.4
    _pair(rig, target, 5, rig.clock())
    assert len(rig.writes) == 1
    assert abs(rig.writes[-1][0][16] - start[16]) == pytest.approx(0.08, abs=1e-6)


# -- time spent inside a tick (dorobot-review #384) --------------------------------------------------------------

DELAY_MS = 15
POINTS = ("before_read", "read_to_write", "inside_write")


def _delay_next(rig, point, ms=DELAY_MS):
    """Arm a one-shot delay in the next tick: the clock advances by ``ms`` ms

    - ``before_read``: just before the telemetry read (dorobot-review #384's method);
    - ``read_to_write``: after the read, just before the controller writes;
    - ``inside_write``: inside the backend write, before the target lands (a slow write)."""
    armed = [True]

    def delayed(original):
        def call(*args, **kwargs):
            if armed[0]:
                armed[0] = False
                rig.clock.advance(ms)
            return original(*args, **kwargs)
        return call

    if point == "before_read":
        rig.node._read_telemetry = delayed(rig.node._read_telemetry)
    elif point == "read_to_write":
        for name in ("tick", "apply"):
            setattr(rig.controller, name, delayed(getattr(rig.controller, name)))
    else:
        rig.arm.write, rig.arm.write_frozen = delayed(rig.arm.write), delayed(rig.arm.write_frozen)


@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize("writer", ["hold", "action"])
@pytest.mark.parametrize(("case", "lead", "rate"), [
    ("catch_up", 0.4, CATCH_UP_RATE),
    ("last_small_step", 0.004, CATCH_UP_RATE),
    ("ordinary", 0.4, SLEW_RATE),
])
def test_time_spent_inside_a_tick_is_not_credited_again(case, lead, rate, writer, point):
    """A write that lands 15 ms into its tick, then action+tick 5 ms after it: 5 ms of motion, judged by the times
    the two writes reached the backend. Before: a whole tick, 1.2, 0.8 and 16 rad/s."""
    rig, target = (_ordinary_ahead if case == "ordinary" else _held_then_ahead)(lead)
    _delay_next(rig, point)
    log = _record_writes(rig)
    if writer == "hold":
        _tick(rig, 5)  # no new action: the held target is written again
    else:
        _pair(rig, target, 5, rig.clock())
    assert len(log) == 1 and log[0][0] == rig.clock()  # it landed 15 ms into the tick
    _pair(rig, target, 5, rig.clock())
    assert len(log) == 2
    assert _peak(log, 1) <= rate + EPS


@pytest.mark.parametrize("point", POINTS)
def test_the_ramp_in_budget_starts_when_the_write_landed(point):
    rig = Rig()
    rig.arm.pose[:] = arm_pose(0.7, 0.0, 0.3)
    rig.grant("g-1")
    hold = rig.arm.pose.copy()
    rig.follow("g-1", 3, target=hold)
    _delay_next(rig, point)
    log = _record_writes(rig)
    _pair(rig, hold, 5, rig.clock())
    _pair(rig, hold, 5, rig.clock())
    assert len(log) == 2 and _peak(log, 2) <= WEIGHT_RATE + EPS


@pytest.mark.parametrize("point", POINTS)
def test_the_hand_back_budget_starts_when_the_write_landed(point):
    rig = Rig()
    rig.grant("g-1")
    rig.follow("g-1", 30)
    rig.send("mode", request(rig, None, id="hb-1"))
    rig.tick()
    _delay_next(rig, point)
    log = _record_writes(rig)
    _tick(rig, 5)
    _tick(rig, 5)
    assert len(log) == 2 and _peak(log, 2) <= WEIGHT_RATE + EPS


@pytest.mark.parametrize("point", POINTS)
def test_a_new_grant_after_a_stop_starts_when_the_frozen_write_landed(point):
    rig, target = _ordinary_ahead(0.4)
    rig.send("estop", {"id": "e-1", "reason": "op"})
    rig.send("release", {"id": "r-1", "estop_id": "e-1", "latch_id": rig.status.get("latch_id")})
    rig.tick(50)
    _delay_next(rig, point)
    log = _record_writes(rig)
    _tick(rig, 5)  # a frozen write, 15 ms into its tick
    rig.grant("g-2")
    _pair(rig, target, 5, rig.clock(), grant_id="g-2")
    assert len(log) == 2 and _peak(log, 1) <= SLEW_RATE + EPS
