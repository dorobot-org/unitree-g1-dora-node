"""The written arm rate is bounded by real time, not by the number of calls (dorobot-review #380, ruling F-r).

The real Rnc1G1Node with its normal action_joint and tick inputs and a fake actuator. Each case judges
consecutive written values by the clock at which they were written: after a scheduling stall, a backlog of
action+tick pairs handled 5 ms apart must not spend more motion than the time that passed.
"""

import numpy as np
import pyarrow as pa
import pytest
from test_rnc1_mode import MS, Rig, action
from test_rnc1_workspace import _outward, arm_pose

ARM = slice(13, 23)
CATCH_UP_RATE = 0.3  # rad/s, the gate's approach rate
SLEW_RATE = 0.08 / 0.020  # rad/s: 0.08 rad per nominal 20 ms tick
EPS = 1e-4


def _pair(rig, target, gap_ms, capture_ns):
    rig.clock.advance(gap_ms)
    action(rig, "g-1", target, capture_ns=capture_ns)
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
