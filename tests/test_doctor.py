"""The read-only DDS self-check, run only against the fake SDK."""

import json
import socket

import pytest

import fake_unitree_sdk2py
from test_rnc1_status import Clock
from unitree_g1_node import doctor
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES

MS = 1_000_000
TOPICS = ("rt/lowstate", "rt/dex1/left/state", "rt/dex1/right/state")
MAC = "aa:bb:cc:00:11:22"
STREAM_KEYS = {"rate_hz", "max_age_ms", "valid", "first_sample_ms"}


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setattr(socket, "if_nameindex", lambda: [(1, "lo"), (2, "fake0")])
    return fake_unitree_sdk2py.install(monkeypatch)


@pytest.fixture
def arp(tmp_path):
    path = tmp_path / "arp"
    path.write_text(
        "IP address       HW type     Flags       HW address            Mask     Device\n"
        f"192.168.123.161  0x1         0x2         {MAC}     *        fake0\n"
    )
    return path


def run(sdk, capsys, arp, *, every_ms, extra=(), seconds="0.5", make=None, first_ms=None, gaps=None):
    """Run the doctor on a test clock; each topic in ``every_ms`` gets a sample at that period.

    ``first_ms[topic]`` delays a topic's first sample (DDS discovery); ``gaps[topic] = (a, b)``
    drops its samples for a < elapsed ms < b.
    """
    clock = Clock(1_000 * MS)
    start = clock()
    first_ms, gaps = first_ms or {}, gaps or {}

    def due(topic, period, elapsed):
        begin = first_ms.get(topic, 0)
        low, high = gaps.get(topic, (0, 0))
        return elapsed >= begin and (elapsed - begin) % period == 0 and not low < elapsed < high

    def sleep(seconds_):
        step_ms = round(seconds_ * 1000)
        for _ in range(step_ms):
            clock.advance(1)
            elapsed = (clock() - start) // MS
            for topic, period in every_ms.items():
                if due(topic, period, elapsed):
                    sdk.deliver(topic, (make or message)(sdk, topic))

    argv = ["--iface", "fake0", "--seconds", seconds, "--json", "--arp-path", str(arp), *extra]
    code = doctor.main(argv, clock=clock, sleep=sleep)
    return code, json.loads(capsys.readouterr().out)


def message(sdk, topic):
    if topic == "rt/lowstate":
        return sdk.lowstate({motor: 0.1 for motor in BODY_MOTOR_INDICES})
    return sdk.motor_states(2.7)


def assert_read_only(sdk):
    assert sdk.publishers == []  # no ChannelPublisher, ever
    assert sdk.motion_constructed == [] and sdk.motion_calls == []
    assert [c.registered for c in sdk.rpc_clients] == [[7001]]
    assert sdk.rpc_calls == [(7001, "{}")]
    assert sorted(s.name for s in sdk.subscribers) == sorted(TOPICS)
    assert all(s.closed for s in sdk.subscribers)
    assert sdk.factory_init == [(0, "fake0")]


def test_doctor_is_read_only_and_reports_freshness(sdk, capsys, arp):
    code, report = run(sdk, capsys, arp, every_ms={topic: 10 for topic in TOPICS})
    assert set(report) == {"lowstate", "dex1_left", "dex1_right", "fsm_id", "device_id", "ok"}
    for key in ("lowstate", "dex1_left", "dex1_right"):
        assert set(report[key]) == STREAM_KEYS
        assert report[key]["valid"] is True
        assert report[key]["rate_hz"] == pytest.approx(100, abs=2)
        assert report[key]["max_age_ms"] == pytest.approx(10, abs=1)
        assert report[key]["first_sample_ms"] == pytest.approx(10, abs=1)
    assert report["fsm_id"] == 500
    assert report["device_id"] == f"g1-mac:{MAC}"
    assert report["ok"] is True and code == 0
    assert_read_only(sdk)


def test_doctor_fails_when_dex1_missing(sdk, capsys, arp):
    code, report = run(sdk, capsys, arp, every_ms={"rt/lowstate": 10, "rt/dex1/left/state": 10})
    assert report["lowstate"]["valid"] is True and report["dex1_left"]["valid"] is True
    assert report["dex1_right"] == {"rate_hz": 0.0, "max_age_ms": None, "valid": False, "first_sample_ms": None}
    assert report["ok"] is False and code == 1
    assert_read_only(sdk)


def test_doctor_does_not_count_discovery_as_staleness(sdk, capsys, arp):
    every = {topic: 10 for topic in TOPICS}
    code, report = run(sdk, capsys, arp, every_ms=every, first_ms={topic: 300 for topic in TOPICS})
    for key in ("lowstate", "dex1_left", "dex1_right"):
        assert report[key]["first_sample_ms"] == pytest.approx(300, abs=1)
        assert report[key]["max_age_ms"] == pytest.approx(10, abs=1)
        assert report[key]["rate_hz"] == pytest.approx(100, abs=2)
    assert report["ok"] is True and code == 0


@pytest.mark.parametrize("gap", [(300, 420), (390, 500)], ids=["between-samples", "at-the-end"])
def test_doctor_fails_on_a_gap_after_the_first_sample(sdk, capsys, arp, gap):
    every = {topic: 10 for topic in TOPICS}
    code, report = run(
        sdk, capsys, arp, every_ms=every, first_ms={topic: 300 for topic in TOPICS}, gaps={"rt/lowstate": gap},
    )
    assert report["lowstate"]["valid"] is True
    assert report["lowstate"]["max_age_ms"] > 100
    assert report["dex1_left"]["max_age_ms"] == pytest.approx(10, abs=1)
    assert report["ok"] is False and code == 1


def test_doctor_with_a_single_sample_is_not_ok(sdk, capsys, arp):
    every = {topic: 10 for topic in TOPICS}
    every["rt/dex1/right/state"] = 1000  # only the sample at 495 ms arrives
    code, report = run(sdk, capsys, arp, every_ms=every, first_ms={"rt/dex1/right/state": 495})
    right = report["dex1_right"]
    assert right["first_sample_ms"] == pytest.approx(495, abs=1)
    assert right["max_age_ms"] == pytest.approx(5, abs=1) and right["valid"] is True
    assert right["rate_hz"] == 0.0  # one sample shows no rate, so the stream is not shown to be steady
    assert report["ok"] is False and code == 1


@pytest.mark.parametrize(
    "case",
    ["stale_lowstate", "fsm_unavailable", "device_unknown", "invalid_sample"],
)
def test_doctor_fails_on_stale_stream_fsm_or_device(sdk, capsys, arp, case):
    every = {topic: 10 for topic in TOPICS}
    extra, make = (), message
    if case == "stale_lowstate":
        every["rt/lowstate"] = 200  # every sample arrives, but up to 200 ms old
    elif case == "fsm_unavailable":
        sdk.rpc_reply = (3104, None)
    elif case == "device_unknown":
        extra = ("--body-ip", "192.168.123.99")
    elif case == "invalid_sample":

        def make(sdk_, topic):
            msg = message(sdk_, topic)
            if topic == "rt/dex1/left/state":
                msg.states[0].q = float("nan")
            return msg

    code, report = run(sdk, capsys, arp, every_ms=every, extra=extra, make=make)
    assert report["ok"] is False and code == 1
    if case == "stale_lowstate":
        assert report["lowstate"]["valid"] is True and report["lowstate"]["max_age_ms"] >= 199
    elif case == "fsm_unavailable":
        assert report["fsm_id"] is None
    elif case == "device_unknown":
        assert report["device_id"] is None
    else:
        assert report["dex1_left"]["valid"] is False
    assert_read_only(sdk)


@pytest.mark.parametrize(
    "iface, fault",
    [
        ("", "network_interface_unset"),
        (" \t", "network_interface_unset"),
        ("fake1", "network_interface_unknown:fake1"),
        (" fake0", "network_interface_unknown: fake0"),
    ],
)
def test_doctor_refuses_an_unnamed_interface_before_dds(sdk, capsys, arp, iface, fault):
    """As the driver does: with an empty name DDS would choose an interface itself."""
    with pytest.raises(SystemExit) as refused:
        doctor.main(["--iface", iface, "--seconds", "0.01", "--json", "--arp-path", str(arp)])
    out, err = capsys.readouterr()
    assert refused.value.code == 2 and out == ""
    assert err.splitlines()[-1].endswith(f"error: argument --iface: {fault}")
    assert sdk.factory_init == []
    assert sdk.publishers == [] and sdk.subscribers == [] and sdk.rpc_clients == []


def test_doctor_body_ip_defaults_to_the_env(sdk, capsys, arp, monkeypatch):
    monkeypatch.setenv("UNITREE_G1_BODY_IP", "192.168.123.99")
    _, report = run(sdk, capsys, arp, every_ms={topic: 10 for topic in TOPICS})
    assert report["device_id"] is None
