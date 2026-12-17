import json
import sys

import pyarrow as pa
import pytest

from test_streaming_teleop import StreamBackend
from unitree_g1_node._arm_sdk import ArmSdkDex1Controller
from unitree_g1_node.rnc1 import Rnc1G1Node, build_node

KEYS = {
    "state", "mode", "mode_id", "mode_reject", "grant_id", "epoch", "claim_id",
    "recover_token", "estop_id", "latch_id", "release_id", "estop_reason", "fault", "recoverable",
    "freeze", "backend", "device_id", "device_age_ms", "boot_id", "limits", "ts_ns",
    "release_hold", "release_mode", "release_mode_reason", "arms",
}
MS = 1_000_000


class Clock:
    """The node's injected monotonic clock; events and ticks share it."""

    def __init__(self, t_ns=0):
        self.t = t_ns

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += int(ms * MS)


class Rec:
    def __init__(self):
        self.sent = []

    def __call__(self, name, value, metadata=None):
        self.sent.append((name, value, metadata))

    def statuses(self):
        return [json.loads(v[0].as_py()) for n, v, _ in self.sent if n == "robot_status"]

    def ports(self):
        return {n for n, _, _ in self.sent}


class FreezableBackend(StreamBackend):
    """StreamBackend plus the write_frozen method every RNC/1 backend provides."""

    def write_frozen(self, pose, weight):
        self.writes.append((pose.copy(), weight))


def make(identity=lambda: "fake:g1-r0", controller="default", clock=None, **kw):
    if controller == "default":
        controller = ArmSdkDex1Controller(arm_sdk=FreezableBackend())
    return Rnc1G1Node(
        controller=controller, backend_kind="fake", identity=identity, fsm_sample=None,
        fsm_allowlist=frozenset({500}), clock=clock or Clock(), **kw,
    )


def ev(port, text=None):
    value = pa.array([text]) if text is not None else pa.array([], type=pa.string())
    return {"type": "INPUT", "id": port, "value": value, "metadata": {}}


def test_status_has_all_keys_and_estop_id_key_always_present():
    node, out = make(), Rec()
    node.tick(0, out)
    first = out.statuses()[0]
    assert set(first) == KEYS and len(KEYS) == 25
    assert first["estop_id"] is None and first["latch_id"] is None and first["epoch"] == 0
    assert first["claim_id"] is None and first["recover_token"] is None
    assert first["limits"] == {
        "max_delta_rad": 0.08, "fsm_allowlist": [500], "clamp_ticks": 0, "workspace_refusals": 0,
        "release_stops": 0, "release_refusals": 0, "release_malformed": 0, "release_stale": 0,
    }
    assert first["recoverable"] is False and first["backend"] == "fake"


def test_estop_echoes_id_and_release_records_id():
    node, out = make(), Rec()
    node.tick(0, out)
    node.on_event(ev("estop", json.dumps({"id": "e-1", "reason": "operator"})), out)
    assert out.statuses()[-1]["estop_id"] == "e-1"
    assert out.statuses()[-1]["state"] == "ESTOPPED"
    assert out.statuses()[-1]["estop_reason"] == "operator"
    latch_id = out.statuses()[-1]["latch_id"]
    node.on_event(ev("release", json.dumps({"id": "r-1", "estop_id": "e-1", "latch_id": latch_id})), out)
    assert out.statuses()[-1]["release_id"] == "r-1"
    assert out.statuses()[-1]["state"] == "HOLDING"


@pytest.mark.parametrize(
    "payload", ["e-bare", "not json {", "[1]", '"s"', "{}", '{"id": ""}', '{"id": "  "}', '{"id": 5}'],
)
def test_malformed_estop_still_latches_without_id(payload, caplog):
    node, out = make(), Rec()
    node.on_event(ev("estop", payload), out)
    status = out.statuses()[-1]
    assert status["state"] == "ESTOPPED" and status["estop_id"] is None
    assert "latched without one" in caplog.text
    node.on_event({"type": "INPUT", "id": "estop", "value": pa.array([], type=pa.string()),
                   "metadata": {"id": "m"}}, out)
    assert out.statuses()[-1]["state"] == "ESTOPPED"
    assert out.statuses()[-1]["estop_id"] is None


@pytest.mark.parametrize(
    "payload", ["r-bare", "not json {", "[1]", "{}", '{"id": 7}', None, ["two", "items"]],
)
def test_malformed_release_is_ignored_with_warning(payload, caplog):
    node, out = make(), Rec()
    node.on_event(ev("estop", json.dumps({"id": "e-1"})), out)
    latch_id = node.status().get("latch_id")
    node.on_event(ev("release", json.dumps({"id": "r-1", "estop_id": "e-1", "latch_id": latch_id})), out)
    node.on_event(ev("estop", json.dumps({"id": "e-2"})), out)
    before = node.status()
    if isinstance(payload, list):
        valid = {"id": "r-2", "estop_id": "e-2", "latch_id": before.get("latch_id")}
        payload_event = {"type": "INPUT", "id": "release", "metadata": {},
                         "value": pa.array([json.dumps(valid), "x"])}
        node.on_event(payload_event, out)
    else:
        node.on_event(ev("release", payload), out)
    after = node.status()
    assert after["release_id"] == "r-1" == before["release_id"]
    assert after["state"] == "ESTOPPED"
    assert "ignoring release" in caplog.text


def test_status_sent_on_change_and_every_200ms():
    clock = Clock()
    node, out = make(clock=clock), Rec()
    for i in range(50):
        clock.t = i * 20 * MS
        node.tick(clock(), out)
    assert len(out.statuses()) == 5
    node.on_event(ev("estop", json.dumps({"id": "e-2"})), out)
    assert len(out.statuses()) == 6


def test_ignores_cmd_request_and_emits_no_arp_outputs():
    node, out = make(), Rec()
    node.on_event(ev("cmd_request", "{}"), out)
    node.on_event(ev("xr_gesture", "{}"), out)
    node.tick(0, out)
    assert out.ports() <= {"robot_status", "joint_state", "imu_state"}
    assert len(out.statuses()) == 1


def test_joint_state_published_without_mode_or_lease():
    node, out = make(), Rec()
    node.tick(0, out)
    names = [n for n, _, _ in out.sent]
    assert "joint_state" in names and "imu_state" in names
    meta = next(m for n, _, m in out.sent if n == "joint_state")
    assert meta["source_id"] == "fake:g1-r0"
    assert {"capture_monotonic_ns", "capture_utc_ns"} <= set(meta)
    joint = next(v for n, v, _ in out.sent if n == "joint_state")
    assert len(joint) == 25 and joint.type == pa.float32()


@pytest.mark.parametrize(
    "value, fault",
    [(None, "backend_unset"), ("Hardware", "backend_invalid:Hardware"), ("", "backend_invalid:")],
)
def test_missing_or_invalid_backend_faults_without_hardware(monkeypatch, value, fault):
    class Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "unitree_sdk2py":
                raise AssertionError("unitree_sdk2py must not be imported")

    monkeypatch.setattr(sys, "meta_path", [Block(), *sys.meta_path])
    env = {} if value is None else {"UNITREE_G1_BACKEND": value}
    node = build_node(env)
    out = Rec()
    node.tick(0, out)
    status = out.statuses()[0]
    assert status["state"] == "FAULT" and status["fault"] == fault
    assert status["backend"] is None


def test_device_identity_reread_ages_and_change_faults():
    reads = iter(["A", "A", None, None, None, None, "B"])
    clock = Clock()
    node, out = make(identity=lambda: next(reads), clock=clock), Rec()
    ages = []
    for second in range(7):
        clock.t = second * 1000 * MS
        node.tick(clock(), out)
        s = node.status()
        ages.append((s["device_id"], s["device_age_ms"], s["state"], s["fault"]))
    assert ages[0][:2] == ("A", 0) and ages[1][:2] == ("A", 0)
    assert ages[2][:2] == ("A", 1000) and ages[5][:2] == ("A", 4000)
    assert all(a[2] != "FAULT" for a in ages[:6])
    assert ages[6] == ("B", 0, "FAULT", "device_changed")


def test_vendor_mode_main_unchanged_without_flag(monkeypatch):
    import unitree_g1_node.node as node_mod

    class Sentinel(Exception):
        pass

    def boom(*args, **kwargs):
        raise Sentinel

    monkeypatch.delenv("UNITREE_G1_RNC1", raising=False)
    monkeypatch.setenv("UNITREE_G1_DISABLE_DDS", "1")
    monkeypatch.setattr(node_mod, "UnitreeG1Node", boom)
    with pytest.raises(Sentinel):
        node_mod.main()
