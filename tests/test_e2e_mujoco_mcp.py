"""End-to-end 3-process Unitree G1 MuJoCo closed loop:
  Process 1: dora run (unitree-g1-dora-node [MujocoG1Sim] <-> arp_sdk.conformance.zenoh_bridge_node)
  Process 2: mcp-adapter serve --config host.g1.sim.json (vendor-spec/1 loopback HTTP)
  Process 3: real MCP ClientSession verifying discovery, latch, rearm, walk, wave,
             full_actuation safety-tier blocking, e-stop Damp, and clean SIGTERM teardown.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from unitree_g1_node._lowcmd import G1JointIndex
from unitree_g1_node.client.types import G1FsmId

SCENE_PATH = os.environ.get("G1_MUJOCO_SCENE", "")
_VENV_BIN = str(Path(sys.executable).parent)
DORA_BIN = (
    shutil.which("dora", path=_VENV_BIN)
    or shutil.which("dora")
    or str(Path.home() / ".cargo/bin/dora")
)
HAS_E2E_DEPS = (
    bool(SCENE_PATH)
    and Path(SCENE_PATH).is_file()
    and Path(DORA_BIN).is_file()
    and shutil.which("mcp-adapter", path=_VENV_BIN) is not None
)


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _terminate_proc(proc: subprocess.Popen, timeout: float = 8.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


@pytest.mark.skipif(not HAS_E2E_DEPS, reason="requires G1_MUJOCO_SCENE, dora binary, and mcp-adapter")
def test_e2e_three_process_g1_mujoco_dora_zenoh_mcp(tmp_path: Path):
    httpx = pytest.importorskip("httpx")
    yaml = pytest.importorskip("yaml")
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    asyncio.run(
        _run_e2e(
            tmp_path,
            httpx=httpx,
            yaml=yaml,
            ClientSession=ClientSession,
            streamable_http_client=streamable_http_client,
        )
    )


async def _run_e2e(tmp_path: Path, *, httpx, yaml, ClientSession, streamable_http_client) -> None:
    zenoh_port = _free_loopback_port()
    zenoh_endpoint = f"tcp/127.0.0.1:{zenoh_port}"
    python_exe = sys.executable
    mcp_adapter_bin = str(Path(python_exe).parent / "mcp-adapter")

    dataflow = {
        "nodes": [
            {
                "id": "zenoh_bridge",
                "path": python_exe,
                "args": "-m arp_sdk.conformance.zenoh_bridge_node",
                "env": {
                    "ROBOT_ID": "unitree-g1-001",
                    "ZENOH_LISTEN_ENDPOINT": zenoh_endpoint,
                    "ZENOH_BRIDGE_CAPABILITIES_REPUBLISH_S": "0.3",
                    "LOG_LEVEL": "INFO",
                },
                "inputs": {
                    "cmd_response": "unitree_g1/cmd_response",
                    "capabilities": "unitree_g1/capabilities",
                    "state": "unitree_g1/state",
                    "safety_event": "unitree_g1/safety_event",
                },
                "outputs": ["cmd_request"],
            },
            {
                "id": "unitree_g1",
                "path": python_exe,
                "args": "-m unitree_g1_node",
                "env": {
                    "ROBOT_ID": "unitree-g1-001",
                    "UNITREE_G1_MUJOCO_SIM": "1",
                    "G1_MUJOCO_SCENE": SCENE_PATH,
                    "G1_MUJOCO_REALTIME": "0",
                    "HEARTBEAT_TIMEOUT_MS": "1500",
                    "STATE_DOWNSAMPLE_HZ": "20",
                    "FSM_POLL_HZ": "0.2",
                    "LOG_LEVEL": "INFO",
                },
                "inputs": {"cmd_request": "zenoh_bridge/cmd_request"},
                "outputs": ["cmd_response", "capabilities", "state", "safety_event"],
            },
        ]
    }
    dataflow_path = tmp_path / "dataflow-mujoco-zenoh.yml"
    dataflow_path.write_text(yaml.safe_dump(dataflow, sort_keys=False))

    profile = {
        "schema": "vendor-spec/1",
        "robot_id": "unitree-g1-001",
        "vendor": "unitree",
        "model": "g1",
        "simulation": True,
        "endpoint": {
            "transport": "zenoh",
            "connect_to": [zenoh_endpoint],
            "key_prefix": "robot/unitree-g1-001",
        },
        "heartbeat_interval_s": 0.3,
        "heartbeat_timeout_s": 1.5,
        "call_timeout_s": 5.0,
        "max_safety_tier": "safe_motion",
    }
    (tmp_path / "g1-mujoco.profile.json").write_text(json.dumps(profile, indent=2))

    host_cfg = {
        "vendor_profiles": ["g1-mujoco.profile.json"],
        "principals": [{"subject": "operator", "token_env": "G1_MCP_TOKEN"}],
        "grants": [
            {
                "principal": "operator",
                "robot_glob": "unitree-g1-*",
                "verb_allow": ["robot.*", "vendor.unitree.g1.*"],
            }
        ],
        "mcp": {
            "transport": "http",
            "host": "127.0.0.1",
            "port": 0,
            "mount_path": "/mcp",
            "allow_rearm": True,
            "keepalive_idle_s": None,
        },
    }
    host_cfg_path = tmp_path / "host.g1.sim.json"
    host_cfg_path.write_text(json.dumps(host_cfg, indent=2))

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["G1_MCP_TOKEN"] = "e2e-g1-secret-token"
    clean_env["G1_MUJOCO_SCENE"] = SCENE_PATH

    dora_log = (tmp_path / "dora.log").open("w")
    dora_proc = subprocess.Popen(
        [DORA_BIN, "run", str(dataflow_path)],
        env=clean_env,
        stdout=dora_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    mcp_proc: subprocess.Popen | None = None
    try:
        mcp_proc = subprocess.Popen(
            [mcp_adapter_bin, "serve", "--config", str(host_cfg_path)],
            env=clean_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        mcp_url = None
        deadline = time.monotonic() + 15.0
        assert mcp_proc.stderr is not None
        while time.monotonic() < deadline:
            line = await asyncio.to_thread(mcp_proc.stderr.readline)
            if not line:
                if mcp_proc.poll() is not None:
                    raise AssertionError(f"mcp-adapter exited early with rc={mcp_proc.returncode}")
                await asyncio.sleep(0.05)
                continue
            line = line.strip()
            if line.startswith("{"):
                payload = json.loads(line)
                if "mcp" in payload:
                    mcp_url = payload["mcp"]
                    break
        assert mcp_url is not None, "mcp-adapter did not announce readiness URL"

        async with httpx.AsyncClient(headers={"Authorization": "Bearer e2e-g1-secret-token"}) as http:
            async with streamable_http_client(mcp_url, http_client=http) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()

                    # 1. Discover unitree-g1-001 online with 25 verbs, latched=True
                    disc_val = None
                    for _ in range(100):
                        res = await session.call_tool("robot_vendor_discover", {})
                        assert res.isError is False
                        robots = res.structuredContent["value"]
                        if robots and robots[0]["online"]:
                            disc_val = robots[0]
                            break
                        await asyncio.sleep(0.1)
                    assert disc_val is not None, f"G1 never came online; dora log:\n{(tmp_path / 'dora.log').read_text()}"
                    assert disc_val["robot_id"] == "unitree-g1-001"
                    assert disc_val["latched"] is True
                    assert len(disc_val["commands"]) == 25

                    # 2. Observe verb allowed while latched
                    fsm = await session.call_tool(
                        "robot_vendor_invoke",
                        {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.fsm.get_id", "params": {}},
                    )
                    assert fsm.isError is False
                    assert fsm.structuredContent["value"]["fsm_id"] == G1FsmId.STAND_UP.value

                    # 3. Motion blocked while latched
                    blocked = await session.call_tool(
                        "robot_vendor_invoke",
                        {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.loco.start", "params": {}},
                    )
                    assert blocked.isError is True
                    assert blocked.structuredContent["error"]["code"] == "STOP_LATCHED"

                    # 4. Rearm clears latch
                    rearm = await session.call_tool(
                        "robot_vendor_rearm",
                        {"robot_id": "unitree-g1-001", "reason": "e2e_rearm"},
                    )
                    assert rearm.isError is False
                    assert rearm.structuredContent["value"]["latched"] is False

                    # 5. full_actuation lowcmd verb MUST be blocked by max_safety_tier="safe_motion"
                    denied_low = await session.call_tool(
                        "robot_vendor_invoke",
                        {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.lowcmd.stand_ready", "params": {}},
                    )
                    assert denied_low.isError is True
                    assert denied_low.structuredContent["error"]["code"] == "SAFETY_TIER_DENIED"

                    # 6. Start + walk + wave hand -> verify real MuJoCo base displacement & arm joint qpos
                    assert (
                        await session.call_tool(
                            "robot_vendor_invoke",
                            {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.loco.start", "params": {}},
                        )
                    ).isError is False
                    assert (
                        await session.call_tool(
                            "robot_vendor_invoke",
                            {
                                "robot_id": "unitree-g1-001",
                                "verb": "vendor.unitree.g1.loco.move",
                                "params": {"vx": 0.35, "vy": 0.0, "vyaw": 0.25},
                            },
                        )
                    ).isError is False
                    assert (
                        await session.call_tool(
                            "robot_vendor_invoke",
                            {
                                "robot_id": "unitree-g1-001",
                                "verb": "vendor.unitree.g1.loco.wave_hand",
                                "params": {"turn_flag": False},
                            },
                        )
                    ).isError is False

                    moved_pose = None
                    arm_q = 0.0
                    for _ in range(40):
                        st = await session.call_tool("robot_vendor_state", {"robot_id": "unitree-g1-001"})
                        assert st.isError is False
                        body = st.structuredContent["value"]["state"] or {}
                        bms = body.get("bms_state") or {}
                        pose = bms.get("sim_base_pose") or {}
                        motors = body.get("motors") or []
                        if len(motors) == 29:
                            arm_q = motors[G1JointIndex.RightShoulderPitch]["q"]
                        if pose.get("x", 0.0) > 0.05 and arm_q < -0.4:
                            moved_pose = pose
                            break
                        await asyncio.sleep(0.05)
                    assert moved_pose is not None, f"G1 MuJoCo pose/arm did not move (arm_q={arm_q})"

                    # 7. E-stop engages Damp (FSM 1), re-latches, and blocks subsequent motion
                    es = await session.call_tool(
                        "robot_vendor_estop",
                        {"robot_id": "unitree-g1-001", "reason": "e2e_estop"},
                    )
                    assert es.isError is False
                    assert es.structuredContent["value"]["latched"] is True

                    fsm_after = await session.call_tool(
                        "robot_vendor_invoke",
                        {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.fsm.get_id", "params": {}},
                    )
                    assert fsm_after.isError is False
                    assert fsm_after.structuredContent["value"]["fsm_id"] == G1FsmId.DAMP.value

                    blocked2 = await session.call_tool(
                        "robot_vendor_invoke",
                        {"robot_id": "unitree-g1-001", "verb": "vendor.unitree.g1.loco.stand_up", "params": {}},
                    )
                    assert blocked2.isError is True
                    assert blocked2.structuredContent["error"]["code"] == "STOP_LATCHED"
                    print(
                        f"\n[G1 E2E MUJOCO PASS] base_pose={moved_pose}, "
                        f"right_shoulder_pitch_q={arm_q:.4f}, post_estop_fsm=DAMP(1)"
                    )
    finally:
        if mcp_proc is not None:
            _terminate_proc(mcp_proc)
        _terminate_proc(dora_proc)
        dora_log.close()
