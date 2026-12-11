# unitree-g1-dora-node

Unitree G1 humanoid vendor adapter for [Dora 1.0/1.1](https://github.com/dora-rs/dora) and [ARP SDK](https://github.com/dorobot-org/arp-sdk), conforming to `SPEC-VENDOR-NODE-V1` (`vendor-spec/1`).

Exposes 4 common verbs + 21 Unitree G1 verbs (`loco.*`, `fsm.*`, `motion_switcher.*`, `audio.*`, `lowcmd.*`) over the standard JSON wire envelope (`cmd_request`, `cmd_response`, `capabilities`, `state`, `safety_event`) with three backends:
1. **Real hardware (`unitree_sdk2_python` over CycloneDDS)** — `LocoClient`, `MotionSwitcherClient`, `rt/lowstate`, and 500 Hz `rt/lowcmd`.
2. **MuJoCo 29-DOF physics simulation (`UNITREE_G1_MUJOCO_SIM=1`)** — drives the official [`unitreerobotics/unitree_mujoco`](https://github.com/unitreerobotics/unitree_mujoco) `unitree_robots/g1/scene_29dof.xml` model (loaded externally via `G1_MUJOCO_SCENE`), supporting both high-level `loco.*` and low-level `lowcmd.*` verbs.
3. **Offline fake backend (`UNITREE_G1_DISABLE_DDS=1`)** — zero-dependency unit testing and conformance runs.

## Quick Start: MuJoCo 3D Simulation + ARP MCP Host

```bash
# 1. Sparse-clone the official Unitree G1 29-DOF MJCF assets (external, read-only)
git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco.git /tmp/unitree_mujoco
git -C /tmp/unitree_mujoco sparse-checkout set unitree_robots/g1

# 2. Install unitree-g1-dora-node[sim] alongside arp-sdk, robot-gateway, and mcp-adapter
pip install -e ".[sim]"

# 3. Start the Dora 1.1 dataflow (Unitree G1 MuJoCo node <-> ARP Zenoh bridge)
export G1_MUJOCO_SCENE=/tmp/unitree_mujoco/unitree_robots/g1/scene_29dof.xml
export G1_MUJOCO_VIEWER=1   # omit for headless simulation
dora run examples/dataflow-mujoco-zenoh.yml

# 4. In a second terminal, start ARP's loopback MCP host
G1_MCP_TOKEN=dev-token mcp-adapter serve --config examples/host.g1.sim.json
```

The MCP host starts **fail-closed** (`latched=true`) and enforces per-verb `safety_tier` ceilings (`observe` < `safe_motion` < `full_actuation`):
- `loco.*` verbs are `safe_motion` (allowed after `robot_vendor_rearm` under `max_safety_tier: "safe_motion"`).
- `lowcmd.*` direct actuator verbs are `full_actuation` (blocked with `SAFETY_TIER_DENIED` unless a profile explicitly opts into `max_safety_tier: "full_actuation"`).
- `robot_vendor_estop` bypasses rate limits and latch, immediately engaging `LocoClient.Damp()` (FSM 1).

## Standalone Modes

```bash
# Pure Dora standalone dataflow (offline DDS-disabled mode)
UNITREE_G1_DISABLE_DDS=1 dora run examples/dataflow-standalone.yml

# Mode C: importable types without Dora or DDS
python examples/client_only.py
```

## Configuration

| Env var | Default | Description |
| --- | --- | --- |
| `ROBOT_ID` | *(required)* | Instance ID used for `target` routing per SPEC-V1 §6.1. |
| `HEARTBEAT_TIMEOUT_MS` | `500` | Deadman watchdog timeout in milliseconds (`0` disables). |
| `DDS_DOMAIN_ID` | `0` | CycloneDDS domain ID for real G1 hardware. |
| `DDS_NETWORK_INTERFACE` | `""` | Optional NIC name (e.g. `eno1`); empty = auto. |
| `STATE_DOWNSAMPLE_HZ` | `50` | Max publish rate for `robot.state` (`lowstate`) stream. |
| `FSM_POLL_HZ` | `5` | Poll rate for `robot.state.fsm` stream. |
| `UNITREE_G1_MUJOCO_SIM` | `0` | Set `1` to enable the in-process 29-DOF `MujocoG1Sim` backend. |
| `G1_MUJOCO_SCENE` | *(empty)* | Path to `unitree_mujoco/unitree_robots/g1/scene_29dof.xml` when `UNITREE_G1_MUJOCO_SIM=1`. |
| `G1_MUJOCO_VIEWER` | `0` | Set `1` to open the interactive 3D MuJoCo viewer. |
| `UNITREE_G1_DISABLE_DDS` | `0` | Set `1` to run with offline in-memory SDK fakes. |

## Testing

```bash
# Offline unit suite (zero hardware or MuJoCo assets required)
pytest tests/

# Full suite including 29-DOF MuJoCo physics + 3-process Dora/Zenoh/MCP E2E
G1_MUJOCO_SCENE=/tmp/unitree_mujoco/unitree_robots/g1/scene_29dof.xml pytest tests/ -v
```

See [docs/sim-setup-mujoco.md](docs/sim-setup-mujoco.md) for optional external `unitree_mujoco` DDS simulator keyframe patches.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
