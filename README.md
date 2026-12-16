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
| `DDS_NETWORK_INTERFACE` | `""` | Optional NIC name (e.g. `eno1`); empty = auto. With `UNITREE_G1_RNC1=1` and `UNITREE_G1_BACKEND=hardware` it must name an existing NIC, otherwise the driver opens no DDS and reports FAULT. |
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

## G1 23-DOF and Dex1-1 XR streaming

Set `G1_MUJOCO_SCENE` to Unitree's `unitree_robots/g1/scene_23dof.xml`, activate
the Python environment with the node, its `sim` extra, and ARP SDK installed,
then run `dora run examples/dataflow-g1-23dof-xr-sim.yml`. The example runs the
headset-free XR source at 50 Hz. The active ARP controller calls
`vendor.unitree.g1.loco.stand_up` and then `vendor.unitree.g1.teleop.enable`
with `{"mode":"lowcmd_sim","watchdog_timeout_ms":100,"max_delta_rad_per_tick":0.08}`.
Use `arm_sdk` on the real G1 with standalone left and right Dex1-1 V1 grippers.
Both teleop verbs advertise the `full_actuation` safety tier.
`watchdog_timeout_ms` accepts integers from 10 to 250 and defaults to 100.
Stale actions and missing telemetry freeze the guarded targets. A continuous
telemetry dropout escalates to Damp after 1.5 seconds while teleop owns the
stream. The wrist workspace is pelvis-relative and spans X −0.09 to 0.34 m,
Y −0.40 to 0.40 m, and Z −0.03 to 0.45 m (no arm pose reaches below about
−7 mm). Each wrist is judged on its own, against the box grown to contain where
its command is now: a wrist outside may stay or move inward, never further out,
and one wrist never holds back the other arm's step. An arm the box held then
catches up with its target at 0.3 rad/s per joint, the gate's approach rate,
before it follows at the slew limit again. Both limits are rates: a step spends
the time since the last write to the arm (hold writes included), capped at one
20 ms tick, so commands bunched up after a stall never move an arm faster. In
RNC/1 mode the overlay's ramp-in and hand-back ramp-out are paced the same way.

`vendor.unitree.g1.teleop.disable` holds the last guarded pose in simulation.
On hardware it holds the grippers and releases the arm overlay over about
0.5 seconds, then republishes zero overlay weight. A new enable or a direct
lowcmd command can proceed once the overlay release completes. An emergency
stop or controller release disengages the overlay immediately.

Run XR inside a Dora graph with `python -m unitree_g1_node.xr_teleop.node` and
a `tick` input connected to `dora/timer/millis/20`. Set `--source` to one of
`mock`, `keyboard`, `recorded`, or `xr_teleoperate`.

- `mock` accepts `--scenario lost|clamp|gesture`.
- `keyboard` accepts terminal keystrokes or UTF-8 strings on the `keyboard`
  input. W/S and I/K move the arms, C/O close and open the left gripper,
  N emits a navigation gesture, and Space stops.
- `recorded --recording trace.jsonl` replays one JSON object per line using
  `capture_monotonic_ns`, `tracking_state`, `action_joint`, and
  `xr_pose_keypoints`. Optional `gesture` fields are `name`, `hand`,
  `confidence`, and `direction`.
- `xr_teleoperate` uses [Unitree TeleVuer](https://github.com/unitreerobotics/televuer)
  for WebXR hand tracking. Install TeleVuer and configure its TLS certificate
  and key. Pass `--calibration calibration.yml` to load and persist the
  source's neutral pose. Calibrate while the headset and both wrists are
  tracked. Calibration uses the headset's yaw and the tracking space's
  gravity axis.

Calibrate by sending `{"cmd":"calibrate_xr","source_id":"xr_teleoperate"}`
to the XR node's `recorder_cmd` input, or install the `xr` extra and pass
`--device-id` to subscribe to `dorobot/{device_id}/recorder/cmd` over Zenoh.
Synchronize UTC clocks across hosts so the robot can check action age. The
receiver accepts up to 50 ms of future skew and counts those frames as age zero.
Both `tracking_status.ts_ns` values use UTC nanoseconds. The robot node's
`tracking_status` reports the actuator safety state. The XR node reports
tracking and calibration at the source. The `imu_state` quaternion uses
`[w, x, y, z]` order.

Three consecutive two-palm observations with confidence of at least 0.8
freeze XR teleop, release the hardware arm overlay, and call `StopMove`
while keeping the standing controller active. Recalibrate the XR source
and enable teleop again before resuming. Use `robot.estop` for a full Damp stop.
