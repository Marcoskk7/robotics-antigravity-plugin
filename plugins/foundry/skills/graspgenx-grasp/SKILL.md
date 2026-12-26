---
name: graspgenx-grasp
description: >-
  Thin ZMQ client for a deployed GraspGenX 6-DOF grasp-generation service.
  Use for grasp candidate sampling in manipulation tasks (pick, door-handle
  pull, dexterous grasp, ...): check status(), then infer complete (K, 4, 4)
  gripper-base poses with confidence scores for a point cloud and gripper
  name (airbot_g2). If the service is not configured or unreachable, prompt
  the user once how to configure it and fall back to the task's existing
  grasp strategy. Don't use for installing, training or serving GraspGenX.
metadata:
  publisher: marcos
---

# GraspGenX Grasp Sampling (thin ZMQ client)

This skill is a thin Python client for a **deployed** GraspGenX server. The
GPU model and weights stay on the server; this side needs only `pyzmq`,
`msgpack`, `msgpack-numpy` and `numpy` (no torch, no checkpoint download).

## Quick use

```python
import sys
sys.path.insert(0, "<plugin>/skills/graspgenx-grasp/scripts")
import graspgenx_client as gg

st = gg.status()                 # short (1.5 s) health probe, never raises
if not st.reachable:
    print(st.message)            # tell the user once how to configure (see below)
    # ... continue with the task's existing grasp strategy; do not block
else:
    grasps, conf = gg.infer(pc_m, gripper_name="airbot_g2", num_grasps=1000)
```

- `pc_m`: `(N, 3)` points in **metres** (e.g. object mesh surface samples or
  segmented points). The returned grasps are in the **same frame** as the input.
- `grasps`: `(K, 4, 4)` float32; each is the **gripper-base pose** with `+Z`
  along the approach direction (finger length) and `+X` along the closing
  direction. `conf`: `(K,)` float32, higher is better.
- `num_grasps=1000` with `topk_num_grasps=None` (default) returns every
  generated grasp up to `num_grasps`, sorted by confidence. Do **not** pass
  `topk_num_grasps=-1` to mean "all": the server falls back to 100 for that.
  Pass `grasp_threshold=0.7` (or slice `conf`) to keep strong candidates.
- For AIRBOT Play + G2 (`airbot_g2`), the plugin's `tcp` site is `0.145 m`
  along the gripper-base `+Z` with the same axes:
  `T_tcp = T_grasp @ translate(0, 0, 0.145)` (see `airbot-play-g2`). Apply the
  matching gripper-to-TCP transform before IK / motion planning.
- Confidence is **not** executability. Candidates still need the task's IK,
  collision and (when collecting data) simulation checks; in a can probe,
  several high-confidence side grasps pushed or knocked the can over.

## Configuration

Nothing is assumed by default (no implicit `localhost:5556`). The client reads:

1. environment variables `GRASPGENX_HOST` and `GRASPGENX_PORT` (same names as
   GraspGenX's official MCP bridge; both must be set), then
2. `$XDG_CONFIG_HOME/graspgenx/config.json` (default
   `~/.config/graspgenx/config.json`):

```json
{"host": "127.0.0.1", "port": 5566}
```

When neither is present (or the config is invalid), `status()` returns
`configured=False` with a message naming the exact path/variables. Tell the
user once how to configure it (do not guess an address); then fall back to the
task's existing grasp strategy. A configured-but-unreachable service
(`reachable=False`) follows the same fallback.

The address is on the machine where the client runs. The lab30 server listens
on `127.0.0.1:5556`, so from a Mac use an SSH tunnel and point the config at
the local end:

```bash
ssh -N -L 5566:127.0.0.1:5556 lab30-jump
# then config: {"host": "127.0.0.1", "port": 5566}
```

## Files

| File | Purpose |
| --- | --- |
| `scripts/graspgenx_client.py` | `status()`, `infer(point_cloud, gripper_name, ...)`, `load_connection()`, `config_path()`; CLI `python graspgenx_client.py status` prints the `Status` JSON |
| `scripts/test_graspgenx_client.py` | Offline unit tests (config precedence, fake ZMQ server round-trip, error/timeout paths) |
| `references/zmq-protocol.md` | Wire actions and reply shapes, grasp frame, lab30 deployment path/start command |
| `references/airbot_g2_config.json` | User-reviewed AIRBOT G2 gripper config snapshot (sweep volumes, joints, type) |

## Tests

```bash
cd <plugin>/skills/graspgenx-grasp
uv run --no-project --with pyzmq --with msgpack --with msgpack-numpy --with numpy \
    python scripts/test_graspgenx_client.py -v
```

Requirements: `pyzmq`, `msgpack`, `msgpack-numpy`, `numpy`. No GPU, model
weights, or GraspGenX install is needed for the client or its tests.
