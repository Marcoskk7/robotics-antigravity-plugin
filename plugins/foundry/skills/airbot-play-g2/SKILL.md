---
name: airbot-play-g2
description: >-
  AIRBOT Play six-axis arm with the G2 two-finger gripper in MuJoCo: on-demand
  MJCF asset resolution with SHA-256 verification, a robot adapter (joint
  indices, gripper opening, TCP IK), and a cube-grasp probe. Use when
  simulating or composing tasks for AIRBOT Play + G2. Don't use for hardware
  bring-up or other robots.
metadata:
  publisher: foundry
---

# AIRBOT Play + G2 (`airbot_play_g2`)

Robot capability skill for the AIRBOT Play arm with the G2 two-finger gripper.
It does not ship meshes: the asset lives outside the plugin tree at
`assets/airbot_play_g2` in the repository and is fetched into a local cache on
first use, with every file verified against `references/provenance.json`
(SHA-256).

## Asset loading

```python
import sys
sys.path.insert(0, "<plugin>/skills/airbot-play-g2/scripts")
from airbot_mjcf import resolve_airbot_xml

xml_path = resolve_airbot_xml()   # -> cached, hash-verified airbot_play_g2.xml
```

- Default cache: `$XDG_CACHE_HOME/foundry/assets/airbot_play_g2` or
  `~/.cache/foundry/assets/airbot_play_g2`.
- Overrides: `FOUNDRY_ASSET_CACHE` (cache root), `FOUNDRY_ASSET_BASE_URL`
  (base URL, e.g. a local `file://` mirror), `FOUNDRY_ASSET_REVISION`.
- Any mishash or download failure raises; files are never used unverified.

## Files

| File | Purpose |
| --- | --- |
| `scripts/airbot_mjcf.py` | On-demand fetch + SHA-256 verification of the MJCF bundle |
| `scripts/airbot_robot.py` | `robot_spec()` and `Robot`: joint/actuator indices, TCP site, finger pads, `opening(data)`, `ik(position, rotation, start)`, ready pose |
| `scripts/grasp_probe.py` | Cube-grasp probe reproducing S0 motion (`build_model`, `run_seed`) |
| `scripts/test_airbot_play_g2.py` | Regression tests for the four MJCF fixes |
| `references/provenance.json` | SHA-256 of the XML and all 34 STL meshes + source metadata |
| `references/NOTICE.md` | Source, license (Apache-2.0), local modifications |

## Robot adapter

```python
from airbot_robot import Robot, robot_spec

model = robot_spec().compile()        # or attach it to your own MjSpec scene
robot = Robot(model)
data, scene = ..., ...                # your task's initial MjData
robot.initialize(data)                # moves to home/ready pose
width = robot.opening(data)           # net inner jaw clearance along TCP X
q, residual = robot.ik(target_pos, robot.rotation, data.qpos)
```

- TCP frame: `tcp` site on `g2_base_link`, local offset `0 0 0.145` m; X is the
  jaw-closing axis, Z is the approach axis.
- `Robot.rotation = diag([-1, 1, -1])` gives a top-down TCP frame (z down, y
  opening direction).
- Gripper control: `open_ctrl` / `close_ctrl` from `actuator_ctrlrange`; joint
  limits for the arm are `robot.limits`.
- Four local MJCF fixes are baked into the asset: G2 collision meshes enabled,
  two-finger self-contact excluded, `tcp` site + `ready` keyframe, elliptic
  cone with tuned contact (`impratio=10`, `condim=4`, friction `1 0.005 0.0001`).

## Probe (not a judge)

`run_seed(model, seed)` runs a top-down grasp/move sequence and returns
geometric diagnostics (`held`, `cube_z`, `cube_tcp_dist`, ...). The `held`
flag is a probe check for comparing runs only — **it is not a task success
judge**.

## Tests

```bash
python scripts/test_airbot_play_g2.py -v
```
