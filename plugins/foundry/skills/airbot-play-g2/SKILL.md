---
name: airbot-play-g2
description: >-
  AIRBOT Play six-axis arm with the G2 two-finger gripper in MuJoCo, as a
  single-arm model or a dual-arm tabletop setup: on-demand MJCF asset
  resolution with SHA-256 verification, standard tabletop layout / camera /
  lighting defaults, a robot adapter (joint indices, gripper opening, TCP IK),
  and a cube-grasp probe. Use when simulating or composing tasks for AIRBOT
  Play + G2. Don't use for hardware bring-up or other robots.
metadata:
  publisher: marcos
---

# AIRBOT Play + G2 (`airbot_play_g2`)

Robot capability skill for the AIRBOT Play arm with the G2 two-finger gripper.
Two MJCF variants ship in the same asset bundle and share the same 34 STLs:

- `single`: `airbot_play_g2.xml`, one arm at the origin.
- `dual`: `airbot_dual.xml`, left/right arms mounted at `(0, ±0.2785, 0.0049)`
  with their wrist cameras and a world ZED camera; table top is `z = 0`.

The asset lives outside the plugin tree at `assets/airbot_play_g2` in the
repository and is fetched into a local cache on first use, with every file
verified against `references/provenance.json` (SHA-256).

## Asset loading

```python
import sys
sys.path.insert(0, "<plugin>/skills/airbot-play-g2/scripts")
from airbot_mjcf import resolve_airbot_xml

xml_path = resolve_airbot_xml()          # single -> cached, hash-verified airbot_play_g2.xml
xml_path = resolve_airbot_xml("dual")    # dual   -> cached, hash-verified airbot_dual.xml
```

- Default cache: `$XDG_CACHE_HOME/foundry/assets/airbot_play_g2` or
  `~/.cache/foundry/assets/airbot_play_g2`.
- Overrides: `FOUNDRY_ASSET_CACHE` (cache root), `FOUNDRY_ASSET_BASE_URL`
  (base URL, e.g. a local `file://` mirror), `FOUNDRY_ASSET_REVISION`.
- Any mishash or download failure raises; files are never used unverified.

## Default tabletop scene

`references/scene-defaults.json` is the standard one-line-task tabletop
convention. Use it before placing task objects instead of improvising a
layout: the robot bases sit near the table's rear edge (never centred on the
table), the workspace is in front of the bases, and a fixed third-person
camera plus bright key/fill lights are added.

**Tables / support surfaces must come from real assets**: retrieve the table
with `asset-intake` from Robosuite or SimReady and place it according to the
declarative contract below (top surface at `top_z`, footprint covering the
contract bounds). Never hand-build a box or primitive tabletop. This module
never creates or replaces table geometry; its `table` entry is placement
metadata only.

| Variant | Base positions (m) | Table placement contract (m) | Workspace (m) |
| --- | --- | --- | --- |
| `single` | `base_link` at `(0, 0, 0)` | `asset-intake` table: top z `0.0`, bounds x `[-0.05, 0.75]`, y `[-0.40, 0.40]`, z `[-0.04, 0.0]` | x `[0.15, 0.70]`, y `[-0.25, 0.25]`, z `[0.0, 0.35]` |
| `dual` | `left_base_link` at `(0, 0.2785, 0.0049)`, `right_base_link` at `(0, -0.2785, 0.0049)` | `asset-intake` table: top z `0.0`, bounds x `[-0.05, 0.75]`, y `[-0.55, 0.55]`, z `[-0.04, 0.0]` | x `[0.15, 0.70]`, y `[-0.42, 0.42]`, z `[0.0, 0.35]` |

```python
from airbot_scene_defaults import apply_scene_defaults

spec = robot_spec("single")                  # or "dual"
layout = apply_scene_defaults(spec, "single")
model = spec.compile()                       # scene_cam + lights only; no table geom
```

- **Table/base:** retrieve a real Robosuite/SimReady table via `asset-intake`
  and align its top surface to `table.top_z` within the contract `bounds`.
  The bases are at the rear edge (`x = 0`, table rear at `x = -0.05`), leaving
  the reachable workspace in front of them. Never shift the table to centre
  the bases, place the bases in the middle of the table, or create a synthetic
  box tabletop.
- **Camera:** `scene_cam` uses world `+Z` up, `fovy = 50`; `single` is at
  `(0.10, -1.00, 0.80)` looking at `(0.33, 0.0, 0.08)`, `dual` is at
  `(-0.10, -1.10, 1.20)` looking at `(0.33, 0.0, 0.08)`. This frames the
  table/workspace and both arms; a 10 cm upright object covers >= 22 px at
  640x480. Keep objects inside the workspace and do not pull the camera farther
  back.
- **Lighting:** directional `scene_key_light` (`diffuse [0.85, 0.85, 0.85]`,
  direction `[-0.2, 0.25, -1.0]`) and `scene_fill_light` (`diffuse
  [0.45, 0.48, 0.52]`, direction `[0.25, -0.25, -1.0]`). Keep both lights (or
  equivalent brightness) so rendered scenes are not dark.
- **Per-task tuning:** copy the variant dict from
  `references/scene-defaults.json`, adjust values (e.g. workspace or table
  placement bounds for the retrieved real asset), and pass
  `apply_scene_defaults(spec, "single", layout=custom)`. Existing `scene_cam`
  and light names are left untouched, and no table geometry is ever added or
  replaced, so it is safe to call after composing task assets.

## Files

| File | Purpose |
| --- | --- |
| `scripts/airbot_mjcf.py` | On-demand fetch + SHA-256 verification of the MJCF bundle |
| `scripts/airbot_robot.py` | `robot_spec(variant)` and `Robot`/`Arm`: joint/actuator indices, TCP site, finger pads, `opening(data)`, `ik(position, rotation, start)`, ready pose |
| `scripts/airbot_scene_defaults.py` | `load_scene_defaults`, `look_at_xyaxes`, `apply_scene_defaults`: validate the declarative table contract and attach `scene_cam` + lights to an `MjSpec` (never creates table geometry) |
| `scripts/grasp_probe.py` | Cube-grasp probe (`build_model`, `run_seed`, `run_dual_seed`) |
| `scripts/test_airbot_play_g2.py` | Regression tests for both assets, the adapter and the probe |
| `scripts/test_airbot_scene_defaults.py` | Pytest checks for table placement contract, no table geom creation, camera framing and lighting defaults |
| `references/scene-defaults.json` | Per-variant base/workspace ranges, declarative table placement contract, `scene_cam` and light parameters |
| `references/provenance.json` | SHA-256 of both XMLs and all 34 STL meshes + source metadata |
| `references/NOTICE.md` | Source, license (Apache-2.0), local modifications |

## Robot adapter

```python
from airbot_robot import Robot, robot_spec

model = robot_spec().compile()        # or robot_spec("dual"); or attach it to your own MjSpec scene
robot = Robot(model)
data, scene = ..., ...                # your task's initial MjData
robot.initialize(data)                # moves every arm to its ready pose, gripper open
arm = robot.arm()                     # single: the only arm (legacy attributes also work on robot)
# dual: arm = robot.arm("left") / robot.arm("right"), or iterate robot.arms
width = arm.opening(data)             # net inner jaw clearance along TCP X (m)
q, residual = arm.ik(target_pos, arm.rotation, data.qpos)
```

- Naming: single uses `joint1..6`, `gripper`, `tcp`, `g2_left_joint` /
  `g2_right_joint`; dual prefixes everything with `left_` / `right_`
  (`left_joint1`, `left_gripper`, `left_tcp`, `left_g2_left_joint`, ...).
- Single keeps the legacy interface: `robot.q`, `robot.tcp`, `robot.opening(data)`,
  `robot.ik(...)` etc. delegate to the single arm. Dual requires `robot.arm(name)`.
- TCP frame: `tcp` site on `g2_base_link`, local offset `0 0 0.145` m; X is the
  jaw-closing axis, Z is the approach axis. `arm.rotation = diag([-1, 1, -1])`
  gives a top-down TCP frame (z down, x jaw-closing).
- Gripper control: `open_ctrl = 0.072` / `close_ctrl = 0.0` from
  `actuator_ctrlrange`; the two finger joints `g2_left_joint` / `g2_right_joint`
  are mimic-linked by an equality constraint; joint limits for the arm are
  `arm.limits`.
- Ready pose: the `ready` keyframe holds `READY_Q` +
  `GRIP_OPEN/2` fingers per arm. Single `initialize` still solves the S0 home
  above the can position `(0.30, 0, 0.179)`; dual `initialize` uses the
  keyframe ready pose (TCP ≈ `(0.30, ±0.28, 0.127)`).
- MJCF fixes baked into both assets: elliptic cone with `impratio=10`, G2
  collision meshes enabled with `condim=4`, friction `1 0.005 0.0001`,
  two-finger self-contact excluded, `tcp` site(s) + `ready` keyframe. Dual
  keeps the source dual model's arm/camera collision meshes enabled; the
  single asset enables only the three G2 collision meshes.

## Probe (not a judge)

`run_seed(model, seed)` (single) and `run_dual_seed(model, seed)` (dual; build
the scene with `build_model(variant="dual")`) run a top-down grasp/lift/carry
sequence and return geometric diagnostics (`held`, `cube_z`, `cube_tcp_dist`,
...). The `held` flag is a probe check for comparing runs only — **it is not a
task success judge**.

## Tests

```bash
python -m pytest -q scripts/test_airbot_scene_defaults.py
python scripts/test_airbot_play_g2.py -v
```
