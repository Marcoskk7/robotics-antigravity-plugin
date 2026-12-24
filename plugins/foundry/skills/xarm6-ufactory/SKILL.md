---
name: xarm6-ufactory
description: >-
  xArm6 six-axis arm with the UFACTORY xArm Gripper in MuJoCo, as a single-arm
  model or a dual-arm table/stand setup: on-demand MJCF asset resolution with
  SHA-256 verification, standard tabletop layout / camera / lighting defaults,
  and a robot adapter (joint indices, gripper opening, TCP IK). Use when
  simulating or composing tasks for xArm6 + UFACTORY gripper. Don't use for
  hardware bring-up or other robots.
metadata:
  publisher: marcos
---

# xArm6 + UFACTORY xArm Gripper (`xarm6-ufactory`)

Robot capability skill for the xArm6 arm with the community-standard UFACTORY
xArm Gripper (two-finger linkage gripper, same model as Menagerie
`ufactory_xarm7/hand.xml`). Two MJCF variants are shipped:

- `single`: arm + gripper only, mounted at the world origin (add your own table).
- `dual`: table + stand + left/right arms, ready for bimanual tasks.

It does not ship meshes in the plugin tree: the asset lives at
`assets/xarm6_ufactory` in the repository and is fetched into a local cache on
first use, with every file verified against `references/provenance.json`
(SHA-256).

## Asset loading

```python
import sys
sys.path.insert(0, "<plugin>/skills/xarm6-ufactory/scripts")
from xarm_mjcf import resolve_xarm_xml

xml_path = resolve_xarm_xml("single")   # or "dual"
```

- Default cache: `$XDG_CACHE_HOME/foundry/assets/xarm6_ufactory` or
  `~/.cache/foundry/assets/xarm6_ufactory`.
- Overrides: `FOUNDRY_ASSET_CACHE` (cache root), `FOUNDRY_ASSET_BASE_URL`
  (base URL, e.g. a local `file://.../assets/xarm6_ufactory` mirror while
  developing), `FOUNDRY_ASSET_REVISION`.
- Any mishash or download failure raises; files are never used unverified.

## Default tabletop scene

`references/scene-defaults.json` is the standard one-line-task tabletop
convention. Use it before placing task objects instead of improvising a
layout: the robot sits near the table's rear edge (never centred on the
table), the workspace is in front of it, and a fixed third-person camera plus
bright key/fill lights are added.

**Tables / support surfaces must come from real assets**: for `single`,
retrieve the table with `asset-intake` from Robosuite or SimReady and place it
according to the declarative contract below (top surface at `top_z`, footprint
covering the contract bounds); for `dual`, verify/use the model's own table
and never add or replace it. Never hand-build a box or primitive tabletop.
This module never creates or replaces table geometry; its `table` entry is
placement metadata only.

| Variant | Base positions (m) | Table placement contract (m) | Workspace (m) |
| --- | --- | --- | --- |
| `single` | `link_base` at `(0, 0, 0)` | `asset-intake` table: top z `0.0`, bounds x `[-0.05, 0.75]`, y `[-0.40, 0.40]`, z `[-0.04, 0.0]` | x `[0.15, 0.65]`, y `[-0.30, 0.30]`, z `[0.0, 0.35]` |
| `dual` | `stand_link` at `(-0.3375, 0.0125, 0.706)`; arm bases `left_link_base` `(-0.3374, 0.0676, 1.083)`, `right_link_base` `(-0.3374, -0.0424, 1.083)` | model-provided table (do not add/replace): top z `0.706`, bounds x `[-0.50, 0.50]`, y `[-0.75, 0.75]`, z `[0.0, 0.706]` | x `[0.05, 0.45]`, y `[-0.32, 0.32]`, z `[0.706, 1.00]` |

```python
from xarm_scene_defaults import apply_scene_defaults

spec = robot_spec("single")                  # or "dual"
layout = apply_scene_defaults(spec, "single")
model = spec.compile()                       # scene_cam + lights only; no table geom
```

- **Table/base:** for `single`, retrieve a real Robosuite/SimReady table via
  `asset-intake` and align its top surface to `table.top_z` within the
  contract `bounds`; its base sits at the rear edge (`x = 0`, table rear at
  `x = -0.05`). For `dual`, use the model's built-in table only: it already
  spans the contract bounds, and the stand sits near its rear edge
  (`x = -0.50`). Never shift the table to centre the robot, place the base in
  the middle of the table, add another table, or create a synthetic box
  tabletop.
- **Camera:** `scene_cam` uses world `+Z` up, `fovy = 50`; `single` is at
  `(0.10, -1.00, 0.80)` looking at `(0.33, 0.0, 0.08)`, `dual` is at
  `(0.40, -1.20, 1.70)` looking at `(0.10, 0.0, 0.82)`. This frames the
  workspace and both arms of the dual setup; a 10 cm upright object covers
  >= 22 px at 640x480. Keep objects inside the workspace and do not pull the
  camera farther back.
- **Lighting:** directional `scene_key_light` (`diffuse [0.85, 0.85, 0.85]`,
  direction `[-0.2, 0.25, -1.0]`) and `scene_fill_light` (`diffuse
  [0.45, 0.48, 0.52]`, direction `[0.25, -0.25, -1.0]`), positioned above the
  table (dual lights raised to `z = 2.5` / `z = 2.2` for the `0.706` table).
  Keep both lights (or equivalent brightness) so rendered scenes are not dark.
- **Per-task tuning:** copy the variant dict from
  `references/scene-defaults.json`, adjust values (e.g. workspace or table
  placement bounds for the retrieved real asset), and pass
  `apply_scene_defaults(spec, "single", layout=custom)`. Existing `scene_cam`
  and light names are left untouched, and no table geometry is ever added or
  replaced, so it is safe to call after composing task assets.

## Files

| File | Purpose |
| --- | --- |
| `scripts/xarm_mjcf.py` | On-demand fetch + SHA-256 verification of the single/dual MJCF bundle |
| `scripts/xarm_robot.py` | `robot_spec(variant)` and `Robot`/`Arm`: joint/actuator indices, TCP site, finger pads, `opening(data)`, `ik(position, rotation, start)`, ready pose |
| `scripts/xarm_scene_defaults.py` | `load_scene_defaults`, `look_at_xyaxes`, `apply_scene_defaults`: validate the declarative table contract and attach `scene_cam` + lights to an `MjSpec` (never creates table geometry) |
| `scripts/grasp_probe.py` | Optional dev smoke check; not a task template |
| `scripts/build_xarm_mjcf.py` | Regenerates `assets/xarm6_ufactory` from the FYP URDF + Menagerie gripper (needs local sources; not needed at runtime) |
| `scripts/test_xarm6_ufactory.py` | Regression tests for both assets, the adapter and the smoke check |
| `scripts/test_xarm_scene_defaults.py` | Pytest checks for table placement contract, no table geom creation, camera framing and lighting defaults |
| `references/scene-defaults.json` | Per-variant base/workspace ranges, declarative table placement contract, `scene_cam` and light parameters |
| `references/provenance.json` | SHA-256 of both XMLs, LICENSE, SOURCE_package.xml and all 25 STL meshes + source metadata |
| `references/NOTICE.md` | Sources, license (BSD-3-Clause), local modifications |

## Robot adapter

```python
from xarm_robot import Robot, robot_spec

model = robot_spec("single").compile()       # or "dual"; or attach to your own MjSpec scene
robot = Robot(model)
data, scene = ..., ...                       # your task's initial MjData
robot.initialize(data)                       # moves every arm to its ready pose, gripper open
arm = robot.arm()                            # single: the only arm
# dual: arm = robot.arm("left") / robot.arm("right"), or iterate robot.arms
width = arm.opening(data)                    # net inner pad clearance along TCP Y (m)
q, residual = arm.ik(target_pos, arm.rotation, data.qpos)
```

- Naming: single uses `joint1..6`, `gripper`, `tcp`, `left_/right_finger_pad_*`;
  dual prefixes everything with `left_` / `right_` (`left_joint1`, `left_gripper`,
  `left_tcp`, `left_left_finger_pad_1`, ...).
- TCP frame: `tcp` site on the gripper base body, local offset `0 0 0.172` m
  (Menagerie `link_tcp`). Z is the approach axis, Y is the finger opening axis.
  Note the site sits at the **fingertip end**: the closing pads are centred
  ~1.7 cm (closed) to ~3 cm (open) behind the TCP along +Z, so grasp targets
  usually go slightly deeper than the TCP-at-object-centre.
- `arm.rotation = diag([-1, 1, -1])` gives a top-down TCP frame (z down, y
  opening direction); use `grasp_probe.target_rotation(yaw)` to align the
  fingers with a yawed cube.
- Gripper control is the Menagerie actuator range: `open_ctrl = 0` (open gap
  ~89 mm), `close_ctrl = 255` (pads closed); `arm.limits` are the arm joint
  limits widened by 1 cm.
- Ready pose: `ready` keyframe. Single TCP is `(0.30, 0, 0.30)`; dual TCPs are
  `(0.18, ±0.16, 0.86)` with the table top at `z = 0.706`.
- MJCF adaptation: URDF links/joints/inertials and convex-hull collisions
  converted directly; UFACTORY gripper subtree, pad boxes, contact excludes,
  tendon, equalities and actuator taken from Menagerie `ufactory_xarm7/hand.xml`;
  Menagerie-style position actuators on the arm; elliptic friction cone with
  `impratio=10` (same tuning as `airbot-play-g2`, needed to stop grasp creep).

## Smoke check

`scripts/grasp_probe.py` is an optional end-to-end smoke check kept from asset
bring-up (top-down cube lift, single or dual); its geometric `held` flag is a
**probe check, not a task success judge**. Real tasks should compose their own
scene with the adapter above.

## Tests

```bash
python -m pytest -q scripts/test_xarm_scene_defaults.py
python scripts/test_xarm6_ufactory.py -v
```
