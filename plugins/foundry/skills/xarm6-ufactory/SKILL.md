---
name: xarm6-ufactory
description: >-
  xArm6 six-axis arm with the UFACTORY xArm Gripper in MuJoCo, as a single-arm
  model or a dual-arm table/stand setup: on-demand MJCF asset resolution with
  SHA-256 verification and a robot adapter (joint indices, gripper opening, TCP
  IK). Use when simulating or composing tasks for xArm6 + UFACTORY gripper.
  Don't use for hardware bring-up or other robots.
metadata:
  publisher: foundry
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

## Files

| File | Purpose |
| --- | --- |
| `scripts/xarm_mjcf.py` | On-demand fetch + SHA-256 verification of the single/dual MJCF bundle |
| `scripts/xarm_robot.py` | `robot_spec(variant)` and `Robot`/`Arm`: joint/actuator indices, TCP site, finger pads, `opening(data)`, `ik(position, rotation, start)`, ready pose |
| `scripts/grasp_probe.py` | Optional dev smoke check; not a task template |
| `scripts/build_xarm_mjcf.py` | Regenerates `assets/xarm6_ufactory` from the FYP URDF + Menagerie gripper (needs local sources; not needed at runtime) |
| `scripts/test_xarm6_ufactory.py` | Regression tests for both assets, the adapter and the smoke check |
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
python scripts/test_xarm6_ufactory.py -v
```
