---
name: demo-diversity
description: >-
  Agent-native trajectory and 3D grasp diversity for Foundry demonstration
  collection: multi-dimensional manipulation diversity guidance (approach,
  contact, path, temporal coordination, speed profile, strategy) paired with
  unbiased physics-grounded 1D approach-axis depth seating (grasp_seating.py)
  and single-seed debugging + full-batch replay verification. Use when
  authoring diverse MuJoCo manipulation experts for data-flywheel collection.
  Don't use for writing task judges or modifying scene physics/assets.
metadata:
  publisher: orien
---

# Demo Diversity: Agent-Native Multi-Dimensional Diversity + 1D Grasp Depth Seating

This skill packages the **S2** demonstration-diversity design: instead of
wrapping a fixed schedule with hand-tuned kinematic perturbations or
task-specific geometric pose filters, it combines:

1. **Agent-native multi-dimensional diversity guidance** (no shared
   motion-phase template required),
2. **Unbiased, physics-grounded 1D grasp depth seating** (`scripts/grasp_seating.py`,
   `cap=256`, bit-exact `R`, bilateral discrete closing depth gate), and
3. **Single-seed debugging + mandatory full-batch replay verification** under
   PR #16 physical admission checks.

## 1. Multi-Dimensional Trajectory Diversity

Generate diverse and physically purposeful manipulation demonstrations across
multiple dimensions:

- **Grasp and contact configurations** (contact regions and orientations).
- **End-effector approach directions and orientations** (3D approach angles).
- **Spatial motion trajectories** (distinct feasible transport arcs/paths).
- **Temporal coordination** between translation, rotation, and gripper
  actuation (e.g. rotating before, during, or near the end of translation;
  overlapping vs. staged motion components).
- **Velocity and acceleration profiles** (natural, purposeful pacing).
- **Manipulation strategies and execution sequences** (varying lift-to-transport
  transitions and interaction sequences).

Independently determine which dimensions are appropriate for the task and how
to implement them. Explore materially different ways of completing the task
without a forced shared motion-phase order or interpolation template. Avoid
unnecessary motions, artificial pauses, and meaningless perturbations.

## 2. Unbiased Grasp Candidate Selection & 1D Depth Seating

Raw 6-DOF proposals from grasp networks (GraspNet, GraspGenX, etc.) frequently
stop shallow near the fingertip, causing fingertip squeeze-eject and in-hand
drift during lifted transport—especially in cluttered scenes.

Before execution on an independent-finger parallel-jaw gripper (validated on
AIRBOT G2; coupled linkages such as xArm raise `NotImplementedError`), convert
proposals to the Foundry TCP frame (`+Z` approach, robot-specific closing axis;
`gripper_base_to_tcp` only translates along `+Z`) and pass them through
`scripts/grasp_seating.py`:

```python
import sys
sys.path.insert(0, "<plugin>/skills/demo-diversity/scripts")
from grasp_seating import gripper_base_to_tcp, seat_and_filter_grasps

tcp_poses = gripper_base_to_tcp(raw_poses, offset_z=offset_z)  # if in gripper-base frame
seated = seat_and_filter_grasps(
    model, data, arm, target_body, tcp_poses, scores, widths=widths
)
# Surviving widths: widths[seated.original_indices]; handle seated.mode == "empty"
```

Key invariants:

- **Unbiased selection:** preserves descending model score order (stable on
  ties; default `cap=256`) and bit-exact orientation `R` (`0.00°` change).
  Select by model score and physical feasibility with **no** top/side, tilt,
  height, fixed-index, or directional-quota preference.
- **Physics-grounded 1D seating:** advances each open-feasible pose along its
  approach axis `+R[:, 2]` toward the target COM (`TARGET_Z = -4 mm`, up to
  `30 mm` in `4 mm` warm-started IK steps) while enforcing `2 mm` non-target
  environment clearance and `5 mm` palm-to-target clearance.
- **Bilateral closure depth gate:** independently steps both fingers (`1 mm`
  for slide joints), rejecting closure environment collisions, unilateral
  contacts, and shallow fingertip contacts (equal-weighted left/right finger
  mean `pad_z > +5 mm`). If fewer than 16 seated survivors pass, tops up from
  open-feasible unseated proposals (which bypass the closure/depth gate);
  returns `mode="empty"` if none pass open feasibility.
- **Provenance & honest failures:** record original candidate index, score,
  original pose, actual target, and physical feasibility rejection reasons. If
  no proposal is physically feasible for a seed, retain the failure without a
  silent geometric fallback and never replace an assigned seed.

## 3. Multi-Seed Debugging & Replay Verification Workflow

When authoring one shared expert for an assigned seed batch:

1. **Full-batch baseline first:** run the full seed batch on the first
   implemented expert so every failure mode is observed.
2. **Targeted single-seed debugging:** while iterating, rerun only affected
   seeds individually. Inspecting contact physics with `mj_step` during
   debugging is allowed (do not ban `mj_step`; in ablation, banning `mj_step`
   caused pass rate to drop from 97.1% to 82.5%).
3. **Mandatory final full-batch acceptance:** once the final expert is frozen,
   **always** run one unedited full-batch `collect_dataset` +
   `verify_dataset_replay` + `physical_checks` (`release_settle`,
   `contact_hold`, `grasp_hold`) over all assigned seeds before reporting
   success or exporting.

## Files

| File | Role |
| --- | --- |
| `scripts/grasp_seating.py` | Pure MuJoCo + NumPy 1D approach-axis depth seating & unbiased feasibility prefilter (`gripper_base_to_tcp`, `seat_and_filter_grasps`, `SeatedGrasps`) |
| `scripts/test_grasp_seating.py` | Offline MuJoCo unit tests (seating depth, bit-exact `R`, score order, open/closed invariance, LCA palm detection, mocap obstacles, coupled-linkage rejection, optional AIRBOT G2 integration) |

## Tests

```bash
cd <plugin>/skills/demo-diversity
python -m pytest -q scripts/test_grasp_seating.py
```

Requirements: `mujoco`, `numpy`. No external robot assets or grasp server are
needed for the offline tests.
