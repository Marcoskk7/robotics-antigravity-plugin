# Physical admission checks

Task-agnostic gates in `scripts/physical_checks.py` that a demo must pass
before it is treated as a clean success or exported. They operate on replayed
episode arrays or plain numeric series and never modify inputs or assets. A
failed check means the demo is not a clean success: fix or retry the
controller, or keep it out of the clean dataset and record it as an explicit
failure (for example `failure_type` in the failures file and labels sidecar).

Do not make these checks pass by editing asset appearance, mass, collision
geometry, or friction without user approval. If a failure points to an asset
issue, report it and use the approved asset/asset-intake route instead.

## Thresholds

| Check | Defaults | Field shape |
| --- | --- | --- |
| Post-release settle (`release_settle`) | `min_duration_s=2.0`, `max_speed_m_s=0.002` (2 mm/s, strict `<`), `max_displacement_m=0.002` (2 mm, strict `<`), optional `max_sample_gap_s` | `time_s` `(N,)`, `position_m` `(N, 3)` or pose `(N, 7)`, optional `velocity_m_s` `(N, 3)` or `(N, 6)` (linear last 3) |
| Contact hold (`contact_hold_confirmed`) | `min_force_n=0.02` (all pad groups must exceed in every window sample), `min_duration_s=0.0` | `time_s` `(N,)`, `pad_forces_n` `(N, groups)` |
| Contact release (`contact_released`) | `max_force_n=0.02` (all groups at or below) | same as contact hold |
| Kinematic hold (`hold_confirmed`) | `max_relative_drift_m=0.01` (10 mm), `min_object_motion_m=0.005` (5 mm), `min_duration_s=0.0` | `time_s`, `object_position_m`, `gripper_position_m` (`(N, 3)` or `(N, 7)`) |
| Handoff (`handoff_confirmed`) | receiver must pass contact or kinematic hold; sender must pass contact release or relative separation `>= max_relative_drift_m` | explicit series, or see wrappers |

All checks require at least two samples in the checked window and return a
`CheckResult(passed, reason, conditions, values)`. `reason` is `"ok"` or the
comma-joined failing condition names; `values` reports the observed metrics
for inspection. Malformed inputs (non-monotonic time, wrong shapes, non-finite
values, negative thresholds) raise `ValueError`.

## Field mapping for replayed episode arrays

Replayed arrays use `N + 1` state samples in `time_s` and `N` action labels in
`phase_name`; `phase_time(arrays, phase, boundary="start"|"end")` maps a phase
to the corresponding state time (the end of a phase resolves to the state
after its last action).

- `check_release_settle(arrays, release_phase="release")` or
  `release_time_s=<seconds>` uses `can_pose`/`object_pose` (or `pose_field`)
  and optional `can_velocity`/`object_velocity` (or `velocity_field`). Extend
  the expert trajectory so at least 2 s of post-release observation exists; do
  not shorten the window.
- `check_contact_hold(arrays, forces_field="finger_normal_force_n",
  start_phase="lift")` expects one column per independent pad group (both pads
  for a parallel jaw, each finger group for a multi-finger hand). A single
  pad with force is not a grasp.
- `check_grasp_hold(arrays, start_phase="lift")` uses `can_pose`/`object_pose`
  and `tcp_pose`/`gripper_pose`/`eef_pose` (or explicit field names). Use it
  over a lift/transfer window where the object moves with the gripper; an
  untouched object or a gripper moving away fails `object_moved` or
  `relative_position`.
- `check_contact_released(arrays, forces_field=..., start_phase=...)` confirms
  a releasing gripper has no load-bearing contact after release.

Repeated phase names (for example stacking multiple blocks with several
release events or handoffs): `phase_time` resolves the first start and the
last end occurrence. Call the relevant checks once per event with explicit
`release_time_s` / `start_time_s` / `end_time_s` so every grasp, handoff, and
post-release settle is covered.

## Handoff recipe

Two-arm handoff succeeds only after confirming the receiver holds **and** the
sender released. If contact forces are recorded for both grippers:

```python
result = handoff_confirmed(
    arrays["time_s"],
    arrays["object_pose"][:, :3],
    arrays["receiver_tcp_pose"][:, :3],
    start_time_s=phase_time(arrays, "handoff", boundary="end"),
    receiver_forces_n=arrays["receiver_pad_forces_n"],
    sender_forces_n=arrays["sender_pad_forces_n"],
)
```

Without pad-force fields, pass `receiver_forces_n=None` and use receiver pose
motion (kinematic hold), and pass `sender_position_m` so the object must
separate from the sender while staying with the receiver. A failed handoff
must abort or retry at the handoff point; continuing empty-handed is a failed
demo, not a success.

## Failure handling

- Fix the controller/expert or retry the grasp/handoff when a check fails.
- If a demo is intentionally a failure demonstration, record it in the
  failures file/labels with its `failure_type`; never write it into
  `clean.hdf5` or export it as a clean-success sample.
- Keep `*.labels.json` labels computed only after all admission checks pass.
  Clean-selection filtering belongs in the collection/retry flow; do not hide
  failed demos by silently dropping them from an already-claimed clean set.
