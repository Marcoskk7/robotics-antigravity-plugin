---
name: diversity
description: >-
  Diversity sampling for scripted MuJoCo experts: per-episode HDRI appearance
  (on by default; consumed by the data-flywheel renderers), rhythm variation
  with relative tempo multipliers and optional dwell (adatempo), motion-pattern
  variation with segmented recombination and non-contact waypoint noise
  (mimicgen), and TCP grasp-pose candidates from a grasp service (graspgenx).
  Keeps total episode control steps fixed and injects the sampled variants
  through scene["diversity"]. Use when generating diverse expert
  demonstrations or running diversity ablations over a task's phase schedule.
  Don't use for writing task judges or task-specific scene hooks.
metadata:
  publisher: marcos
---

# Diversity: appearance, rhythm, motion pattern, grasp pose

This is a capability skill. Nothing here knows a particular robot, task, or
scene coordinates. It operates on a generic expert phase schedule:

```python
schedule = [(name, duration_s, start_xyz, end_xyz, grip0, grip1), ...]
```

Four diversity modalities are provided as independent, deterministic samplers
plus pure schedule transforms:

| Module | Role |
| --- | --- |
| `scripts/diversity.py` | `DIVERSITY_KEY`, `sample_variant`, `wrap_task` (scene injection, deterministic per `(seed, attempt)`; `appearance` on by default; `graspgenx` via `external_samplers`) |
| `scripts/appearance.py` | `APPEARANCE_KEY`, `CATALOG`, `sample` (HDRI environment per episode: `hdri`, `strength`, `exposure`, `rotation_deg`; see `references/hdri.md`) |
| `scripts/adatempo.py` | `sample`, `retime` (relative phase tempo + optional dwell; fixed total steps), `relative_tempo`, `consensus` |
| `scripts/mimicgen.py` | `sample`, `transform` (segmented recombination, path-pattern offsets, transfer detour, waypoint noise; fixed durations) |
| `scripts/graspgenx.py` | TCP grasp-pose candidates over `graspgenx-grasp` plus pregrasp/SLERP and mesh sampling helpers; see `references/graspgenx.md` |
| `scripts/grasp_seating.py` | `seat_and_filter_grasps`: depth-seat grasp poses along the approach axis (orientation unchanged) and reject shallow/one-sided/colliding closures; MuJoCo + NumPy, independent-finger parallel jaws only |
| `scripts/test_diversity.py`, `test_appearance.py`, `test_adatempo.py`, `test_mimicgen.py`, `test_graspgenx.py`, `test_grasp_seating.py` | Pure-function, fake-server, MuJoCo and task-hook tests |

## Injecting variants

`scene["diversity"]` is the only channel from the samplers to the task's
`expert()` hook. It is a JSON-serializable dict stored with the episode's
`ep_meta["scene"]` for auditing.

```python
import sys
sys.path.insert(0, "<plugin>/skills/diversity/scripts")
from diversity import DIVERSITY_KEY, wrap_task

spec = {
    "appearance": {},   # optional; ON by default ({} = default config); None/False disables
    "adatempo": {...},  # optional
    "mimicgen": {...},  # optional
    "graspgenx": {...}, # optional; needs external_samplers
}
task = wrap_task(base_task, spec, attempt=0)  # appearance/adatempo/mimicgen only
task = wrap_task(
    base_task, spec, attempt=0,
    external_samplers={"graspgenx": sampler},  # required if spec has "graspgenx"
)
model, robot, properties = task.build()
data, scene = task.initialize(model, robot, properties, seed)
assert scene[DIVERSITY_KEY] == {
    "appearance": {...}, # HDRI environment sampled from (seed, attempt)
    "adatempo": {...},   # sampled from (seed, attempt)
    "mimicgen": {...},   # independent sub-RNG with a fixed tag
    "graspgenx": {...},  # returned by sampler(model, data, robot, properties, scene, seed, attempt, config)
}
```

- **`appearance` is on by default.** An absent `"appearance"` key means
  `{}` (default config) — including when `spec` is `None` or empty, so
  `wrap_task(task, None)` returns a wrapped task that injects an appearance
  variant; pass `{"appearance": None}` (or `False`) to opt out. When no
  modality remains enabled (e.g. `{"appearance": None}`) the original `task`
  object is returned unchanged. A wrapped task is a new dataclass
  (`dataclasses.replace`) and never mutates the original scene dict.
- Sampling is deterministic: the same `(seed, attempt, spec)` yields the same
  variant; different seeds or attempts yield different variants. There is no
  global RNG; each modality seeds its own `numpy.random.default_rng` with a
  fixed tag, so enabling one modality never perturbs another's samples.
- `appearance` is render-only: the task's `expert()` does not read it (the
  data-flywheel renderers do, via `ep_meta["scene"]["diversity"]["appearance"]`),
  so the expert schedule is identical with or without it.
- `graspgenx` cannot be sampled from `(seed, attempt, spec)` alone: it needs
  the built model, robot and initialized data for IK/clearance validation.
  `wrap_task(..., external_samplers={"graspgenx": sampler})` calls
  `sampler(model, data, robot, properties, scene, seed, attempt, config)`
  **after** the base `initialize`, passing the base scene (without
  `"diversity"`); a missing/non-callable sampler raises `ValueError`.
  `sample_variant()` rejects `"graspgenx"` for the same reason.
- `attempt` lets a caller re-sample a new variant for the same seed after the
  previous variant failed replay or judge checks.
- The task's `expert()` must read `scene.get(DIVERSITY_KEY)` and apply
  `mimicgen.transform` **before** `adatempo.retime` (the order is fixed).
  A `graspgenx` pose first rewrites the task's geometric waypoints, then
  `mimicgen.transform`, then `adatempo.retime`.
  Without a `"diversity"` key the schedule must be byte-for-byte the baseline
  (`appearance` is never read by the expert; it only changes rendered images).
  Failed-demonstration hooks (e.g. a `transform_fn`) must not consume the
  diversity variant.

## appearance: HDRI environment

`sample(seed, attempt, config) -> variant` picks the episode's indoor
environment from the HDRI pool; the `data-flywheel` renderers (`mjrf`,
`blender`) load the file as environment light plus visible backdrop, so every
episode is lit by a different environment. Variant keys: `kind: "appearance"`,
`hdri` (file name), `strength` (environment light multiplier), `exposure`
(tone-mapping exposure, EV), `rotation_deg` (counter-clockwise rotation of the
environment about +Z, seen from above).

Config keys (all optional): `hdris` (pool of catalog file names; default all
eight), `strength_scale_range` (default `[0.85, 1.15]`, multiplies the HDRI's
base strength), `exposure_offset_range` (default `[-0.08, 0.08]`, added to the
base exposure), `rotation_range_deg` (default `[0, 360]`). Unknown keys or
unknown HDRI names raise `ValueError`; a fixed look is just a narrow range.

The catalog is [`assets/hdri`](../../../../assets/hdri) at the repository
root (Poly Haven CC0, eight 1k `.hdr` files, per-file base strength/exposure
and SHA-256 in [`references/hdri.md`](references/hdri.md) and
`assets/hdri/provenance.json`). Episodes collected without an appearance key
render with the renderer's default preset (kiara interior), so older datasets
still export unchanged.

## adatempo: relative phase tempo

`sample(seed, attempt, config) -> variant` keeps the episode's total control
steps fixed and redistributes them across phases.

Config keys: `phase_steps` (nominal steps per phase, in schedule order),
`free_phases`, `contact_phases` (each phase in exactly one list),
`free_multiplier_range`, `contact_multiplier_range`, `min_steps`, and
`dwell` (`None` or `{"after", "name", "max_steps"}`).

- Each phase draws a uniform multiplier from its free/contact range; targets
  `nominal * multiplier` are scaled to `total - dwell_steps` with a
  largest-remainder allocation, respecting `min_steps`.
- The optional dwell chooses `d in [0, max_steps]` stationary steps inserted
  after `dwell["after"]` (pose held, gripper held at the phase's final grip).
- Variant keys: `kind: "adatempo"`, `phase_steps`, `phase_speed`,
  `phase_order`, `dwell_steps`, `dwell`.
- `retime(schedule, variant, *, control_dt)` replaces each logical phase's
  durations with `steps * control_dt`. Consecutive same-named items (for
  example a `transfer` split by mimicgen) are one logical phase and share its
  steps in proportion to their original durations. With `dwell_steps > 0` it
  inserts `(dwell_name, d * dt, end, end, grip1, grip1)` after the configured
  phase; it never inserts when `dwell_steps == 0`. Output total steps equal the
  input total (740 for a 14.8 s, 0.02 s task).

## mimicgen: motion-pattern variation

`sample(seed, attempt, config) -> variant` draws two parent pattern sets (A, B)
from one RNG; the variant combines A's grasp segment with B's transport
segment. `transform(schedule, variant, *, control_dt)` rebuilds the nominal
pick-and-place schedule (`approach`, `descend`, `close`, `lift`, `transfer`,
`lower`, `release`, `retreat`, `settle`) from its anchors (`can_xy`, `grasp`,
`target_xy`, `place`) without changing durations.

Config keys: `pregrasp_height_m`, `approach_offset_xy_m.radius`,
`lift_height_m`, `transfer_height_m`, `transfer_detour_xy_m.radius`,
`waypoint_noise_sigma_m`, `noise_clip_m`. Variant keys: `kind: "mimicgen"`,
`segments` (`grasp`: `pregrasp_height_m`, `approach_offset_xy_m`;
`transport`: `lift_height_m`, `transfer_height_m`, `transfer_detour_xy_m`),
`noise` (`seed`, `sigma_m`, `clip_m`).

- The pre-grasp point is offset from `can_xy` by the approach offset and a
  sampled hover height above `grasp`; `descend` moves diagonally to the grasp
  anchor.
- A non-zero transfer detour vector routes `transfer` through a lateral
  midpoint and splits it into two consecutive `transfer` items (half the
  steps each, or a 1-step difference when the count is odd); a zero vector
  keeps one item. `retreat` ends at the transfer end point and `settle` holds
  there.
- Clipped Gaussian noise applies only to non-contact waypoints (pre-grasp,
  lift end / transfer start, transfer midpoint, transfer end); `grasp` and
  `place` anchors are never moved. The clip is `noise_clip_m` from the config
  (recorded in the variant; `transform` falls back to `3 * sigma_m` when
  absent).
- Adjacent items satisfy `start_i == end_{i-1}` with `approach` starting at
  the input initial TCP pose; phase names, total duration, and gripper
  open/close pattern are preserved (apart from the extra `transfer` item).

## Grasp pose (graspgenx)

`scripts/graspgenx.py` wraps the existing `graspgenx-grasp` client for
end-effector pose diversity:

- `status()`/`available()` (degrade to `available=False` instead of raising).
- `sample_tcp_grasp_poses(...)`: confidence filter, gripper-base -> TCP offset,
  dedupe and deterministic farthest-point `top_k` selection (empty on error).
- `infer_tcp_grasp_poses(...)`: all server candidates converted to TCP poses,
  sorted by confidence; raises `GraspGenXError` instead of degrading.
- Geometry helpers: `pregrasp_pose(...)`, `slerp_rotation(...)`, quaternion conversion helpers,
  and `sample_surface_points(...)` for area-weighted mesh point clouds.

Service caveats (probed against the deployed server):

- **The server is stochastic and has no usable seed.** Two calls on the same
  point cloud return different poses. Choose a pose with a deterministic
  client RNG and store the chosen pose in `scene["diversity"]` so the episode
  is fixed; replay uses the stored controls/states.
- **Never use `topk_num_grasps < 64`** (it returns the wrong count, unsorted,
  and slower). Request the full `num_grasps` list (the client default) and
  filter on the client side.
- The input point cloud and returned grasp poses share one frame; transform
  the cloud into the scene/world frame (or keep everything local) before use.
- Confidence is not executability. Depth-seat each candidate with
  `scripts/grasp_seating.py` (orientation unchanged, advanced along the
  approach axis, then a bilateral closing probe rejects shallow, one-sided or
  colliding grasps) instead of per-object pitch/radial/height thresholds;
  then validate IK, collision clearances and the place path, and stop
  validating once enough candidates passed (early stopping keeps sampling to
  a few seconds per seed). Top-up with unseated poses is off unless the
  caller sets a minimum pool size.
- After the final expert/config is fixed, always run one unedited full-batch
  `collect_dataset` + `verify_dataset_replay` (and the physical admission
  checks) over every assigned seed before reporting or exporting; per-seed
  debugging runs do not count.

See [`references/graspgenx.md`](references/graspgenx.md) for the API, variant
fields and the `airbot_can/graspgenx_task.py` integration example.

## Conventions

- **Total control steps never change.** Diversity redistributes time or alters
  path geometry; every episode keeps the same control-step count as the
  nominal expert.
- **Contact points are protected.** Noise and range sampling must not move the
  grasp/place anchors; only non-contact waypoints vary.
- **Deterministic and JSON-serializable.** Same `(seed, attempt, config)` gives
  the same variant; variants contain only plain Python numbers, strings,
  lists, dicts, and `None`, so they round-trip through JSON in `ep_meta`.
- **Keep ranges conservative by default.** Calibrate sampled ranges against
  replay and the frozen judge before a formal run; tighten if variants fail.
- **No task hardcoding.** Scripts work on generic schedules and anchor-derived
  offsets; task coordinates come only from the schedule and config.

## Tests

```bash
python -m pytest -q \
  scripts/test_diversity.py scripts/test_appearance.py scripts/test_adatempo.py \
  scripts/test_mimicgen.py scripts/test_graspgenx.py scripts/test_grasp_seating.py
```

Requirements: Python standard library and `numpy`; task-hook tests also use
`data-flywheel`'s `Task` dataclass. `test_appearance.py` also checks the HDRI
files in the repository-level `assets/hdri` against `provenance.json`
(SHA-256). `test_graspgenx.py` uses an in-process fake ZMQ server (`pyzmq`,
`msgpack`, `msgpack-numpy`); no real service is needed.
`test_grasp_seating.py` needs `mujoco` (offline synthetic grippers, plus an
optional AIRBOT G2 check).
