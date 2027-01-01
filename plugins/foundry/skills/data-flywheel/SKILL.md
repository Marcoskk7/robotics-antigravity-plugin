---
name: data-flywheel
description: >-
  Robot- and task-agnostic data flywheel for MuJoCo: collect replay-verified
  demonstration datasets (robomimic-layout HDF5) from any task with built-in
  physical admission checks (post-release settle and grasp/handoff
  confirmation), export them to LeRobot or robomimic with rendered cameras,
  degrade datasets (action-label noise, subsets, failed-demonstration mixing),
  train student policies with pluggable methods, and evaluate them against a
  user-authored frozen judge. Use when turning a simulation task into a
  dataset, training or evaluating a student policy, or running degradation
  comparisons. Don't use for writing a task judge or a task's scene/expert
  hooks.
metadata:
  publisher: marcos
---

# Data Flywheel: collect → degrade → train → evaluate

This is a capability skill. Nothing here knows a particular robot or task.
A task plugs in through `scripts/task.py: Task` and the rest of the pipeline
is reused:

| Hook | Contract |
| --- | --- |
| `name`, `instruction`, `control_dt` | task name, **required** natural-language instruction, control period |
| `cameras`, `asset_revisions` | MJCF camera names the exporters render; pinned asset sources checked before every replay |
| `build()` | `-> (model, robot, properties)`; `properties["model_xml"]` (optional) is stored as the demo `model_file` |
| `initialize(model, robot, properties, seed)` | `-> (MjData, scene)`; deterministic in `seed` |
| `expert(model, data, robot, properties, scene)` | yields `ExpertStep(name, ctrl, extra=None)`; one `ctrl` per control step |
| `state(model, data, robot)` | `-> Mapping` of numeric per-step fields; first call is before the first `mj_step` |
| `pack(states)` (optional) | custom conversion of the state list; default column-stacks uniform fields |
| `facts(arrays, scene)` (optional) | raw numerical facts (never labels) |
| `initial_arrays(data, scene)` (optional) | extra episode-level constants (e.g. target position) |
| `manifest_extras(model, robot)` (optional) | extra fields stored once in `foundry_meta.manifest_extras` |

Nothing here is tied to a particular robot or task: the robot is whatever the
task's `build()` / `initialize()` hooks supply (from any robot skill, a
Menagerie model, or your own adapter). Compose with `asset-intake` when the
task needs Robosuite / SimReady assets.

## Grasp candidates

Tasks whose expert has a grasp stage (pick, door-handle pull, dexterous grasp,
...) default to the [`graspgenx-grasp`](../graspgenx-grasp/SKILL.md) skill for
grasp candidate generation. Probe it with `status()` first; if the service is
not configured or unreachable, prompt the user once how to configure it and
fall back to the task's existing grasp strategy without blocking collection.
Candidates come from an object-centred model: IK, collision checks, and
gripper-frame conversion remain the task's responsibility.

## Modules

| File | Role |
| --- | --- |
| `scripts/task.py` | `Task` and `ExpertStep` dataclasses |
| `scripts/dataset.py` | robomimic-layout HDF5 IO (`create_file`, `write_demo`, `read_meta`, `read_demo`, `list_demos`, filter keys, `action_labels`, `copy_demos`, `state_layout`, `assert_no_task_labels`, `write_json`) |
| `scripts/replay.py` | The single replay implementation (`replay_demo`, `replay_file`, `verify_dataset_replay`, `integration_state`, `compose_renders`), task-agnostic `generic_state_obs`/`raw_actions`, `CameraRecorder` (pluggable frame renderer + `begin_episode` hook), `camera_info` |
| `scripts/renderers.py` | Pluggable frame renderers (`make_renderer`, `resolve`, `available`; `DEFAULT_ORDER=("mjrf","blender","mujoco")`), `MjrfRenderer` (Filament PBR + HDRI appearance), `BlenderRenderer` (Cycles), `MujocoRenderer`, HDRI decode/equirect→cubemap, `normalize_appearance`, `appearance_from_episode`; see `references/renderers.md` |
| `scripts/collect.py` | `collect_episode`, `collect_dataset` (writes one HDF5 file; `instruction` required) |
| `scripts/degrade.py` | `noisy_actions`, `write_noise_labels` (`action_labels/<name>`), `write_subset_mask` (`mask/<key>`), `mix_failed_dataset` (separate file) |
| `scripts/frozen_judge.py` | Verify `FROZEN.sha256` and load the user-authored judge; re-verifies before every call |
| `scripts/train_student.py` | `load_dataset` (replays demos; `filter_key`, `action_label`), `normalize`, `Student`, `train`, `save_checkpoint`; `TRAINING_METHODS` registry |
| `scripts/evaluate.py` | `rollout` (closed-loop policy), `wilson`, `summarise` |
| `scripts/batch_report.py` | One-page batch report: keyframe mosaic rendered through `renderers.py` from replayed trajectories (`clean.hdf5` / `failures.hdf5` demos via `replay.py`, labels from `*.labels.json`), four headline numbers with Wilson 95% CIs, failure taxonomy with example keyframes (`scripts/test_batch_report.py`; Pillow) |
| `scripts/lerobot_export.py` | Export one HDF5 file to local LeRobot `v3.0` (`observation.state`, `action`, `observation.images.<cam>` video, instruction as `task`, provenance + labels sidecars in `meta/`; `renderer="auto"`) |
| `scripts/robomimic_obs_export.py` | robomimic `obs/` export with rendered cameras (pure-MuJoCo `dataset_states_to_obs.py`; `renderer="auto"`) |
| `scripts/predicates.py` | Success-predicate implementations and `PREDICATES` registry (`contact` user-authored; other four agent-drafted pending user review); tests in `scripts/test_predicates.py` |
| `scripts/physical_checks.py` | Task-agnostic physical admission checks: post-release settle (`release_settle`/`check_release_settle`), grasp hold (`hold_confirmed`/`contact_hold_confirmed`/`check_grasp_hold`/`check_contact_hold`), and handoff (`contact_released`/`check_contact_released`/`handoff_confirmed`); tests in `scripts/test_physical_checks.py` |
| `scripts/visual_checks.py` | Optional replay-time visual validity checks using MuJoCo native segmentation (`visib_fract`) and lightweight `mj_ray` occluder classification (`VisualValidityTracker`, `evaluate_episode_visibility`, `verify_dataset_visibility`); tests in `scripts/test_visual_checks.py` |
| `scripts/test_flywheel.py` | Toy pendulum task (`TOY_TASK`, reused by the other tests) + pipeline tests |
| `scripts/test_replay.py`, `scripts/test_physical_checks.py`, `scripts/test_visual_checks.py`, `scripts/test_lerobot_export.py`, `scripts/test_robomimic_obs_export.py`, `scripts/test_renderers.py` | Replay, physical/visual admission, LeRobot (official loader), robomimic-structure and renderer tests |
| `references/admission-checks.md` | Physical admission contracts, thresholds, field mapping, handoff recipe, failure policy |
| `references/renderers.md` | Renderer interface/selection, mjrf/Blender/MuJoCo backends, appearance keys and HDRI handling |
| `references/dataset-format.md` | `foundry.robomimic_hdf5.v1` schema, robomimic field mapping, replay contract |
| `references/lerobot-format.md` | HDF5 ↔ LeRobot feature mapping, cameras, provenance, round trip |
| `references/robomimic-export.md` | robomimic observation export and differences from `dataset_states_to_obs.py` |
| `references/predicates.md` | Predicate contracts, available state fields, and review notes |
| `references/examples/airbot_door/`, `references/examples/airbot_can/` | Worked example tasks (closed-loop runners), seeds, and frozen judges |
| `references/examples/airbot_allegro_can/` | Trimmed hooks-only example: AIRBOT Play + Allegro v3 right hand can pick-and-place, reuses the frozen `airbot_can` judge |

## Typical pipeline

```python
import sys
sys.path.insert(0, "<plugin>/skills/data-flywheel/scripts")
from collect import collect_dataset
from replay import replay_file, verify_dataset_replay
from degrade import write_noise_labels, write_subset_mask, mix_failed_dataset
from frozen_judge import load_frozen_judge
from train_student import load_dataset, normalize, train, save_checkpoint
from evaluate import rollout, summarise

task = ...  # your Task hooks (see references/examples/airbot_door/task.py)
build = task.build()

# 1. Collect into one robomimic-layout HDF5 file, then replay-verify
collect_dataset(task, seeds=range(200), path="data/clean.hdf5", build_result=build, progress=True)
summary = verify_dataset_replay(task, build, "data/clean.hdf5")
assert summary["pass_rate"] == 1.0, summary["rejections"]

# 1b. Physical admission checks before any clean-success label or export
from physical_checks import check_release_settle, check_contact_hold, phase_time
arrays, _, _ = replay_file(task, build, "data/clean.hdf5", "demo_0")
settle = check_release_settle(arrays, release_phase="release")
grasp = check_contact_hold(
    arrays, forces_field="finger_normal_force_n", start_phase="lift"
)
assert settle.passed and grasp.passed, (settle.reason, grasp.reason)

# 2. Labels: score the *replayed* arrays with the user-authored frozen judge;
#    store them in data/clean.labels.json, never inside the HDF5
judge, hashes = load_frozen_judge("<task>/judge")
arrays, report, demo = replay_file(task, build, "data/clean.hdf5", "demo_0")
verdict = judge(arrays, demo["ep_meta"]["scene"])

# 3. Degrade (noise30 / subset25 live inside clean.hdf5; mixed_fail is its own file)
write_noise_labels("data/clean.hdf5", fraction=0.30)
write_subset_mask("data/clean.hdf5", count=25, selection_seed=20261214)
mix_failed_dataset("data/clean.hdf5", "data/failures.hdf5", "data/mixed_fail.hdf5")

# 4. Train a student (obs_fn / act_fn come from the task)
obs, acts, meta = load_dataset("data/clean.hdf5", task_obs_fn, task_act_fn,
                               task=task, build_result=build, action_label=None, filter_key=None)
x, obs_mean, obs_std = normalize(obs)
y, act_mean, act_std = normalize(acts)
stats = {"obs_mean": obs_mean, "obs_std": obs_std, "act_mean": act_mean, "act_std": act_std}
model, metrics = train("bc", x, y, stats, settings, seed=17)
path = save_checkpoint(model, stats, settings, "students/clean", 17, dataset="clean")

# 5. Closed-loop evaluation
def policy(step, model, data, robot, scene, last):
    ...  # build obs via task observation, output ctrl
arrays, scene = rollout(task, policy, seed, steps=560, build_result=build)
verdict = judge(arrays, scene)

# 6. Optional exports (rendered cameras, instruction)
from lerobot_export import export_lerobot
export_lerobot("data/clean.hdf5", task, "data/exports/clean_lerobot",
               labels_path="data/clean.labels.json", build_result=build)
```

## Physical admission checks (required for clean success)

These apply to every task, including one-sentence requests such as "stack
blocks with the xArm and export LeRobot"; run them on replayed episode arrays
before labeling a demo successful, writing it to a clean dataset, or exporting
it. Do not bypass a failure by editing asset appearance, mass, collision
geometry, or friction — that needs user approval.

- **Post-release settle:** after every object release, observe it for at
  least `2.0 s`; linear speed must stay `< 2 mm/s` and displacement from the
  first post-release sample `< 2 mm` (`release_settle` /
  `check_release_settle`, defaults in the module). If the check fails, fix the
  controller/retry, or mark the demo as an explicit failure (e.g.
  `failure_type` in the failures file/labels sidecar); never export it as a
  clean success. Extend the expert's post-release hold if the episode ends
  before 2 s of observation.
- **Grasp and handoff confirmation:** after every grasp and every two-arm
  handoff, confirm the object is actually held before continuing or reporting
  success. Use contact/grip force per pad group (`contact_hold_confirmed` /
  `check_contact_hold`, all groups above `0.02 N`) and/or verify the object
  moves with the gripper at fixed relative offset (`hold_confirmed` /
  `check_grasp_hold`: relative drift `<= 10 mm`, object motion `>= 5 mm`). For
  a handoff also confirm the sender released (`contact_released` /
  `check_contact_released`) or separated (`handoff_confirmed`). If not held,
  abort and retry at the grasp/handoff point; never continue the trajectory
  empty-handed and report success. For multi-object tasks (e.g. stacking several
  blocks), run the checks once per grasp, handoff, and release event using
  explicit times.

See [`references/admission-checks.md`](references/admission-checks.md) for
thresholds, field mapping, and handoff wiring.

## Visual validity checks (optional during replay)

When exporting or validating vision datasets, run `scripts/visual_checks.py`
during replay (`VisualValidityTracker` or `verify_dataset_visibility`) to catch
camera obstructions (robot arm shell blocking the lens) and invisible target
objects before training:

- Uses MuJoCo native segmentation to compute per-frame modal/amodal visible
  fraction (`visib_fract`), with an optional approximate CPU frustum + `mj_ray`
  precheck (`ray_precheck=True`) that skips the target-only amodal pass on
  clearly unoccluded or out-of-FOV frames (set `ray_precheck=False` when exact
  pixel-level partial-occlusion fractions are required).
- Classifies occluders (`eef`, `arm_body`, `env`) via `mj_ray` so expected
  gripper/finger grasp occlusion can be exempted by `eef_exempt_phases` or
  physical contact, and tracks `arm_frame_occupancy` from the same modal pass.
- Segmentation images are never saved to disk or written into datasets. By
  default (v1), only `required_visible` targets that never meet the configured
  visibility threshold (`min_pixels` and `min_visib_fract`, default `0.10`) on
  any frame across all cameras fail admission; stricter ratio, consecutive-
  invisible duration, and arm-occupancy limits are opt-in.
- On failure, inspect `result.reason` and `result.diagnostics["failures"]`
  (target, primary occluder, worst camera, step, and phase) to decide whether
  to adjust camera placement, fix the trajectory, or reject the seed.

## Renderers and appearance (rendered images)

Every rendered camera image (LeRobot videos, robomimic `obs/*_image`, report
keyframes) goes through `scripts/renderers.py`; pick the backend with
`renderer="auto"` (default), `"mjrf"`, `"blender"` or `"mujoco"` on
`export_lerobot`, `export_robomimic_obs` and `CameraRecorder`. `auto` tries
mjrf (Filament PBR via `mujoco.mjrf`, needs `mujoco>=4.2`, ~2 ms/frame), then
blender (Cycles via `bpy`, highest fidelity, seconds/frame), then the classic
`mujoco.Renderer` (headless needs `MUJOCO_GL=egl`/`osmesa`). The resolved
backend name is recorded as `"renderer"` in the export provenance.

mjrf and blender light the scene from an HDRI environment and show it as the
backdrop. The appearance is `ep_meta["scene"]["diversity"]["appearance"]`
(normally sampled per episode by the `diversity` skill, which is on by
default); episodes without it use the default preset (kiara interior HDRI,
`DEFAULT_APPEARANCE`). Pass `appearance=None` to `CameraRecorder` to disable.
HDRIs live in the repository-level `assets/hdri/` (Poly Haven CC0, SHA-256 in
`assets/hdri/provenance.json`; `FOUNDRY_HDRI_DIR` overrides). See
[`references/renderers.md`](references/renderers.md) for the interface,
backend notes, appearance semantics and HDRI conversion.

## Demonstration diversity (optional)

When collecting diverse manipulation demonstrations, compose with the
[`diversity`](../diversity/SKILL.md) skill: seeded tempo, path and grasp-pose
samplers, approach-axis grasp depth seating (`scripts/grasp_seating.py`,
orientation unchanged, bilateral closing probe), HDRI appearance variation
(on by default; consumed by the renderers, never by the expert), and a
mandatory unedited full-batch `collect_dataset` + `verify_dataset_replay`
after the final expert is fixed.

## Conventions that matter

- **Datasets never contain task labels.** No `success` / `failure` / `reward`
  keys or attrs in the HDF5 or in `ep_meta.facts`; labels come from the judge
  and are stored in a `*.labels.json` sidecar.
- **Every demo must replay exactly.** `replay.replay_demo` restores
  `states[0]`, executes only the stored `actions` and compares the full
  integration state with `states[t+1]` after every control step. There are no
  data hashes: the stepwise comparison (plus the recorded `asset_revisions`,
  `state_layout` and MuJoCo version) is what proves the model was rebuilt
  correctly. Judges, training and exports all consume replayed arrays.
- **Every task states an instruction.** `Task.instruction` is required;
  collection and export fail without it.
- **Judges are user-authored and frozen.** This skill only checks
  `FROZEN.sha256` and loads the module; do not write or edit judge code here.
- **Training methods are pluggable.** Register a method with
  `@register_training_method("name")` taking `(x, y, stats, settings, seed)
  -> (model, metrics)`; the built-in method is `"bc"`. Settings include
  `hidden_sizes`, `activation`, `updates`, `batch_size`, learning rates,
  weight decay, `obs_noise_std` (standardized-input noise) and `obs_std_floor`.
- **Seeds are recorded** in every demo's `ep_meta` and in every result file.

## Tests

```bash
python -m pytest -q scripts/test_flywheel.py scripts/test_replay.py \
    scripts/test_physical_checks.py scripts/test_robomimic_obs_export.py \
    scripts/test_lerobot_export.py scripts/test_renderers.py
```

Requirements: `mujoco>=4.1.0` (classic renderer; `mjrf` needs `mujoco>=4.2`,
which bundles Filament), `h5py`, `numpy`, `torch`; the LeRobot exporter and
its test also need `lerobot[dataset]==0.7.1`. `BlenderRenderer` needs the
optional `bpy` package (only exercised when installed; `test_renderers.py`
skips absence). The toy pendulum task in `scripts/test_flywheel.py` exercises
every module without external assets; HDRI appearance tests use the
repository `assets/hdri` files.
