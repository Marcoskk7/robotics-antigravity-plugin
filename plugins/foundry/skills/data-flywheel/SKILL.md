---
name: data-flywheel
description: >-
  Robot- and task-agnostic data flywheel for MuJoCo: collect replay-verified
  demonstration datasets from any task, degrade datasets (action-label noise,
  subsets, failed-demonstration mixing), train student policies with
  pluggable methods, and evaluate them against a user-authored frozen judge.
  Use when turning a simulation task into a dataset, training or evaluating a
  student policy, or running degradation comparisons. Don't use for writing a
  task judge or a task's scene/expert hooks.
metadata:
  publisher: marcos
---

# Data Flywheel: collect → degrade → train → evaluate

This is a capability skill. Nothing here knows a particular robot or task.
A task plugs in through `scripts/task.py: Task` and the rest of the pipeline
is reused:

| Hook | Contract |
| --- | --- |
| `build()` | `-> (model, robot, properties, model_hash)` |
| `initialize(model, robot, properties, seed)` | `-> (MjData, scene)`; deterministic in `seed` |
| `expert(model, data, robot, properties, scene)` | yields `ExpertStep(name, ctrl, extra=None)`; one `ctrl` per control step |
| `state(model, data, robot)` | `-> Mapping` of numeric per-step fields; first call is before the first `mj_step` |
| `pack(states)` (optional) | custom conversion of the state list; default column-stacks uniform fields |
| `facts(arrays, scene)` (optional) | raw numerical facts (never labels) |
| `initial_arrays(data, scene)` (optional) | extra episode-level constants (e.g. target position) |
| `manifest_extras(model, robot)` (optional) | extra fields stored once in `manifest.json` |

Nothing here is tied to a particular robot or task: the robot is whatever the
task's `build()` / `initialize()` hooks supply (from any robot skill, a
Menagerie model, or your own adapter). Compose with `asset-intake` when the
task needs Robosuite / SimReady assets.

## Modules

| File | Role |
| --- | --- |
| `scripts/task.py` | `Task` and `ExpertStep` dataclasses |
| `scripts/episode.py` | Standalone trajectory recorder + strict replay (`Recorder`, `model_hash`, `replay_episode`) |
| `scripts/dataset.py` | Dataset folder IO (`read_manifest`, `read_episode`, `sha256`, `write_json`) |
| `scripts/collect.py` | `collect_episode`, `collect_dataset`, `replay_dataset_episode` |
| `scripts/degrade.py` | `noisy_actions`, `write_noise_dataset`, `write_subset_dataset`, `mix_failed_dataset` |
| `scripts/frozen_judge.py` | Verify `FROZEN.sha256` and load the user-authored judge; re-verifies before every call |
| `scripts/train_student.py` | `load_dataset`, `normalize`, `Student`, `train`, `save_checkpoint`; `TRAINING_METHODS` registry |
| `scripts/evaluate.py` | `rollout` (closed-loop policy), `wilson`, `summarise` |
| `scripts/batch_report.py` | One-page batch report: MuJoCo offscreen keyframe mosaic from replayed trajectories, four headline numbers with Wilson 95% CIs, failure taxonomy with example keyframes (`scripts/test_batch_report.py`; Pillow; headless Linux needs `MUJOCO_GL=egl`) |
| `scripts/lerobot_export.py` | Export a `foundry.dataset.v1` folder to local LeRobot `v3.0` format (`observation.state`, `action`) with provenance (`scripts/test_lerobot_export.py`) |
| `scripts/predicates.py` | Success-predicate implementations and `PREDICATES` registry (`contact` user-authored; other four agent-drafted pending user review); tests in `scripts/test_predicates.py` |
| `scripts/test_flywheel.py` | Self-contained tests on a toy pendulum task |
| `references/dataset-format.md` | Episode/manifest schema |
| `references/lerobot-format.md` | foundry ↔ LeRobot feature mapping, provenance schema, loader/replay, limitations |
| `references/predicates.md` | Predicate contracts, available state fields, and review notes |
| `references/examples/airbot_can/` | One worked example task (optional), seeds, and frozen user-authored judge |
| `references/examples/airbot_allegro_can/` | Trimmed hooks-only example: AIRBOT Play + Allegro v3 right hand can pick-and-place, reuses the frozen `airbot_can` judge |

## Typical pipeline

```python
import sys
sys.path.insert(0, "<plugin>/skills/data-flywheel/scripts")
from collect import collect_dataset, replay_dataset_episode
from degrade import write_noise_dataset, write_subset_dataset, mix_failed_dataset
from frozen_judge import load_frozen_judge
from train_student import load_dataset, normalize, train, save_checkpoint
from evaluate import rollout, summarise

task = ...  # your Task hooks (see references/examples/airbot_can/task.py)

# 1. Collect + replay-verify (reject nothing silently; raise/fail loudly)
manifest = collect_dataset(task, seeds=range(200), folder="data/clean", progress=True)
model = task.build()[0]
for entry in manifest["episodes"]:
    result = replay_dataset_episode(model, "data/clean", entry, task.control_dt)
    if not result["accepted"]:
        raise RuntimeError(result)

# 2. Optional separate labels with the user-authored frozen judge
judge, hashes = load_frozen_judge("<task>/judge")
# judge(arrays, scene) -> verdict with .success /.conditions / .values
# labels live in labels.json, never inside the dataset arrays

# 3. Degrade
write_noise_dataset("data/clean", "data/noise30", fraction=0.30)
write_subset_dataset("data/clean", "data/subset25", count=25, selection_seed=20261214)
mix_failed_dataset("data/clean", "data/failures", "data/mixed_fail")

# 4. Train a student (obs_fn / act_fn come from the task)
obs, acts, manifest = load_dataset("data/clean", task_obs_fn, task_act_fn)
x, obs_mean, obs_std = normalize(obs)
y, act_mean, act_std = normalize(acts)
stats = {"obs_mean": obs_mean, "obs_std": obs_std, "act_mean": act_mean, "act_std": act_std}
model, metrics = train("bc", x, y, stats, settings, seed=17)
path = save_checkpoint(model, stats, settings, "students/clean", 17, dataset="clean")

# 5. Closed-loop evaluation
from train_student import Student
policy_model = Student(obs.shape[1], acts.shape[1]).eval()
policy_model.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
def policy(step, model, data, robot, scene, last):
    ...  # build obs via task observation, output ctrl
arrays, scene = rollout(task, policy, seed, steps=740)
verdict = judge(arrays, scene)
```

## Conventions that matter

- **Datasets never contain task labels.** No `success` / `failure` / `reward`
  fields in episode arrays or facts; labels come from the judge and are stored
  separately (`labels.json`).
- **Every episode must be replayable.** `replay_dataset_episode` replays from
  the saved `initial_integration_state` using only the recorded `ctrl` and
  checks the model hash first. Standalone `episode.Recorder` /
  `replay_episode` offer a stricter full-state trajectory format for probes.
- **Judges are user-authored and frozen.** This skill only checks
  `FROZEN.sha256` and loads the module; do not write or edit judge code here.
- **Training methods are pluggable.** Register a method with
  `@register_training_method("name")` taking `(x, y, stats, settings, seed)
  -> (model, metrics)`; the built-in method is `"bc"`. Settings include
  `hidden_sizes`, `activation`, `updates`, `batch_size`, learning rates,
  weight decay, `obs_noise_std` (standardized-input noise) and `obs_std_floor`.
- **Seeds and hashes are recorded** in every episode metadata and result file.

## Tests

```bash
python scripts/test_flywheel.py -v
```

Requirements: `mujoco`, `numpy`, `torch` (see `python scripts/test_flywheel.py`
for a toy task that exercises every module without external assets).
