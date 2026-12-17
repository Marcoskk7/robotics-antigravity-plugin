# LeRobot export format (`foundry.lerobot_export.v1`)

`scripts/lerobot_export.py` converts a `foundry.dataset.v1` folder into a local
[LeRobot](https://github.com/huggingface/lerobot) dataset (codebase version
`v3.0`, written by `lerobot==0.7.1`) so the official LeRobot loader can read
and replay it. The export is entirely local/offline: nothing is uploaded to the
Hugging Face Hub.

## Feature mapping

The exporter is task-agnostic: it calls the same `obs_fn(arrays, manifest)` and
`act_fn(arrays, manifest)` callbacks as `train_student.load_dataset` for every
episode in manifest order.

| foundry source | LeRobot feature | Per-frame shape | dtype | Notes |
| --- | --- | --- | --- | --- |
| `obs_fn(arrays, manifest)[t]` | `observation.state` | `(obs_dim,)` | `float32` | one observation vector per control step |
| `act_fn(arrays, manifest)[t]` | `action` | `(act_dim,)` | `float32` | one action vector per control step |
| `entry["control_dt_s"]` | `info.json: fps` | scalar | `int` | `fps = 1 / control_dt_s`; must be positive integer and identical across episodes (0.02 s -> 50) |
| `entry["seed"]` + manifest order | episode boundary | — | — | manifest episode `i` becomes LeRobot `episode_index = i`; seed is preserved only in provenance |
| `manifest["task"]` | frame `task` / `task_index` | scalar | string / `int` | every frame gets `task_index = 0`; tasks stored in `meta/tasks.parquet` |

Frame alignment is `observation.state[t] = obs_fn(...)[t]` and
`action[t] = act_fn(...)[t]` for `t = 0 .. T-1` of the same episode. For
example, the toy task's `obs_fn` slices `qpos[:-1]`/`qvel[:-1]` so the `T`
observations line up with the `T` saved `ctrl` rows. The exporter does not
infer state/action timing; that convention belongs to the task callbacks.

LeRobot also adds these default per-frame fields automatically:

- `timestamp = frame_index / fps` (resets to 0 at each episode boundary)
- `frame_index` (0 .. T-1 within an episode)
- `episode_index` (0 .. N-1 in manifest order)
- `index` (global frame index across episodes)
- `task_index` (0 for the single task name)

Values returned by `obs_fn`/`act_fn` must be finite numeric 2D arrays
`(frames, dim)` with the same frame count and dimension across all episodes.
They are cast to `float32` to match official LeRobot numeric feature
conventions; source `float64` values are rounded to `float32` precision.

## Export layout

```text
<export>/
├── data/
│   └── chunk-000/
│       └── file-000.parquet          # one row per frame (all episodes)
├── meta/
│   ├── info.json                     # codebase_version v3.0, fps, features, counts
│   ├── stats.json                    # per-feature statistics written by LeRobot
│   ├── tasks.parquet                 # task string -> task_index mapping
│   ├── episodes/
│   │   └── chunk-000/
│   │       └── file-000.parquet      # per-episode lengths and frame ranges
│   └── foundry_manifest.json         # foundry provenance (see below)
```

The exported dataset contains only `observation.state` and `action` as user
features; task success/failure labels are never copied (foundry `labels.json`
stays in the source folder and is ignored).

## Provenance (`meta/foundry_manifest.json`)

Every export writes one provenance manifest mapping each LeRobot episode back
to its foundry seed and source arrays:

```json
{
  "schema": "foundry.lerobot_export.v1",
  "created_at": "2026-12-15T00:00:00+00:00",
  "task": "toy-pendulum",
  "source_dataset_schema": "foundry.dataset.v1",
  "source_manifest_sha256": "<sha256 of source manifest.json bytes>",
  "model_sha256": "<compiled model hash from manifest>",
  "judge_hashes": {"judge.py": "<sha256>"},
  "fps": 50,
  "control_dt_s": 0.02,
  "features": {
    "observation.state": {"dtype": "float32", "shape": [2], "names": null},
    "action": {"dtype": "float32", "shape": [1], "names": null}
  },
  "total_episodes": 3,
  "total_frames": 15,
  "episodes": [
    {
      "episode_index": 0,
      "seed": 2,
      "source_npz": "episode_000002.npz",
      "source_npz_sha256": "<sha256>",
      "frames": 6
    }
  ],
  "exporter": {
    "script": "lerobot_export.py",
    "script_sha256": "<sha256 of exporter source>",
    "lerobot_version": "0.7.1",
    "lerobot_codebase_version": "v3.0",
    "numpy_version": "2.5.5"
  }
}
```

- `source_manifest_sha256`, `model_sha256`, `task`, `fps`, and feature specs
  identify the exact source dataset and schema.
- `judge_hashes` comes from the optional `judge_hashes=` argument (for example
  the dict returned by `frozen_judge.load_frozen_judge`) or from a
  `judge_hashes` field in the source manifest; it is `null` when unavailable.
  Judge verdicts/labels are never exported.
- `episodes[]` is ordered by `episode_index` and records the foundry `seed`,
  source `npz` name, its `npz_sha256`, and frame count for each episode.

## Loading and replay verification

Use the official loader with the local `root`; the `repo_id` is just a local
label and no network access is needed. Setting `HF_HUB_OFFLINE=1` enforces
offline operation:

```python
import json
from pathlib import Path
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

root = Path("exports/clean")
meta = LeRobotDatasetMetadata("foundry/dataset", root=root)
dataset = LeRobotDataset("foundry/dataset", root=root)
provenance = json.loads((root / "meta" / "foundry_manifest.json").read_text())

assert meta.total_episodes == len(provenance["episodes"])
assert meta.fps == provenance["fps"]

cursor = 0
for episode in provenance["episodes"]:
    for t in range(episode["frames"]):
        item = dataset[cursor]
        obs = item["observation.state"].numpy()         # shape (obs_dim,)
        act = item["action"].numpy().reshape(-1)        # shape (act_dim,)
        assert int(item["episode_index"]) == episode["episode_index"]
        assert int(item["frame_index"]) == t
        # compare obs/act with obs_fn/act_fn on
        # foundry.read_episode(source_folder, manifest["episodes"][episode["episode_index"]])
        cursor += 1
```

Notes for `lerobot==0.7.1`:

- A feature with shape `(1,)` is stored as a scalar in `meta/info.json` and
  returns a 0-D tensor from `LeRobotDataset[index]`; call `.reshape(-1)` to get
  the `(1,)` vector back.
- `dataset[cursor]` returns PyTorch tensors for numeric fields and a string for
  `task`; `.numpy()` gives `float32` arrays with the exact values written from
  the source (after the float32 cast).
- Replay checks compare frames in global `index` order against the source
  arrays sliced per episode using the provenance seed mapping; timestamps must
  equal `frame_index / fps` and reset at every episode boundary.

## Input validation and errors

`export_lerobot(folder, obs_fn, act_fn, output, *, repo_id=..., judge_hashes=...)`
validates all input before creating `output` and raises explicitly on:

- missing `manifest.json` (`FileNotFoundError`) or unsupported/malformed schema;
- duplicate seeds, missing episode metadata fields, `model_sha256` mismatch
  between manifest and episode entry, or missing episode `npz`;
- episode `npz_sha256` mismatch or embedded `seed`/`model_sha256` mismatch
  (checked by `dataset.read_episode`);
- inconsistent or non-positive `control_dt_s`, or a value giving non-integer
  `fps`;
- `obs_fn`/`act_fn` output that is not a non-empty finite numeric 2D array,
  unequal observation/action frame counts, or varying feature dimensions across
  episodes;
- an existing output directory (`FileExistsError`).

## Dependencies and versions

Tested with Python 3.13, `lerobot[dataset]==0.7.1` (LeRobot dataset codebase
`v3.0`; extra pulls in `datasets 5.2.0`, `pyarrow 26.0.1`, `pandas 3.1.2`,
`av 15.1.0`, `torch 2.15.0`), `numpy 2.5.5`, `mujoco 3.17.0`.

```bash
uv pip install "lerobot[dataset]==0.7.1" mujoco==3.17.0 numpy==2.5.5 pytest
.venv/bin/python -m pytest -q plugins/foundry/skills/data-flywheel/scripts/test_lerobot_export.py
```

The `[dataset]` extra is required by `lerobot.datasets` (bare `lerobot` lacks
`datasets`/`av` and cannot import the loader).

## Limitations and extension points

- **State + action only, no camera streams.** `foundry.dataset.v1` has no
  image/render fields, so the export intentionally does not fabricate
  `observation.images.*` features or video files. When a task starts recording
  camera frames, extend the exporter with `observation.images.<camera>` video
  features plus `use_videos=True` and LeRobot's video writer; the state/action
  mapping and provenance schema remain unchanged.
- **Labels stay out of the dataset.** `labels.json`, judge verdicts, and
  reward/success flags are never written into LeRobot arrays/features; keep
  them alongside the export via `meta/foundry_manifest.json` provenance and the
  source folder.
- **Precision.** Numeric features are `float32` as required by official LeRobot
  conventions; source `float64` callback outputs are rounded once on export.
- **FPS and scope.** One task per exported dataset; `fps` must be a positive
  integer derived from `control_dt_s`; the output directory must not exist.
- **No hub sync.** The exporter never calls the Hugging Face Hub; loading with
  `root=` works offline (`HF_HUB_OFFLINE=1`).
