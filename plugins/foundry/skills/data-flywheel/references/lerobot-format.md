# LeRobot export format (`foundry.lerobot_export.v2`)

`scripts/lerobot_export.py` converts one `foundry.robomimic_hdf5.v1` file
(see [dataset-format.md](dataset-format.md)) into a local
[LeRobot](https://github.com/huggingface/lerobot) dataset (codebase version
`v3.0`, written by `lerobot==0.7.1`). The export is entirely local/offline:
nothing is uploaded to the Hugging Face Hub. The source HDF5 is never modified.

```python
from lerobot_export import export_lerobot

export_lerobot(
    "generated/clean.hdf5", task, "generated/exports/clean_lerobot",
    labels_path="generated/clean.labels.json",   # optional sidecar
    filter_key=None, action_label=None,           # e.g. "subset25" / "noise30"
    cameras=None,                                 # None = task.cameras; () = no video
    image_size=(224, 224), robot_type="airbot_play_g2",
    renderer="auto",                              # "auto" | "mjrf" | "blender" | "mujoco"
)
```

`renderer` chooses the image backend (`renderers.py`; `"auto"` tries mjrf,
then blender, then mujoco). `"mjrf"` and `"blender"` apply the HDRI appearance
sampled into `ep_meta["scene"]["diversity"]["appearance"]` (normally by the
`diversity` skill) or the default preset when the demo has none; the classic
`"mujoco"` backend ignores appearance. See
[renderers.md](renderers.md).

The door/can closed-loop runners expose this as `--export lerobot` (off by
default; exports never change the closed-loop numbers).

## How frames are produced

Each selected demo is re-simulated with `replay.replay_demo` (exact replay,
per-step integration-state check). During that same replay the task cameras
are rendered once per control step **before** `actions[t]` is applied, so
`observation.images.<cam>[t]`, `observation.state[t]` and `action[t]` all
describe step `t`. A demo that fails replay aborts the export and removes the
partial output.

## Feature mapping

| source | LeRobot feature | per-frame shape | dtype | notes |
| --- | --- | --- | --- | --- |
| `obs_fn(arrays, meta)[t]` | `observation.state` | `(obs_dim,)` | `float32` | default `replay.generic_state_obs`: full `qpos[t]` + `qvel[t]` (task-agnostic); a task may pass its own (e.g. the 12-dim door observation) |
| `act_fn(arrays, meta)[t]` | `action` | `(act_dim,)` | `float32` | default `replay.raw_actions`: raw executed `ctrl`, not normalized; `action_label="noise30"` swaps in `action_labels/noise30` |
| rendered camera `<cam>` | `observation.images.<cam>` | `(H, W, 3)` | `video` | MP4 via LeRobot's video writer; default cameras = `Task.cameras` (door/can: `scene_cam`, `wrist_cam`), 224×224; frames come from `renderer` (`"auto"` → mjrf → blender → mujoco) |
| `foundry_meta.instruction` | frame `task` / `task_index` | string / `int` | — | natural-language instruction, stored in `meta/tasks.parquet` |
| `foundry_meta.control_dt_s` | `info.json: fps` | scalar | `int` | `1 / control_dt_s` must be a positive integer (0.02 s → 50) |
| demo order (`list_demos`, optional `filter_key`) | `episode_index` | — | — | demo `i` of the selection → `episode_index = i` |

No `reward`, `done`, `success` or other label features are written, and no
action normalization is applied (downstream decides).

## Layout

```text
<export>/
├── data/chunk-000/file-000.parquet
├── videos/observation.images.<cam>/chunk-000/file-000.mp4
├── meta/
│   ├── info.json, stats.json, tasks.parquet, episodes/...   # LeRobot
│   ├── foundry_manifest.json   # provenance + per-episode list (LeRobot ignores it)
│   └── foundry_labels.json     # judge labels sidecar, only with labels_path
```

### `meta/foundry_manifest.json`

```json
{
  "schema": "foundry.lerobot_export.v2",
  "task": "airbot-door",
  "instruction": "pull the door open by its handle",
  "source_file": "clean.hdf5",
  "source_schema": "foundry.robomimic_hdf5.v1",
  "filter_key": null, "action_label": null,
  "asset_revisions": {"airbot_play_g2": "main", "robosuite": "5ce6643f..."},
  "mujoco_version": "4.1.0",
  "fps": 50, "control_dt_s": 0.02, "robot_type": "airbot_play_g2",
  "features": {"observation.state": {...}, "action": {...}, "observation.images.scene_cam": {...}},
  "cameras": {"scene_cam": {"height": 224, "width": 224, "fovy_deg": 50.0,
                            "intrinsics": [[...]], "parent_body": "world", ...}},
  "renderer": "mjrf",
  "total_episodes": 200, "total_frames": 112000,
  "episodes": [{"episode_index": 0, "demo": "demo_0", "seed": 0, "frames": 560,
                "instruction": "pull the door open by its handle"}],
  "exporter": {"script": "lerobot_export.py", "lerobot_version": "0.7.1",
               "lerobot_codebase_version": "v3.0", "mujoco_version": "4.1.0", "numpy_version": "2.5.5"}
}
```

There are no hash fields; the per-episode `demo`/`seed` mapping leads back to
the source demo.

### `meta/foundry_labels.json`

`{"note": ..., "source_file": "clean.hdf5", "episodes": [{"episode_index", "demo", "seed", "success", "conditions", "failure_type"?}]}`
converted from the `*.labels.json` sidecar. These are not LeRobot features
and are not used for training by default.

## Loading and round-trip verification

```python
import os; os.environ["HF_HUB_OFFLINE"] = "1"
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset

meta = LeRobotDatasetMetadata("foundry/dataset", root=root)
ds = LeRobotDataset("foundry/dataset", root=root)
item = ds[0]          # observation.images.scene_cam: (3, 224, 224) float32 in [0, 1]
```

Round trip used by the tests and the door acceptance run: for every episode,
look up `demo` in `foundry_manifest.json`, read that demo from the source
HDF5, and call `replay.replay_demo(task, build, demo, meta, actions=<LeRobot float32 actions>)`;
then score the replayed arrays with the frozen judge and compare with the
labels sidecar. float32 rounding moves `qpos` by about `1e-7`; verdicts stay
the same.

Notes for `lerobot==0.7.1`:

- A feature with shape `(1,)` comes back as a 0-D tensor; use `.reshape(-1)`.
- Video frames are lossy (MP4); only state/action are compared bit-for-bit.
- LeRobot encodes videos in a process pool. On macOS (spawn start method)
  workers re-import the calling script, so call `export_lerobot` from inside
  an `if __name__ == "__main__":` guard (the closed-loop runners already do).

## Errors

`export_lerobot` raises (and removes any partial output) on: existing output
directory; missing/empty `instruction`; non-integer fps; unknown camera;
offscreen-render failure (headless hosts need `MUJOCO_GL=egl` or `osmesa`);
replay rejection; `obs_fn`/`act_fn` output that is not a finite numeric 2D
array, unequal frame counts, or dimensions that vary across episodes; a labels
sidecar without an entry for a selected demo.

## Dependencies

Python 3.13, `lerobot[dataset]==0.7.1` (pulls `datasets`, `pyarrow`, `av`,
`torchcodec`), `mujoco==4.1.0`, `h5py`, `numpy==2.5.5`, `torch==2.15.0`.
Use one environment for collection, replay and export: exact replay requires
the same MuJoCo version the data was collected with.

```bash
uv pip install "lerobot[dataset]==0.7.1" mujoco==4.1.0 h5py numpy==2.5.5 pytest
python -m pytest -q plugins/foundry/skills/data-flywheel/scripts/test_lerobot_export.py
```
