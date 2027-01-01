# robomimic full-observation export

`scripts/robomimic_obs_export.py` is a pure-MuJoCo counterpart of robomimic's
[`dataset_states_to_obs.py`](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/dataset_states_to_obs.py).
It reads one `foundry.robomimic_hdf5.v1` file and writes a new HDF5 with
`obs/` (and optionally `next_obs/`) filled in, ready for robomimic's
`SequenceDataset`. robomimic itself is not imported or installed (its pinned
`huggingface_hub` conflicts with LeRobot).

```python
from robomimic_obs_export import export_robomimic_obs

export_robomimic_obs(
    "generated/clean.hdf5", task, "generated/exports/clean_robomimic_obs.hdf5",
    filter_key=None,          # e.g. "subset25": export only those demos
    cameras=None,             # None = task.cameras; () = low-dim only
    image_size=(224, 224),
    include_next_obs=False,
    renderer="auto",          # "auto" | "mjrf" | "blender" | "mujoco" (see renderers.md)
)
```

The door/can runners expose it as `--export robomimic_obs` (off by default).

## Output

| Path | Content |
| --- | --- |
| `data.attrs` | copied from the source (`total`, `env_args`, `foundry_*`) + `foundry_export` (source file, time, exporter, filter key, obs keys, image size, renderer) |
| `data/demo_<i>` | same names as the source; `states`, `final_state`, `actions`, `action_labels/`, `expert/` and all attrs copied |
| `demo/obs/state` | `obs_fn(arrays, meta)`; default full `qpos` + `qvel` before each action |
| `demo/obs/<cam>_image` | `uint8 (N, H, W, 3)`, gzip; default `scene_cam_image` and `wrist_cam_image` at 224×224 |
| `demo/next_obs/...` | optional; state after each action, images shifted by one (last frame repeated) |
| `demo.attrs["camera_info"]` | JSON per camera: size, `fovy_deg`, pinhole intrinsics, parent body, pose in parent, initial world pose |
| `mask/<key>` | copied; restricted to the exported demos when `filter_key` is given |

Not written: `rewards`, `dones` (robomimic fills zeros when they are missing).
Actions stay raw `ctrl`: if you train with robomimic, enable action
normalization in the config (`train.action_config[<key>]["normalization"] =
"min_max"`). robomimic's `get_dataset_info.py` will warn that actions are
outside `[-1, 1]`; that helper is not used by training.

## Differences from `dataset_states_to_obs.py`

| | robomimic | foundry |
| --- | --- | --- |
| how observations are produced | `reset_to(states[t])` for every frame, `env.step(actions[-1])` only at the end | **dynamics replay**: restore `states[0]`, execute `actions`, compare the full integration state with `states[t+1]` every step (error `< 1e-12`, otherwise abort) |
| environment | robosuite env rebuilt from `env_args` + `model_file` | the task's own `Task.build()`, checked against recorded `asset_revisions`, `state_layout`, MuJoCo version |
| `states` | `[time, qpos, qvel]` | full `mjSTATE_INTEGRATION` (layout in `foundry_meta.state_layout`) |
| `rewards` / `dones` | written from the env | not written |

## Size and time

Two 224×224 cameras are about 150 KB per frame per camera before
compression. A 200-demo door dataset (560 steps) is several GB even with
gzip, and rendering takes roughly 3–4 s per demo, so the export is opt-in.
The default `renderer="auto"` uses mjrf (Filament, with the episode's HDRI
appearance), then Blender Cycles, then the classic `mujoco.Renderer`; with the
classic backend headless hosts need `MUJOCO_GL=egl` (or `osmesa`). Rendering
failures raise instead of silently dropping cameras.
