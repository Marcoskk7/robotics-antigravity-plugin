# Episode & dataset format (`foundry.dataset.v1`)

One folder per dataset variant: `clean`, `noise30`, `subset25`, `mixed_fail`, ...
Generated folders are never committed; they are reproducible from the task hooks.

## Folder layout

```text
<dataset>/
├── manifest.json            # schema, model_sha256, episodes[], model metadata
├── episode_%06d.npz         # arrays for one episode (seed = 0-padded id)
├── episode_%06d.json        # per-episode metadata
├── episode_%06d.facts.json  # raw numerical facts (never task labels)
└── labels.json              # optional, from the user-authored frozen judge
```

## `episode_%06d.npz`

| Field | Shape | Meaning |
| --- | --- | --- |
| `initial_qpos`, `initial_qvel` | `(nq,)`, `(nv,)` | state before the first `mj_step` |
| `initial_integration_state` | `(mj_stateSize, )` | full `mjSTATE_INTEGRATION` before the first step |
| `ctrl` | `(steps, nu)` | control applied at each control step |
| `qpos`, `qvel` | `(steps + 1, nq)`, `(steps + 1, nv)` | trailing state; row 0 is the initial state |
| `seed` | scalar | task seed |
| `model_sha256` | scalar string | `episode.model_hash(model)` |
| `phase_id`, `phase_name` | `(steps,)` | phase index and name per step (from `ExpertStep.name`) |
| task state fields | task-defined | whatever `Task.state()` returns and `Task.pack()` produces |
| expert extras | `(steps, ...)` | whatever `ExpertStep.extra` carries (e.g. `tcp_target_m`, `ik_residual`) |
| initial extras | task-defined | whatever `Task.initial_arrays()` returns (e.g. `target_xy_m`) |

All float arrays are `float64` and finite; `collect_episode` raises on non-finite
values instead of dropping an episode. Fields are never labelled with task
outcome (`success` / `failure` / `reward` / `done` / `label`).

## `episode_%06d.json`

```json
{
  "seed": 0,
  "npz": "episode_000000.npz",
  "npz_sha256": "...",
  "facts": "episode_000000.facts.json",
  "model_sha256": "...",
  "scene": {"target_xy_m": [0.3, -0.1]},
  "control_dt_s": 0.02,
  "physics_dt_s": 0.002,
  "steps": 740,
  "wall_seconds": 1.0,
  "phase_names": ["approach", "descend", "..."],
  "integration_state_type": 0
}
```

`npz_sha256` and `model_sha256` are checked by `dataset.read_episode` and
`collect.replay_dataset_episode` before any data is trusted.

To convert a folder to the official LeRobot `v3.0` dataset format
(`observation.state` + `action` features, with a per-episode provenance
manifest), see [lerobot-format.md](lerobot-format.md).

## `manifest.json`

- `schema` — `foundry.dataset.v1`
- `task` — task name
- `model_sha256` — compiled-model hash of the task scene (MJB SHA-256)
- `episodes[]` — the per-episode metadata objects above
- `total_seconds`, `wall_seconds`
- `actuator_names`, `geometry_names`, `qpos_joints` (`name`, `qpos_address`, `dof_address`), `ctrl_range`
- task/robot extras (e.g. finger contact geometry ids)

Degraded variants add provenance fields: `source_manifest_sha256`,
`definition`, `selection_seed`, `seeds`, `variant`, `failure_fraction`,
clipping/noise statistics (`write_noise_dataset`) etc.

## Replay contract

`replay_dataset_episode(model, folder, entry, control_dt, threshold=1e-12)`:
1. checks `entry["npz_sha256"]` and the compiled model hash against
   `entry["model_sha256"]`;
2. restores `initial_integration_state` into a fresh `MjData`;
3. applies each saved `ctrl` for `round(control_dt / model.opt.timestep)` physics
   steps and compares `qpos`/`qvel` against the recorded rows;
4. accepts only if the maximum absolute error is `< threshold`.

The threshold is a same-machine determinism bound, not a task quality metric.
