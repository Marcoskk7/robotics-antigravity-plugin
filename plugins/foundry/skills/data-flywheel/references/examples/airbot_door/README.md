# Example task: AIRBOT Play + G2 opens a Robosuite door

This folder is a concrete instantiation of the data-flywheel `Task` hooks for
an articulated task. It is an example (not a skill): the generic pipeline
modules in `data-flywheel/scripts/` stay robot- and task-agnostic.

- `task.py` — `make_task(asset_xml)` builds the `Task` hooks:
  - scene: AIRBOT Play + G2, Robosuite `arenas/table_arena.xml` (ceramic
    table, tiled floor, plaster walls, skybox and light; attached under the
    `arena/` prefix and shifted so the table top is at `z = 0` and spans
    `x ∈ [-0.04, 0.76] m`), and Robosuite `objects/door.xml` on a mocap
    anchor. Both assets are fetched from the pinned Robosuite revision
    (`5ce6643f3092639d08f7b0f90ed1c6a84f50552c`) into the `asset-intake`
    cache; no scene geometry is hand-written. The model's `statistic`
    (center `(0.42, 0, 0.22)`, extent `0.75`) frames the default free camera
    on the robot and door.
  - door kinematics: `asset/hinge` is a vertical `z` hinge with damping 1 and
    frictionloss 1; Robosuite's `door.xml` omits `<compiler angle="radian"/>`,
    so `task.py` sets the joint range so the compiled range is `0..0.4 rad`
    and verifies it at build time. Each seed randomizes the door anchor
    `x ∈ [0.63, 0.69] m`, `y ∈ [0.04, 0.16] m`,
    `yaw ∈ [-0.10, 0.10] rad`, `z ∈ [0.29, 0.33] m`, the initial 6-joint arm
    pose by `±0.30 rad` around the canonical start configuration, and the
    pull target angle `θ ∈ [0.32, 0.41] rad` (all above the judge's 0.30 rad
    open threshold). The nominal anchor height is `DOOR_ANCHOR_Z = 0.30 m`.
  - deterministic expert (`560` control steps at `control_dt = 0.02 s`):
    joint-space approach to a side pre-grasp, Cartesian insert onto the
    handle bar, close, pull along the hinge arc to the sampled target angle,
    hold, open, retreat 5 cm along the door normal, settle. IK branch
    selection uses a fixed deterministic restart sequence and checks the
    full insert+arc kinematic residual before choosing a branch.
  - failures (`transform(plan, failure_type)`): `miss_handle` (grasp/pull
    offset 6 cm outward from the handle), `never_close` (gripper stays open),
    `partial_open` (pull target 0.15 rad, below the 0.30 rad judge threshold).
  - state arrays include `door_angle_rad`, `door_angular_velocity_rad_s`,
    `handle_pose`, `tcp_pose`, gripper opening, finger-door contact counts/
    forces and packed contact arrays. No task labels are stored in arrays or
    facts.
  - observation helpers: 12-dim observation = 3 door anchor xyz + 1 door yaw
    + 6 initial arm qpos + 1 pull target angle + 1 `episode_step / 560`;
    actions = 7 absolute ctrl dimensions (6 arm + gripper). Current-state
    features (arm qpos / handle pose / door angle) are intentionally not in
    the observation: the expert is a deterministic open-loop plan conditioned
    on the initial scene, and absolute joint targets trained with current
    joint positions learned to copy the lagging arm state instead of tracking
    the plan. The initial scene plus time observation matches the expert's
    actual inputs; the 12k fixed recipe trains to low error while scene
    coverage (200 vs 25 demonstrations) still controls held-out success.
  - `make_scorer(judge_dir)` loads the frozen judge via `frozen_judge`.
  - instruction (`Task.instruction`, required): `pull the door open by its
    handle`; `asset_revisions` = AIRBOT asset revision + Robosuite revision.
  - cameras (`Task.cameras`): fixed third-person `scene_cam` added in
    `build()` (`pos = [-0.45, -0.75, 0.95]`, looking at `[0.38, 0.05, 0.18]`,
    `fovy = 50`; sees the arm base, the arm, the handle and the door panel)
    and the robot's `wrist_cam`. Cameras do not affect dynamics.
- `judge/` — frozen door judge (`judge.py`, `test_judge.py`, `FROZEN.sha256`,
  `README.md`). **Do not edit**; the skill verifies `FROZEN.sha256` before
  every call. The judge was written by the agent and frozen on 2026-12-17
  under an explicit one-off user authorization that overrides the default
  `AGENTS.md` rule.
- `train_seeds.json` (200 seeds) / `held_out_seeds.json` (50 seeds) — fixed
  seed lists.
- `run_closed_loop.py` — single-command closed-loop runner and CLI entry point
  (P0-1): collect → replay admission → frozen-judge labels → degrade → BC
  training → locked held-out evaluation → `results.json` +
  `wilson_table.md`. Implementation is split across
  `closed_loop_common.py` (constants, recipe, asset resolution, seeds),
  `closed_loop_data.py` (collection, replay, labels, degradations),
  `closed_loop_student.py` (BC training, checkpoint locking, evaluation),
  `closed_loop_report.py` (aggregation, Wilson table, provenance payloads) and
  `closed_loop_pipeline.py` (pipeline stages); `provenance.source_sha256`
  records hashes of all these files.
- `test_closed_loop.py` — fast unit tests for the runner (no asset download or
  full training).

## Closed-loop runner

From the `repos/rap-wt-door-closed-loop` repository root:

```bash
python plugins/foundry/skills/data-flywheel/references/examples/airbot_door/run_closed_loop.py \
  [--asset-xml <door.xml>] \
  [--output-dir <output_dir>] \
  [--export lerobot,robomimic_obs]
```

- `--asset-xml` defaults to the pinned Robosuite cache entry for
  `objects/door.xml`; if missing, `asset-intake`'s `fetch_robosuite_asset`
  downloads the pinned asset and its referenced files.
- `--output-dir` defaults to `generated/` in this folder (gitignored).
- `--export` (off by default) exports `clean.hdf5` after the run to
  `exports/clean_lerobot/` (LeRobot v3.0, `scene_cam` + `wrist_cam` videos at
  224×224, instruction as `task`, labels sidecar) and/or
  `exports/clean_robomimic_obs.hdf5` (robomimic `obs/` with rendered
  images). Exports never change the closed-loop numbers.

The single command performs:

1. Validate `train_seeds.json` (200 unique seeds). The held-out seed file is
   **not read until all 12 final student checkpoints are trained and hash
   verified/locked**; then validate `held_out_seeds.json` (50 unique seeds,
   disjoint from train).
2. Collect 200 clean demonstrations into `clean.hdf5` (robomimic layout, see
   `../../dataset-format.md`), admit every demo by exact replay
   (`replay.replay_demo`: full integration-state comparison after every
   control step, threshold `1e-12`; any rejection raises), and compute
   `replay_pass_rate`. The mocap anchor pose is part of the integration state,
   so replay reconstructs the same door placement.
3. Score the **replayed** arrays of every clean demo with the frozen judge
   loaded through `airbot_door/task.py:make_scorer`; labels are written to
   `clean.labels.json` (never inside the HDF5).
4. Degrade clean data:
   - `noise30`: `write_noise_labels(clean.hdf5, fraction=0.30, rng_tag=30)`
     adds `action_labels/noise30` to every clean demo (training-only labels;
     the executed actions and states stay clean);
   - `subset25`: `write_subset_mask(clean.hdf5, count=25,
     selection_seed=20261214)` writes the filter key `mask/subset25`;
   - `failures`: `np.random.default_rng(20261215).permutation(train_seeds)[:60]`
     with 20 seeds each for `miss_handle`, `never_close`, `partial_open`;
     collected with the failure transform bound via `dataclasses.replace`,
     scored with the frozen judge (any successful candidate raises),
     replay-verified, and written to `failures.hdf5` + `failures.labels.json`;
   - `mixed_fail`: `mix_failed_dataset(clean.hdf5, failures.hdf5,
     mixed_fail.hdf5)` copies demos into a separate file, plus frozen-judge
     labels (140 successes / 60 failures expected).
5. Train the fixed `time_absolute_noise_rawstd` BC recipe for 4 datasets × 3
   training seeds `(17, 29, 43)`: 12-dim observations (door anchor xyz, door
   yaw, initial arm qpos, pull target angle, episode step / 560), 7-dim
   absolute actions; per-dataset training-only mean/std with min std `1e-6`;
   MLP `[128, 128, 128]` SiLU; Adam, batch 512, 12000 updates, MSE on
   standardized actions, cosine lr `0.001 → 0.0001`, weight decay 0,
   `obs_noise_std = [0.002]*4 + [0.01]*6 + [0.002, 0.0]`
   `obs_std_floor = 1e-6`; CPU single thread, deterministic algorithms, fixed
   final weights (no early stopping or model selection).
6. Evaluate all 12 locked students on the same 50 held-out seeds (560 control
   steps each, closed-loop, frozen judge). Aggregate each group with
   `evaluate.wilson(successes, 150)`, `success_rate_mean` over the 3 training
   seeds, `clean_minus_dataset_pp` and `gap_at_least_20pp = gap >= 20 - 1e-10`.

Outputs under `--output-dir` (default `generated/`):

- `results.json` — provenance (judge hashes, asset revisions, seed hashes,
  source hashes, versions, timings, platform, door/arena XML hashes and
  Robosuite revision, dataset file names), four-group Wilson table data and
  `all_degraded_gap_at_least_20pp`.
- `wilson_table.md` — four-group table with Wilson 95% CIs, gap threshold
  flags, failed-condition counts and failure combinations.
- `clean.hdf5` (with `action_labels/noise30` and `mask/subset25`),
  `failures.hdf5`, `mixed_fail.hdf5` and their `*.labels.json` sidecars.
  Students load `clean` = `clean.hdf5`, `noise30` = `clean.hdf5` +
  `action_label="noise30"`, `subset25` = `clean.hdf5` +
  `filter_key="subset25"`, `mixed_fail` = `mixed_fail.hdf5`.
- `students/<dataset>/seed_<seed>.pt` + per-model JSON,
  `student_training.json`, `student_evaluation.json`,
  `evaluation/<dataset>/train_<seed>/results.json`, `student_data.json`.

## One-page batch report

After `run_closed_loop.py` has finished, from the repository root:

```bash
python plugins/foundry/skills/data-flywheel/references/examples/airbot_door/make_batch_report.py \
  [--output-dir <output_dir>]
```

`make_batch_report.py` uses the shared `data-flywheel/scripts/batch_report.py`
and writes, into the same output folder, `batch_report.md` plus
`batch_report/*.png`:

1. the four headline numbers (expert success rate, demonstrations, replay pass
   rate, student held-out success per dataset) with Wilson 95% CIs;
2. a keyframe mosaic (`batch_report/mosaic.png`): 2 expert demos, one
   successful and one failed student held-out rollout, 6 keyframes each;
3. a failure taxonomy (failed frozen-judge condition sets) with counts per
   training dataset / injected failure type and one keyframe strip per
   category.

Keyframes are rendered with `mujoco.Renderer` while replaying: expert and
injected-failure demos are read from `clean.hdf5` / `failures.hdf5` and
replayed through the shared `replay.py` (full integration state must match the
recorded `states` after every control step); verdicts come from
`clean.labels.json` / `failures.labels.json`. Student rollouts are re-run from the locked checkpoints and
their frozen-judge verdict must match `student_evaluation.json`. On macOS no
`MUJOCO_GL` is needed; on headless Linux set `MUJOCO_GL=egl` (or `osmesa`).
Requires Pillow.

Fast tests:

```bash
python -m pytest plugins/foundry/skills/data-flywheel/references/examples/airbot_door/test_closed_loop.py -q
python -m pytest plugins/foundry/skills/data-flywheel/references/examples/airbot_door/judge/test_judge.py -q
```
