# Example task: AIRBOT Play + G2 can pick-and-place

This folder shows one concrete instantiation of the data-flywheel `Task`
hooks. It is an example (not a skill): the pipeline modules in
`scripts/` stay robot- and task-agnostic.

- `task.py` — `make_task(asset_dir)` builds the `Task` hooks:
  - scene: table + SimReady can + target zone + AIRBOT Play & G2
  - robot adapter from `airbot-play-g2`
  - physics gate from `asset-intake`
  - deterministic expert schedule (`approach` … `settle`), 740 control steps
    at `control_dt = 0.02 s`
  - observation/action helpers for a student policy
  - `make_scorer(judge_dir)` loads the user-authored frozen judge
  - `transform(schedule, failure_type)` builds the three failure modes
    (`outside_target`, `never_close`, `never_release`)
- `judge/` — the user-authored judge (`judge.py`, `test_judge.py`,
  `FROZEN.sha256`, `README.md`, `REPORT_judge.md`). **Do not edit**; the skill
  verifies `FROZEN.sha256` before every call.
- `train_seeds.json` (200 seeds) / `held_out_seeds.json` (50 seeds) — fixed
  seed lists.
- `run_closed_loop.py` — single-command closed-loop runner and CLI entry point
  (P0-2 + P0-1): collect → replay admission → frozen-judge labels → degrade →
  BC training → locked held-out evaluation → `results.json` +
  `wilson_table.md`. The implementation is split across
  `closed_loop_common.py` (constants, recipe, asset resolution, seeds),
  `closed_loop_data.py` (collection, replay, labels, degradations),
  `closed_loop_student.py` (BC training, checkpoint locking, evaluation),
  `closed_loop_report.py` (aggregation, Wilson table, provenance payloads) and
  `closed_loop_pipeline.py` (pipeline stages); `provenance.source_sha256`
  records hashes of all these files.
- `test_closed_loop.py` — fast unit tests for the runner (no asset download or
  full training).

`asset_dir` is the SimReady can MJCF folder produced by the `asset-intake`
skill (needs `model.xml` or `can.xml` plus `properties.json`).

## Closed-loop runner

From the repository root:

```bash
python plugins/foundry/skills/data-flywheel/references/examples/airbot_can/run_closed_loop.py \
  [--asset-dir <can_mjcf_dir>] \
  [--output-dir <output_dir>]
```

Defaults are the full experiment scale and are not shrunk for verification:

- `--asset-dir` defaults to the `asset-intake` cache at
  `~/.cache/foundry/assets/simready/food_beverage_can_c01_mjcf` (honouring
  `FOUNDRY_ASSET_CACHE` / `XDG_CACHE_HOME`). If that folder is missing, the
  runner fetches `food_beverage_can_c01` at the pinned SimReady revision
  (BOM-verified) and converts it with `convert_simready_to_mjcf`
  (`body_name="can"`, `freejoint=True`, `model_name="simready_c01"`). The
  converter reads `.metadata/` from the fetched package root. The AIRBOT Play
  + G2 asset is resolved/fetched by `airbot-play-g2` into
  `~/.cache/foundry/assets/airbot_play_g2`.
- `--output-dir` defaults to `generated/` in this folder (gitignored).

The single command performs:

1. Validate `train_seeds.json` (200 unique seeds). The held-out seed file is
   **not read until all 12 final student checkpoints are trained and hash
   verified/locked**; then validate `held_out_seeds.json` (50 unique seeds,
   disjoint from train). Held-out scenarios are never used for training,
   early stopping, or model selection.
2. Collect 200 clean demonstrations with `collect_dataset` (no filtering of
   clean task outcomes), admit every clean episode by exact replay
   (`replay_dataset_episode`, threshold `1e-12`; any rejection raises), and
   compute `replay_pass_rate`.
3. Score clean episodes with the frozen judge loaded through
   `airbot_can/task.py:make_scorer` / `frozen_judge` (hashes verified before
   and after import and on every call). Labels are written to
   `labels.json`; trajectory arrays/facts never contain task labels. This
   gives `expert_success_rate`.
4. Degrade clean data:
   - `noise30`: `write_noise_dataset(..., fraction=0.30, rng_tag=30)`;
   - `subset25`: `write_subset_dataset(..., count=25, selection_seed=20261214,
     variant="subset25")`;
   - `failures`: `np.random.default_rng(20261215).permutation(train_seeds)[:60]`
     with 20 seeds each for `outside_target`, `never_close`, `never_release`;
     collected through `collect_dataset` with the `transform` expert hook
     bound via `dataclasses.replace`, scored with the frozen judge (any
     successful candidate raises), replay-verified, and written with
     `labels.json`;
   - `mixed_fail`: `mix_failed_dataset(clean, failures, mixed_fail)` plus
     frozen-judge labels (d1 reference: 140 successes / 60 failures).
5. Train the fixed `time_absolute_noise_rawstd` BC recipe for 4 datasets × 3
   training seeds `(17, 29, 43)`: 17-dim observations (6 arm qpos, gripper
   opening, can pose xyz/wxyz with `w >= 0`, target xy, `episode_step / 740`),
   7-dim absolute actions (6 arm ctrl + gripper ctrl); per-dataset training
   mean/std with min std `1e-6`; MLP `[128, 128, 128]` SiLU; Adam, batch 512,
   12000 updates, MSE on standardized actions, cosine lr `0.001 → 0.0001`,
   weight decay 0, `obs_noise_std = [0.01]*6 + [0.002] + [0.002]*3 +
   [0.01]*4 + [0.0]*3`, `obs_std_floor = 1e-6`; CPU single thread,
   deterministic algorithms, fixed final weights (no early stopping or model
   selection). Checkpoints and `student_training.json` are saved.
6. Evaluate all 12 locked students on the same 50 held-out seeds (740 control
   steps each, closed-loop, frozen judge). Per-model per-seed verdicts
   (including all `conditions` and `values`) go to
   `evaluation/<dataset>/train_<seed>/results.json`; aggregate each group with
   `evaluate.wilson(successes, 150)` (combined trials, same rule as d1),
   `success_rate_mean` over the 3 training seeds, `clean_minus_dataset_pp`
   and `gap_at_least_20pp = gap >= 20 - 1e-10`.

Outputs under `--output-dir` (default `generated/`):

- `results.json` — provenance (judge hashes, model hash, seed hashes, source
  hashes, versions, timings, platform, asset/dataset hashes), the four P0-2
  numbers (`expert_success_rate`, `demonstration_count`, `replay_pass_rate`,
  `student_held_out_success_rate` per dataset), four-row Wilson table data and
  `all_degraded_gap_at_least_20pp`.
- `wilson_table.md` — four-group table (dataset, trials, successes, 3 seed
  rates, `success_rate_mean`, Wilson 95% CI, clean minus group pp, ≥20 pp)
  plus failed-condition counts and failure combinations.
- `clean/`, `noise30/`, `subset25/`, `failures/`, `mixed_fail/` — datasets and
  separate `labels.json` files.
- `students/<dataset>/seed_<seed>.pt` + per-model JSON,
  `student_training.json`, `student_evaluation.json`,
  `evaluation/<dataset>/train_<seed>/results.json`, `student_data.json`.

The runner prints the four P0-2 numbers and the Wilson table to stdout. It
never edits the task, judge, or success thresholds to manufacture a gap; if
a degraded gap is below 20 pp it is reported as-is.

## One-page batch report

After `run_closed_loop.py` has finished, from the repository root:

```bash
python plugins/foundry/skills/data-flywheel/references/examples/airbot_can/make_batch_report.py \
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

Keyframes are rendered with `mujoco.Renderer` while replaying from the
recorded initial integration state and `ctrl` (rendered `qpos` must match the
recorded `qpos`); student rollouts are re-run from the locked checkpoints and
their frozen-judge verdict must match `student_evaluation.json`. On macOS no
`MUJOCO_GL` is needed; on headless Linux set `MUJOCO_GL=egl` (or `osmesa`).
Requires Pillow.

Fast tests:

```bash
python -m pytest plugins/foundry/skills/data-flywheel/references/examples/airbot_can/test_closed_loop.py -q
```
