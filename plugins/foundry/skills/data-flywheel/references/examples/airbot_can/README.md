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

`asset_dir` is the SimReady can MJCF folder produced by the `asset-intake`
skill (needs `model.xml` or `can.xml` plus `properties.json`).
