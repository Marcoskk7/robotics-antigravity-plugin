# Example task: AIRBOT Play + Allegro v3 right hand can pick-and-place

A trimmed data-flywheel example (Task hooks only, no closed-loop runner). It
composes the AIRBOT Play arm from `airbot-play-g2` with the Wonik Allegro v3
right hand from MuJoCo Menagerie and reuses the frozen `airbot_can` judge
read-only.

- `task.py` — `make_task(can_dir)` builds the `Task` hooks:
  - scene: table + SimReady can + target zone + AIRBOT Play (G2 removed) with
    the Allegro right hand attached; no disk asset is modified.
  - robot adapter (`Robot`): 6 arm joints + 16 Allegro position actuators,
    grasp site, damped-least-squares IK, open/close hand poses.
  - deterministic expert schedule (`approach` … `settle`), 825 control steps
    at `control_dt = 0.02 s` (physics `timestep = 0.002 s`).
  - `state` / `pack`: `time_s`, `qpos`, `qvel`, `can_pose`, `can_velocity`,
    `tcp_pose`, hand–can contact count and normal force, contact table.
  - `facts`: lift contact fraction, final can height/target distance, max z.
  - `make_scorer(judge_dir=None)` loads the frozen judge with
    `frozen_judge.load_frozen_judge` (hashes verified before every call).
- `demo.mp4` — seed 0 replay, front camera, 20 fps.
- judge: **not copied here.** The default judge directory is
  `../airbot_can/judge` (frozen, hash
  `d98194f40fd97a6bdc85d1fd7760b85379466ae622e3411f8b032f9dc5115917`); do not
  edit it.

## Assets and provenance

- AIRBOT Play + G2 model: resolved by `airbot-play-g2` (`resolve_airbot_xml`),
  fetched to `~/.cache/foundry/assets/airbot_play_g2` and hash-checked.
- Allegro v3 right hand: unmodified Menagerie `wonik_allegro` files
  (`right_hand.xml`, `LICENSE`, the 11 referenced STL meshes) vendored at
  `assets/wonik_allegro/` in this repository, from
  `google-deepmind/mujoco_menagerie` commit
  `c78175e250ba36b0c131b8886bdce64eb77bb22a`, license BSD-2-Clause.
  `assets/wonik_allegro/provenance.json` lists the SHA-256 of every file and
  `task.py:resolve_allegro_xml` verifies them before compiling.
- SimReady can: folder produced by `asset-intake` (`model.xml` +
  `properties.json`), e.g.
  `~/.cache/foundry/assets/simready/food_beverage_can_c01_mjcf`.

### Combination changes (in memory, at load time)

All of the following are applied with MjSpec in `task.py:build_scene`; no
asset file on disk is edited.

1. Remove G2: `actuator("gripper")`, `equalities[0]`, `excludes[0]`,
   `body("g2_base_link")`.
2. Attach `right_hand.xml` to `eef_connect_base_link` at
   `HAND_MOUNT_POS = (0.095, 0, 0)` (hand origin at the flange).
3. Add site `grasp` at `GRASP_SITE_IN_EEF = (0.095, 0.012, 0.043)` in the arm
   eef frame; grasp orientation `R_HANDSHAKE` = fingers world −Y, index up,
   palm normal +X.
4. Hand poses: open `flex=(0.45, 0.35, 0.20)`, `thumb=(0.6, 0.2, 0.2, 0.2)`;
   close `flex=(1.20, 1.15, 1.00)`, `thumb=(1.2, 0.3, 0.4, 0.3)`.
5. Table and target zone are the same as `airbot_can` (`target_radius_m = 0.075`,
   can seeds `x∈[0.25,0.33], y∈[0.04,0.10]`, target
   `x∈[0.27,0.35], y∈[-0.13,-0.07]`).

These mount/grasp parameters are probe assumptions, not yet reviewed as a
formal robot asset.

## Usage

```python
import sys
from pathlib import Path

example = Path("plugins/foundry/skills/data-flywheel/references/examples/airbot_allegro_can")
sys.path.insert(0, str(example.parents[2] / "scripts"))  # data-flywheel/scripts
import importlib.util
spec = importlib.util.spec_from_file_location("airbot_allegro_can_task", example / "task.py")
task_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = task_module
spec.loader.exec_module(task_module)

from collect import collect_dataset
from replay import replay_file, verify_dataset_replay

can_dir = Path.home() / ".cache/foundry/assets/simready/food_beverage_can_c01_mjcf"
task = task_module.make_task(can_dir)
build = task.build()
collect_dataset(task, seeds=range(10), path="data/clean.hdf5", build_result=build)
assert verify_dataset_replay(task, build, "data/clean.hdf5")["pass_rate"] == 1.0
model = build[0]
names = [model.geom(i).name for i in range(model.ngeom)]
score, hashes = task_module.make_scorer()  # frozen airbot_can judge

for i in range(10):
    arrays, _, demo = replay_file(task, build, "data/clean.hdf5", f"demo_{i}")
    verdict = score(arrays, names, demo["ep_meta"]["scene"])  # success / conditions / values
```

Load `task.py` under a distinct module name (as above or with
`importlib`), otherwise `from task import ...` inside it resolves to itself
instead of `data-flywheel/scripts/task.py`.

## Result (2026-12-19)

- 10/10 seeds pass every condition of the frozen judge (`lifted`,
  `inside_target`, `upright`, `on_table`, `released`, ...); every episode
  replays at `1e-12`.
- Max can center z 0.157–0.158 m; final can sits 13–15 mm from the target
  center (systematic x −6 mm / y +12 mm offset from the opening fingers),
  well inside the 75 mm target radius.
- Max IK residual ≤ 1e-5 m.
- Verified with mujoco 4.1.0 (repo venv) and 4.2.0 (probe run).
- 2026-12-19, after the robomimic HDF5 migration: seeds 0–2 collected into
  `clean.hdf5`, replay max error 0.0, frozen judge 3/3, LeRobot export with
  `scene_cam` (the same fixed third-person camera as `airbot_can`) and the
  AIRBOT `wrist_cam` (on `end_link`, kept when G2 is removed).

## Notes

- The expert is a fixed phase schedule with hard-coded hand poses; it is not
  a policy and there is no closed-loop runner here (see `airbot_can` for the
  full collect → degrade → train → evaluate pipeline).
- `frozen_judge.py` now registers the loaded module in `sys.modules` before
  `exec_module`, which `judge.py`'s `@dataclass` needs on Python 3.13.
