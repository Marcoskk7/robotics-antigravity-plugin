"""Fast tests for the AIRBOT can closed-loop runner (no asset download/full run)."""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_closed_loop as rcl
from dataset import read_demo, read_meta
from degrade import write_subset_mask


def _synthetic_model_records(success_counts: dict[str, list[int]], trials: int = 50):
    records = []
    for dataset in rcl.DATASETS:
        counts = success_counts[dataset]
        for seed, successes in zip(rcl.TRAINING_SEEDS, counts):
            episodes = []
            for index in range(trials):
                success = index < successes
                episodes.append(
                    {
                        "seed": 10000 + index,
                        "success": success,
                        "conditions": {"ok": success, "other": True},
                    }
                )
            records.append(
                {
                    "dataset": dataset,
                    "training_seed": seed,
                    "episodes": episodes,
                    "successes": successes,
                    "wall_seconds": 0.1,
                }
            )
    return records


def test_seed_lists_validate_and_disjoint(tmp_path):
    train = rcl.load_train_seeds()
    held = rcl.load_held_out_seeds(train_seeds=train)
    assert train == list(range(200))
    assert len(train) == 200 and len(set(train)) == 200
    assert len(held) == 50 and len(set(held)) == 50
    assert not set(train) & set(held)
    assert rcl.validate_seed_lists(train, held) == (train, held)

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"seeds": list(range(5))}))
    assert rcl.load_train_seeds(good, expected_count=5) == list(range(5))

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps({"seeds": [0, 1, 1, 2, 3]}))
    with pytest.raises(ValueError):
        rcl.load_train_seeds(duplicate, expected_count=5)

    wrong_count = tmp_path / "short.json"
    wrong_count.write_text(json.dumps({"seeds": [0, 1, 2, 3]}))
    with pytest.raises(ValueError):
        rcl.load_train_seeds(wrong_count, expected_count=5)

    bool_seed = tmp_path / "bool.json"
    bool_seed.write_text(json.dumps({"seeds": [0, 1, 2, 3, True]}))
    with pytest.raises(ValueError):
        rcl.load_train_seeds(bool_seed, expected_count=5)

    overlap = tmp_path / "overlap.json"
    overlap.write_text(json.dumps({"seeds": [0, 10, 11, 12, 13]}))
    with pytest.raises(ValueError):
        rcl.load_held_out_seeds(overlap, train_seeds=list(range(10)), expected_count=5)

    with pytest.raises(ValueError):
        rcl.validate_seed_lists(train, held + [held[0]])


def test_failure_seed_plan_matches_d1_order():
    expected = [
        147, 110, 125, 22, 54, 21, 162, 46, 120, 60, 41, 165, 122, 143, 152, 17,
        77, 96, 192, 100, 51, 104, 12, 14, 105, 178, 144, 141, 155, 177, 85, 118,
        112, 0, 74, 79, 58, 157, 57, 37, 142, 114, 43, 99, 23, 7, 9, 124, 95, 156,
        191, 20, 199, 31, 168, 131, 117, 158, 181, 13,
    ]
    train = list(range(200))
    plan = rcl.failure_seed_plan(train)
    assert [seed for seed, _ in plan] == expected
    assert [kind for _, kind in plan] == (
        ["outside_target"] * 20 + ["never_close"] * 20 + ["never_release"] * 20
    )
    assert plan == rcl.failure_seed_plan(train)

    small = rcl.failure_seed_plan(
        [0, 1, 2, 3], mix_seed=7, failure_count=4, per_type=2, failure_types=("a", "b")
    )
    permutation = np.random.default_rng(7).permutation([0, 1, 2, 3]).tolist()
    assert [seed for seed, _ in small] == permutation
    assert [kind for _, kind in small] == ["a", "a", "b", "b"]
    with pytest.raises(ValueError):
        rcl.failure_seed_plan([0, 1, 2], failure_count=5, per_type=2, failure_types=("a", "b"))
    with pytest.raises(ValueError):
        rcl.failure_seed_plan([0, 0, 1, 2])


def test_recipe_settings_and_constants():
    settings = rcl.RECIPE_SETTINGS
    assert settings["hidden_sizes"] == [128, 128, 128]
    assert settings["activation"] == "SiLU"
    assert settings["updates"] == 12000
    assert settings["batch_size"] == 512
    assert settings["optimizer"] == "Adam"
    assert settings["learning_rate_start"] == 0.001
    assert settings["learning_rate_end"] == 0.0001
    assert settings["lr_schedule"] == "cosine"
    assert settings["weight_decay"] == 0.0
    assert settings["cpu_threads"] == 1
    assert settings["device"] == "cpu"
    assert settings["episode_time"] is True
    assert settings["absolute_action"] is True
    assert settings["obs_noise_std"] == (
        [0.01] * 6 + [0.002] + [0.002] * 3 + [0.01] * 4 + [0.0] * 3
    )
    assert len(settings["obs_noise_std"]) == 17
    assert settings["obs_std_floor"] == [1e-6] * 17
    assert rcl.TRAINING_SEEDS == (17, 29, 43)
    assert rcl.TRAIN_SEED_COUNT == 200
    assert rcl.HELD_OUT_SEED_COUNT == 50
    assert rcl.DATASETS == ("clean", "noise30", "subset25", "mixed_fail")
    assert rcl.STEPS == 740
    assert rcl.MIX_SEED == 20261215
    assert rcl.SUBSET_SELECTION_SEED == 20261214
    assert rcl.SUBSET_COUNT == 25
    assert rcl.NOISE_FRACTION == 0.30 and rcl.NOISE_RNG_TAG == 30
    assert rcl.FAILURE_TYPES == ("outside_target", "never_close", "never_release")

    can_task = rcl.load_can_task_module()
    assert can_task.CONTROL_DT == 0.02
    assert can_task.STEPS == 740
    assert tuple(can_task.FAILURE_TYPES) == rcl.FAILURE_TYPES


def test_observe_and_actions_dimensions_and_quaternion_sign():
    can_task = rcl.load_can_task_module()
    manifest = {
        "qpos_joints": [
            {"name": f"joint{i}", "qpos_address": i - 1, "dof_address": i - 1}
            for i in range(1, 7)
        ],
        "actuator_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
    }
    arm_q, arm_ctrl, grip_ctrl = can_task.indices(manifest)
    assert arm_q.tolist() == [0, 1, 2, 3, 4, 5]
    assert arm_ctrl.tolist() == [0, 1, 2, 3, 4, 5] and grip_ctrl == 6

    steps = 3
    qpos = np.arange((steps + 1) * 15, dtype=np.float64).reshape(steps + 1, 15)
    opening = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    can_pose = np.zeros((steps + 1, 7), dtype=np.float64)
    can_pose[:, :3] = np.arange((steps + 1) * 3).reshape(steps + 1, 3)
    can_pose[:, 3:] = [[-0.5, 0.1, 0.2, 0.3], [0.5, 0.1, 0.2, 0.3], [0.0, 0.1, 0.2, 0.3], [-1.0, 0.2, 0.2, 0.2]]
    target = np.array([0.3, -0.1], dtype=np.float64)
    ctrl = np.arange(steps * 7, dtype=np.float64).reshape(steps, 7) * 0.01
    arrays = {
        "qpos": qpos,
        "gripper_opening_m": opening,
        "can_pose": can_pose,
        "target_xy_m": target,
        "ctrl": ctrl,
    }
    obs = can_task.observe(arrays, manifest, episode_time=True, arm_indices=arm_q)
    assert obs.shape == (steps, 17)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs[:, :6], qpos[:-1, arm_q].astype(np.float32))
    np.testing.assert_allclose(obs[:, 6], opening[:-1].astype(np.float32))
    np.testing.assert_allclose(obs[:, 7:10], can_pose[:-1, :3].astype(np.float32))
    expected_quat = can_pose[:-1, 3:].copy()
    expected_quat *= np.where(expected_quat[:, :1] < 0, -1, 1)
    np.testing.assert_allclose(obs[:, 10:14], expected_quat.astype(np.float32))
    assert np.all(obs[:, 10] >= 0)
    np.testing.assert_allclose(obs[:, 14:16], np.tile(target, (steps, 1)).astype(np.float32))
    np.testing.assert_allclose(obs[:, 16], np.arange(steps) / 740.0, atol=1e-7)

    actions = can_task.actions(arrays, manifest, absolute=True)
    assert actions.shape == (steps, 7)
    assert actions.dtype == np.float32
    np.testing.assert_allclose(actions, ctrl.astype(np.float32))
    relative = can_task.actions(arrays, manifest, absolute=False)
    np.testing.assert_allclose(
        relative[:, :6], (ctrl[:, :6] - qpos[:-1, arm_q]).astype(np.float32)
    )


@pytest.fixture(scope="module")
def can_clean(tmp_path_factory):
    """Two real can demos collected with the HDF5 pipeline (cached asset)."""
    can_task = rcl.load_can_task_module()
    task = can_task.make_task(rcl.resolve_asset_dir())
    build_result = task.build()
    path = tmp_path_factory.mktemp("can") / "clean.hdf5"
    rcl.collect_clean_dataset(task, [0, 1], path, build_result, progress=False)
    return can_task, task, build_result, path


def test_scene_camera_instruction_and_revisions(can_clean):
    can_task, task, build_result, path = can_clean
    model = build_result[0]
    names = [model.camera(i).name for i in range(model.ncam)]
    assert names == ["scene_cam", "wrist_cam"]
    cam = model.camera("scene_cam")
    np.testing.assert_allclose(cam.pos, can_task.SCENE_CAM_POS)
    assert float(model.cam_fovy[cam.id]) == pytest.approx(50.0)
    assert task.instruction == "pick up the can and place it upright on the green target"
    assert task.cameras == ("scene_cam", "wrist_cam")
    assert set(task.asset_revisions) == {"airbot_play_g2", "simready_can"}
    assert task.asset_revisions["simready_can"] == rcl.CAN_REVISION
    meta = read_meta(path)
    assert meta["instruction"] == task.instruction
    assert meta["asset_revisions"] == dict(task.asset_revisions)
    assert [entry["demo"] for entry in meta["episodes"]] == ["demo_0", "demo_1"]


def test_load_student_dataset_from_hdf5(can_clean, tmp_path):
    can_task, task, build_result, path = can_clean
    clean = tmp_path / "clean.hdf5"
    shutil.copyfile(path, clean)
    kwargs = dict(task=task, build_result=build_result)
    obs, acts, meta = rcl.load_student_dataset(
        clean, can_task, expected_episodes=2, train_seeds=[0, 1], **kwargs
    )
    steps = rcl.STEPS
    assert obs.shape == (2 * steps, 17) and acts.shape == (2 * steps, 7)
    assert obs.dtype == np.float32 and acts.dtype == np.float32
    assert meta["selected_demos"] == ["demo_0", "demo_1"]
    with pytest.raises(ValueError):
        rcl.load_student_dataset(clean, can_task, expected_episodes=2, train_seeds=[0], **kwargs)
    with pytest.raises(ValueError):
        rcl.load_student_dataset(clean, can_task, expected_episodes=3, train_seeds=[0, 1], **kwargs)

    rcl.build_noise30_labels(clean)
    _, noisy, _ = rcl.load_student_dataset(
        clean, can_task, expected_episodes=2, train_seeds=[0, 1], action_label="noise30", **kwargs
    )
    assert not np.array_equal(noisy, acts)
    label = read_demo(clean, "demo_1")["action_labels"]["noise30"]
    np.testing.assert_array_equal(
        noisy[steps:], can_task.actions({"ctrl": label}, meta, absolute=True)
    )
    write_subset_mask(clean, count=1, selection_seed=3, variant="subset25")
    sub_obs, _, _ = rcl.load_student_dataset(
        clean, can_task, expected_episodes=1, train_seeds=[0, 1], filter_key="subset25", **kwargs
    )
    assert sub_obs.shape == (steps, 17)
    assert rcl.dataset_source("mixed_fail")["file"] == "mixed_fail.hdf5"


def test_phase_name_restored_for_facts(can_clean):
    _, task, build_result, path = can_clean
    from replay import replay_file

    arrays, _, demo = replay_file(task, build_result, path, "demo_0")
    assert arrays["phase_name"].dtype.kind == "U"
    assert "lift" in set(arrays["phase_name"].tolist())
    assert dict(task.facts(arrays, demo["ep_meta"]["scene"])) == demo["ep_meta"]["facts"]


def test_write_labels_and_no_label_leak(can_clean, tmp_path):
    _, task, build_result, path = can_clean
    clean = tmp_path / "clean.hdf5"
    shutil.copyfile(path, clean)
    calls = []

    def scorer(episode_arrays, names, scene):
        calls.append((episode_arrays["can_pose"].shape, len(names), scene["target_xy_m"]))
        return {
            "success": False,
            "conditions": {"a": False, "b": True},
            "values": {"x": 1.5},
        }

    meta, summary, replay = rcl.label_dataset(task, build_result, clean, scorer)
    assert len(calls) == 2
    assert calls[0][0] == (rcl.STEPS + 1, 7)
    assert calls[0][1] == len(meta["geometry_names"])
    assert calls[0][2] == meta["episodes"][0]["scene"]["target_xy_m"]
    assert replay["pass_rate"] == 1.0 and replay["max_error"] == 0.0
    assert summary["successes"] == 0 and summary["failures"] == 2
    labels = json.loads((tmp_path / "clean.labels.json").read_text())
    assert labels["episodes"][1]["demo"] == "demo_1"
    assert labels["episodes"][0]["conditions"] == {"a": False, "b": True}
    rcl.assert_no_task_labels(clean)

    with h5py.File(clean, "r+") as file:
        file["data/demo_0/expert"].create_dataset("success", data=np.zeros(1))
    with pytest.raises(ValueError):
        rcl.assert_no_task_labels(clean)

    with h5py.File(clean, "r+") as file:
        del file["data/demo_0/expert/success"]
        file["data/demo_1/states"][200, 3] += 1e-6
    with pytest.raises(RuntimeError, match="replay rejected"):
        rcl.label_dataset(task, build_result, clean, scorer)


class _PrefixModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:7]


def test_decode_student_action_clipping_and_policy():
    can_task = rcl.load_can_task_module()
    policy_net = _PrefixModule().eval()
    obs_mean = torch.arange(17, dtype=torch.float32) * 0.1
    obs_std = torch.ones(17, dtype=torch.float32) * 2.0
    act_mean = torch.tensor([10.0, -10.0, 0.2, -0.2, 0.0, 0.0, 0.5])
    act_std = torch.ones(7, dtype=torch.float32) * 0.1
    checkpoint = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "settings": rcl.RECIPE_SETTINGS,
    }
    obs = np.arange(17, dtype=np.float32) * 0.05
    ctrl_range = np.array([[-1.0, 1.0]] * 6 + [[0.0, 0.072]])
    action = rcl.decode_student_action(
        policy_net,
        checkpoint,
        obs,
        arm_ctrl=[0, 1, 2, 3, 4, 5],
        grip_ctrl=6,
        nu=7,
        ctrl_range=ctrl_range,
    )
    assert action.shape == (7,)
    standardized = (
        (torch.from_numpy(obs) - obs_mean) / obs_std
    )
    raw_prediction = (policy_net(standardized) * act_std + act_mean).numpy()
    assert raw_prediction[0] > 1.0 and raw_prediction[1] < -1.0
    assert raw_prediction[6] > 0.072
    expected = np.clip(raw_prediction, ctrl_range[:, 0], ctrl_range[:, 1])
    np.testing.assert_allclose(action, expected, atol=1e-6)
    np.testing.assert_allclose(action[:2], [1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(action[6], 0.072, atol=1e-9)
    with pytest.raises(ValueError):
        rcl.decode_student_action(
            policy_net, checkpoint, np.zeros(16, dtype=np.float32),
            arm_ctrl=[0, 1, 2, 3, 4, 5], grip_ctrl=6, nu=7, ctrl_range=ctrl_range,
        )

    manifest = {
        "qpos_joints": [
            {"name": f"joint{i}", "qpos_address": i - 1, "dof_address": i - 1}
            for i in range(1, 7)
        ],
        "actuator_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
    }
    arm_q, arm_ctrl, grip_ctrl = can_task.indices(manifest)
    qpos = np.arange(15, dtype=np.float64) * 0.01
    last = {
        "qpos": qpos,
        "gripper_opening_m": 0.03,
        "can_pose": np.array([0.3, 0.0, 0.06, -0.5, 0.0, 0.0, 0.866]),
    }
    scene = {"target_xy_m": [0.3, -0.1]}
    policy = rcl.make_student_policy(
        policy_net, checkpoint, can_task, arm_q, arm_ctrl, grip_ctrl, 7, ctrl_range
    )
    actual = policy(0, None, None, None, scene, last)
    obs_from_task = can_task.observation(
        last["qpos"], last["gripper_opening_m"], last["can_pose"],
        scene["target_xy_m"], arm_q, step=0,
    )
    expected = rcl.decode_student_action(
        policy_net, checkpoint, obs_from_task,
        arm_ctrl=arm_ctrl, grip_ctrl=grip_ctrl, nu=7, ctrl_range=ctrl_range,
    )
    np.testing.assert_allclose(actual, expected)


def test_bind_failure_expert_is_immutable():
    def toy_build():
        raise AssertionError("not called")

    def toy_expert(model, data, robot, properties, scene, transform_fn=None):
        schedule = ["raw"]
        if transform_fn is not None:
            schedule = transform_fn(schedule)
        return iter(schedule)

    def toy_transform(schedule, failure_type):
        return [f"{schedule[0]}:{failure_type}"]

    task = rcl.Task(
        name="toy",
        instruction="toy instruction",
        control_dt=0.02,
        build=toy_build,
        initialize=lambda *args: None,
        expert=toy_expert,
        state=lambda *args: {},
    )
    fake_module = types.SimpleNamespace(transform=toy_transform)
    bound = rcl.bind_failure_expert(task, fake_module, "outside_target")
    assert list(task.expert(None, None, None, None, None)) == ["raw"]
    assert list(bound.expert(None, None, None, None, None)) == ["raw:outside_target"]
    assert bound is not task
    with pytest.raises(ValueError):
        rcl.bind_failure_expert(task, fake_module, "unknown_type")


def test_aggregate_evaluation_wilson_and_gap_threshold():
    records = _synthetic_model_records(
        {
            "clean": [50, 50, 50],
            "noise30": [40, 40, 40],
            "subset25": [35, 35, 35],
            "mixed_fail": [25, 25, 25],
        }
    )
    aggregated = rcl.aggregate_evaluation(records)
    rows = aggregated["rows"]
    assert [row["dataset"] for row in rows] == list(rcl.DATASETS)
    clean, noise, subset, mixed = rows
    assert clean["trials"] == 150 and clean["successes"] == 150
    assert clean["seed_successes"] == [50, 50, 50]
    assert clean["seed_success_rates"] == [1.0, 1.0, 1.0]
    assert clean["success_rate_mean"] == 1.0
    assert clean["wilson95"] == rcl.wilson(150, 150)
    assert clean["clean_minus_dataset_pp"] == 0.0
    assert noise["trials"] == 150 and noise["successes"] == 120
    assert noise["seed_successes"] == [40, 40, 40]
    assert noise["success_rate_mean"] == pytest.approx(0.8)
    assert noise["wilson95"] == rcl.wilson(120, 150)
    assert noise["clean_minus_dataset_pp"] == pytest.approx(20.0)
    assert noise["gap_at_least_20pp"] is True
    assert subset["clean_minus_dataset_pp"] == pytest.approx(30.0)
    assert subset["gap_at_least_20pp"] is True
    assert mixed["clean_minus_dataset_pp"] == pytest.approx(50.0)
    assert mixed["gap_at_least_20pp"] is True
    assert noise["failed_condition_counts"] == {"ok": 30, "other": 0}
    assert noise["failure_combinations"] == {"ok": 30}
    assert aggregated["all_degraded_gap_at_least_20pp"] is True

    below_records = _synthetic_model_records(
        {
            "clean": [50, 50, 50],
            "noise30": [41, 41, 41],
            "subset25": [50, 50, 50],
            "mixed_fail": [50, 50, 50],
        }
    )
    below = rcl.aggregate_evaluation(below_records)
    assert below["rows"][1]["clean_minus_dataset_pp"] == pytest.approx(18.0)
    assert below["rows"][1]["gap_at_least_20pp"] is False
    assert below["all_degraded_gap_at_least_20pp"] is False

    bad_records = json.loads(json.dumps(records))
    bad_records[0]["episodes"][1]["seed"] = bad_records[0]["episodes"][0]["seed"]
    with pytest.raises(ValueError):
        rcl.aggregate_evaluation(bad_records)
    bad_order = json.loads(json.dumps(records))
    bad_order[0], bad_order[1] = bad_order[1], bad_order[0]
    with pytest.raises(ValueError):
        rcl.aggregate_evaluation(bad_order)
    bad_trials = json.loads(json.dumps(records))
    bad_trials[0]["episodes"] = bad_trials[0]["episodes"][:-1]
    bad_trials[0]["successes"] = sum(e["success"] for e in bad_trials[0]["episodes"])
    with pytest.raises(ValueError):
        rcl.aggregate_evaluation(bad_trials)


def test_render_wilson_table():
    records = _synthetic_model_records(
        {
            "clean": [50, 50, 50],
            "noise30": [40, 40, 40],
            "subset25": [35, 35, 35],
            "mixed_fail": [25, 25, 25],
        }
    )
    aggregated = rcl.aggregate_evaluation(records)
    table = rcl.render_wilson_table(
        aggregated["rows"],
        all_degraded_gap_at_least_20pp=aggregated["all_degraded_gap_at_least_20pp"],
    )
    assert "| dataset | trials | successes | seed_17 | seed_29 | seed_43 |" in table
    assert "success_rate_mean | wilson95_ci | clean_minus_dataset_pp | gap_at_least_20pp |" in table
    assert "| `clean` | 150 | 150 |" in table
    assert "| `noise30` | 150 | 120 |" in table
    assert "20.00 | yes |" in table
    assert "All degraded groups reach >= 20 pp gap: **yes**" in table
    assert "Failed condition counts" in table


def test_resolve_asset_dir_explicit(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        rcl.resolve_asset_dir(missing)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "properties.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        rcl.resolve_asset_dir(partial)
    valid = tmp_path / "valid"
    valid.mkdir()
    (valid / "properties.json").write_text("{}")
    (valid / "model.xml").write_text("<mujoco/>")
    assert rcl.resolve_asset_dir(valid) == valid.resolve()
