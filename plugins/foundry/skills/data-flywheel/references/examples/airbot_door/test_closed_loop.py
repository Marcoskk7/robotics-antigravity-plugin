"""Fast tests for the AIRBOT door closed-loop runner (no asset download/full run)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_closed_loop as rcl


def _write_manifest(folder: Path, manifest: dict) -> None:
    (folder / "manifest.json").write_text(json.dumps(manifest))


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
        ["miss_handle"] * 20 + ["never_close"] * 20 + ["partial_open"] * 20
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
    assert settings["obs_noise_std"] == [0.002] * 4 + [0.01] * 6 + [0.002, 0.0]
    assert len(settings["obs_noise_std"]) == 12
    assert settings["obs_std_floor"] == [1e-6] * 12
    assert rcl.TRAINING_SEEDS == (17, 29, 43)
    assert rcl.TRAIN_SEED_COUNT == 200
    assert rcl.HELD_OUT_SEED_COUNT == 50
    assert rcl.DATASETS == ("clean", "noise30", "subset25", "mixed_fail")
    assert rcl.STEPS == 560
    assert rcl.MIX_SEED == 20261215
    assert rcl.SUBSET_SELECTION_SEED == 20261214
    assert rcl.SUBSET_COUNT == 25
    assert rcl.NOISE_FRACTION == 0.30 and rcl.NOISE_RNG_TAG == 30
    assert rcl.FAILURE_TYPES == ("miss_handle", "never_close", "partial_open")

    door_task = rcl.load_door_task_module()
    assert door_task.CONTROL_DT == 0.02
    assert door_task.STEPS == 560
    assert tuple(door_task.FAILURE_TYPES) == rcl.FAILURE_TYPES


def test_observe_and_actions_dimensions():
    door_task = rcl.load_door_task_module()
    manifest = {
        "qpos_joints": [
            {"name": f"joint{i}", "qpos_address": i - 1, "dof_address": i - 1}
            for i in range(1, 7)
        ],
        "actuator_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
    }
    arm_q, arm_ctrl, grip_ctrl = door_task.indices(manifest)
    assert arm_q.tolist() == [0, 1, 2, 3, 4, 5]
    assert arm_ctrl.tolist() == [0, 1, 2, 3, 4, 5] and grip_ctrl == 6

    steps = 3
    qpos = np.arange((steps + 1) * 9, dtype=np.float64).reshape(steps + 1, 9)
    ctrl = np.arange(steps * 7, dtype=np.float64).reshape(steps, 7) * 0.01
    anchor_pose = np.array([0.64, 0.12, 0.31, 1.0, 0.0, 0.0, 0.0])
    yaw = -0.03
    init_arm = np.array([0.1, -1.1, 0.8, -0.5, -0.4, -0.9])
    target = 0.36
    arrays = {
        "qpos": qpos,
        "ctrl": ctrl,
        "door_anchor_pose": anchor_pose,
        "door_yaw_rad": np.asarray(yaw),
        "initial_arm_qpos": init_arm,
        "pull_target_rad": np.asarray(target),
    }
    obs = door_task.observe(arrays, manifest, episode_time=True, arm_indices=arm_q)
    assert obs.shape == (steps, 12)
    assert obs.dtype == np.float32
    expected_static = np.r_[anchor_pose[:3], yaw, init_arm, target].astype(np.float32)
    np.testing.assert_allclose(obs[:, :11], np.tile(expected_static, (steps, 1)))
    np.testing.assert_allclose(obs[:, 11], np.arange(steps) / 560.0, atol=1e-7)

    actions = door_task.actions(arrays, manifest, absolute=True)
    assert actions.shape == (steps, 7)
    assert actions.dtype == np.float32
    np.testing.assert_allclose(actions, ctrl.astype(np.float32))
    relative = door_task.actions(arrays, manifest, absolute=False)
    np.testing.assert_allclose(
        relative[:, :6], (ctrl[:, :6] - qpos[:-1, arm_q]).astype(np.float32)
    )


def test_load_student_dataset_synthetic_episode(tmp_path):
    door_task = rcl.load_door_task_module()
    folder = tmp_path / "clean"
    folder.mkdir()
    steps = rcl.STEPS
    qpos = np.zeros((steps + 1, 9), dtype=np.float64)
    qpos[:, :6] = np.linspace(0.0, 1.0, steps + 1)[:, None]
    handle_pose = np.zeros((steps + 1, 7), dtype=np.float64)
    handle_pose[:, 3] = 1.0
    ctrl = np.tile(np.arange(7, dtype=np.float64), (steps, 1)) * 0.01
    arrays = {
        "qpos": qpos,
        "gripper_opening_m": np.zeros(steps + 1, dtype=np.float64),
        "handle_pose": handle_pose,
        "door_angle_rad": np.zeros(steps + 1, dtype=np.float64),
        "ctrl": ctrl,
        "door_anchor_pose": np.array([0.66, 0.1, 0.31, 1.0, 0.0, 0.0, 0.0]),
        "door_yaw_rad": np.asarray(0.02),
        "initial_arm_qpos": np.zeros(6, dtype=np.float64),
        "pull_target_rad": np.asarray(0.37),
        "seed": np.asarray(0),
        "model_sha256": np.asarray("model-hash"),
    }
    npz_path = folder / "episode_000000.npz"
    np.savez_compressed(npz_path, **arrays)
    (folder / "episode_000000.facts.json").write_text("{}\n")
    manifest = {
        "qpos_joints": [
            {"name": f"joint{i}", "qpos_address": i - 1, "dof_address": i - 1}
            for i in range(1, 7)
        ],
        "actuator_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
        "episodes": [
            {
                "seed": 0,
                "npz": npz_path.name,
                "npz_sha256": rcl.sha256(npz_path),
                "facts": "episode_000000.facts.json",
                "model_sha256": "model-hash",
            }
        ],
    }
    _write_manifest(folder, manifest)
    obs, acts, loaded_manifest = rcl.load_student_dataset(
        folder, door_task, expected_episodes=1, train_seeds=[0]
    )
    assert obs.shape == (steps, 12)
    assert acts.shape == (steps, 7)
    assert obs.dtype == np.float32 and acts.dtype == np.float32
    assert loaded_manifest["episodes"][0]["seed"] == 0
    np.testing.assert_allclose(acts, ctrl.astype(np.float32))
    with pytest.raises(ValueError):
        rcl.load_student_dataset(folder, door_task, expected_episodes=1, train_seeds=[1])
    with pytest.raises(ValueError):
        rcl.load_student_dataset(folder, door_task, expected_episodes=2, train_seeds=[0])


def test_write_labels_and_no_label_leak(tmp_path):
    folder = tmp_path / "clean"
    folder.mkdir()
    arrays = {
        "qpos": np.zeros((2, 9)),
        "door_anchor_pose": np.array([0.66, 0.08, 0.3, 1.0, 0.0, 0.0, 0.0]),
        "handle_initial_xyz_m": np.array([0.56, 0.1, 0.275]),
        "initial_arm_qpos": np.zeros(6, dtype=np.float64),
        "pull_target_rad": np.asarray(0.37),
        "seed": np.asarray(7),
        "model_sha256": np.asarray("m"),
    }
    npz_path = folder / "episode_000007.npz"
    np.savez_compressed(npz_path, **arrays)
    (folder / "episode_000007.facts.json").write_text(json.dumps({"final_ncon": 0}))
    manifest = {
        "geometry_names": ["g0"],
        "episodes": [
            {
                "seed": 7,
                "npz": npz_path.name,
                "npz_sha256": rcl.sha256(npz_path),
                "facts": "episode_000007.facts.json",
                "model_sha256": "m",
                "scene": {
                    "door_anchor_pose": [0.66, 0.08, 0.3, 1.0, 0.0, 0.0, 0.0],
                    "handle_initial_xyz_m": [0.56, 0.1, 0.275],
                    "initial_arm_qpos": [0.0] * 6,
                    "pull_target_rad": 0.37,
                },
                "failure_type": "miss_handle",
            }
        ],
    }
    calls = []

    def scorer(episode_arrays, names, scene):
        calls.append((names, scene))
        return {
            "success": False,
            "conditions": {"a": False, "b": True},
            "values": {"x": 1.5},
        }

    summary = rcl.write_dataset_labels(folder, manifest, scorer, {"judge.py": "abc"})
    assert calls == [(
        ["g0"],
        {
            "door_anchor_pose": [0.66, 0.08, 0.3, 1.0, 0.0, 0.0, 0.0],
            "handle_initial_xyz_m": [0.56, 0.1, 0.275],
            "initial_arm_qpos": [0.0] * 6,
            "pull_target_rad": 0.37,
        },
    )]
    assert summary["successes"] == 0 and summary["failures"] == 1
    labels = json.loads((folder / "labels.json").read_text())
    assert labels["judge_sha256"] == {"judge.py": "abc"}
    assert labels["episodes"][0]["success"] is False
    assert labels["episodes"][0]["conditions"] == {"a": False, "b": True}
    assert labels["episodes"][0]["failure_type"] == "miss_handle"
    with np.load(npz_path, allow_pickle=False) as archive:
        assert "success" not in archive.files
    rcl.assert_no_task_labels(folder, manifest)

    bad_npz = folder / "episode_000008.npz"
    np.savez_compressed(bad_npz, **dict(arrays, success=np.asarray(True)))
    bad_manifest = {
        "geometry_names": ["g0"],
        "episodes": [
            {
                "seed": 7,
                "npz": bad_npz.name,
                "npz_sha256": rcl.sha256(bad_npz),
                "facts": "episode_000007.facts.json",
                "model_sha256": "m",
            }
        ],
    }
    with pytest.raises(ValueError):
        rcl.assert_no_task_labels(folder, bad_manifest)


class _PrefixModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:7]


def test_decode_student_action_clipping_and_policy():
    door_task = rcl.load_door_task_module()
    policy_net = _PrefixModule().eval()
    obs_mean = torch.arange(12, dtype=torch.float32) * 0.1
    obs_std = torch.ones(12, dtype=torch.float32) * 2.0
    act_mean = torch.tensor([10.0, -10.0, 0.2, -0.2, 0.0, 0.0, 0.5])
    act_std = torch.ones(7, dtype=torch.float32) * 0.1
    checkpoint = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "settings": rcl.RECIPE_SETTINGS,
    }
    obs = np.arange(12, dtype=np.float32) * 0.05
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
    standardized = ((torch.from_numpy(obs) - obs_mean) / obs_std)
    raw_prediction = (policy_net(standardized) * act_std + act_mean).numpy()
    assert raw_prediction[0] > 1.0 and raw_prediction[1] < -1.0
    assert raw_prediction[6] > 0.072
    expected = np.clip(raw_prediction, ctrl_range[:, 0], ctrl_range[:, 1])
    np.testing.assert_allclose(action, expected, atol=1e-6)
    np.testing.assert_allclose(action[:2], [1.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(action[6], 0.072, atol=1e-9)
    with pytest.raises(ValueError):
        rcl.decode_student_action(
            policy_net, checkpoint, np.zeros(11, dtype=np.float32),
            arm_ctrl=[0, 1, 2, 3, 4, 5], grip_ctrl=6, nu=7, ctrl_range=ctrl_range,
        )

    manifest = {
        "qpos_joints": [
            {"name": f"joint{i}", "qpos_address": i - 1, "dof_address": i - 1}
            for i in range(1, 7)
        ],
        "actuator_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"],
    }
    arm_q, arm_ctrl, grip_ctrl = door_task.indices(manifest)
    last = {}
    scene = {
        "door_anchor_pose": [0.66, 0.1, 0.31, 1.0, 0.0, 0.0, 0.0],
        "door_yaw_rad": 0.03,
        "initial_arm_qpos": [0.1, -1.1, 0.8, -0.5, -0.4, -0.9],
        "pull_target_rad": 0.36,
    }
    policy = rcl.make_student_policy(
        policy_net, checkpoint, door_task, arm_q, arm_ctrl, grip_ctrl, 7, ctrl_range
    )
    actual = policy(0, None, None, None, scene, last)
    obs_from_task = door_task.observation(
        scene["door_anchor_pose"], scene["door_yaw_rad"],
        scene["initial_arm_qpos"], scene["pull_target_rad"], step=0,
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
        control_dt=0.02,
        build=toy_build,
        initialize=lambda *args: None,
        expert=toy_expert,
        state=lambda *args: {},
    )
    fake_module = types.SimpleNamespace(transform=toy_transform)
    bound = rcl.bind_failure_expert(task, fake_module, "miss_handle")
    assert list(task.expert(None, None, None, None, None)) == ["raw"]
    assert list(bound.expert(None, None, None, None, None)) == ["raw:miss_handle"]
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


def test_resolve_asset_xml_explicit(tmp_path):
    missing = tmp_path / "missing.xml"
    with pytest.raises(FileNotFoundError):
        rcl.resolve_asset_xml(missing)
    valid = tmp_path / "door.xml"
    valid.write_text("<mujoco/>")
    assert rcl.resolve_asset_xml(valid) == valid.resolve()
