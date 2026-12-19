"""Tests for the task-agnostic data-flywheel pipeline using a toy pendulum task.

The toy task defined here (``TOY_TASK``) is also imported by
``test_replay.py``, ``test_lerobot_export.py`` and
``test_robomimic_obs_export.py``.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import mujoco
import numpy as np
import torch

from collect import collect_dataset
from dataset import (
    SCHEMA,
    assert_no_task_labels,
    list_demos,
    read_demo,
    read_filter_key,
    read_meta,
)
from degrade import (
    mix_failed_dataset,
    noisy_actions,
    write_noise_labels,
    write_subset_mask,
)
from evaluate import rollout, summarise, wilson
from frozen_judge import load_frozen_judge, sha256, verify_frozen
from replay import ReplayError, replay_file, verify_dataset_replay
from task import ExpertStep, Task
from train_student import (
    TRAINING_METHODS,
    load_dataset,
    normalize,
    register_training_method,
    save_checkpoint,
    train,
)

TOY_XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <camera name="side_cam" pos="0 -1.5 0.8" xyaxes="1 0 0 0 0 1" fovy="60"/>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom name="arm_geom" type="capsule" size="0.03 0.2" pos="0 0 -0.2"/>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="hinge" gear="1" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


def toy_build():
    spec = mujoco.MjSpec.from_string(TOY_XML)
    model = spec.compile()
    return model, None, {"model_xml": spec.to_xml()}


def toy_initialize(model, robot, properties, seed):
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[0] = rng.uniform(-0.4, 0.4)
    mujoco.mj_forward(model, data)
    return data, {"start_q": float(data.qpos[0]), "steps": 4 + seed % 3}


def toy_expert(model, data, robot, properties, scene):
    for step in range(scene["steps"]):
        yield ExpertStep(
            name="push" if step < 2 else "hold",
            ctrl=np.array([0.4 if step < 2 else -0.2]),
            extra={"target": [0.1 * step]},
        )


def toy_state(model, data, robot):
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}


def toy_facts(arrays, scene):
    return {"final_qpos": arrays["qpos"][-1].tolist()}


def toy_initial_arrays(data, scene):
    return {"start_q": np.asarray(scene["start_q"])}


TOY_TASK = Task(
    name="toy-pendulum",
    instruction="swing the pendulum",
    control_dt=0.02,
    build=toy_build,
    initialize=toy_initialize,
    expert=toy_expert,
    state=toy_state,
    facts=toy_facts,
    initial_arrays=toy_initial_arrays,
    cameras=("side_cam",),
    asset_revisions={"toy": "inline"},
)

OBS_FN = lambda arrays, meta: arrays["qpos"][:-1]
ACT_FN = lambda arrays, meta: arrays["ctrl"]
FORBIDDEN = ("success", "failure", "reward", "label", "done")


class FlywheelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.build = TOY_TASK.build()

    def collect(self, seeds, name="clean.hdf5", task=TOY_TASK):
        path = self.root / name
        collect_dataset(task, seeds, path, build_result=self.build)
        return path

    def test_collect_writes_robomimic_structure(self):
        path = self.collect([0, 1, 2])
        with h5py.File(path) as file:
            data = file["data"]
            self.assertEqual(list(data.keys()), ["demo_0", "demo_1", "demo_2"])
            self.assertEqual(int(data.attrs["total"]), 4 + 5 + 6)
            env_args = json.loads(data.attrs["env_args"])
            self.assertEqual(env_args["env_name"], "toy-pendulum")
            self.assertEqual(env_args["type"], 0)
            self.assertEqual(env_args["env_kwargs"]["instruction"], "swing the pendulum")
            self.assertEqual(data.attrs["foundry_schema"], SCHEMA)
            demo = data["demo_1"]
            self.assertEqual(int(demo.attrs["num_samples"]), 5)
            self.assertIn("<mujoco", demo.attrs["model_file"])
            self.assertEqual(demo["states"].shape, (5, mujoco.mj_stateSize(self.build[0], mujoco.mjtState.mjSTATE_INTEGRATION)))
            self.assertEqual(demo["actions"].dtype, np.float64)
            self.assertEqual(sorted(demo.keys()), ["actions", "expert", "final_state", "states"])
            self.assertNotIn("rewards", demo)
            self.assertNotIn("obs", demo)
        meta = read_meta(path)
        self.assertEqual(meta["instruction"], "swing the pendulum")
        self.assertEqual(meta["cameras"], ["side_cam"])
        self.assertEqual(meta["asset_revisions"], {"toy": "inline"})
        layout = {name: (offset, size) for name, offset, size in meta["state_layout"]}
        self.assertEqual(layout["TIME"], (0, 1))
        self.assertEqual(layout["QPOS"], (1, 1))
        self.assertEqual([e["seed"] for e in meta["episodes"]], [0, 1, 2])
        self.assertEqual(meta["episodes"][0]["phase_names"], ["push", "hold"])
        self.assertIn("final_qpos", meta["episodes"][0]["facts"])

    def test_missing_instruction_is_rejected(self):
        for value in ("", "   "):
            with self.assertRaises(ValueError):
                self.collect([0], task=dataclasses.replace(TOY_TASK, instruction=value))
        self.assertFalse((self.root / "clean.hdf5").exists())

    def test_replay_regenerates_task_arrays(self):
        path = self.collect([0, 1])
        arrays, report, demo = replay_file(TOY_TASK, self.build, path, "demo_0")
        self.assertEqual(report["max_error"], 0.0)
        self.assertEqual(arrays["ctrl"].shape, (4, 1))
        self.assertEqual(arrays["qpos"].shape, (5, 1))
        self.assertEqual(list(arrays["phase_name"]), ["push", "push", "hold", "hold"])
        self.assertEqual(int(arrays["seed"]), 0)
        self.assertEqual(float(arrays["start_q"]), demo["ep_meta"]["scene"]["start_q"])
        np.testing.assert_array_equal(arrays["target"][:, 0], [0.0, 0.1, 0.2, 0.30000000000000004])
        summary = verify_dataset_replay(TOY_TASK, self.build, path)
        self.assertEqual((summary["accepted"], summary["pass_rate"]), (2, 1.0))

    def test_replay_rejects_tampered_actions_and_changed_model(self):
        path = self.collect([0])
        with h5py.File(path, "r+") as file:
            file["data/demo_0/actions"][2, 0] += 0.5
        with self.assertRaises(ReplayError) as caught:
            replay_file(TOY_TASK, self.build, path, "demo_0")
        self.assertEqual(caught.exception.reason, "state_error_exceeds_threshold")
        self.assertEqual(caught.exception.step, 3)
        summary = verify_dataset_replay(TOY_TASK, self.build, path)
        self.assertEqual(summary["rejected"], 1)
        path = self.collect([0], name="other.hdf5")
        changed = TOY_TASK.build()
        changed[0].body_mass[1] *= 2
        with self.assertRaises(ReplayError):
            replay_file(TOY_TASK, changed, path, "demo_0")

    def test_noise_definition(self):
        limits = np.array([[-2, 2], [0, 0.072]])
        ctrl = np.tile([0.0, 0.036], (20000, 1))
        actions, noise = noisy_actions(ctrl, limits, 17)
        repeat, repeat_noise = noisy_actions(ctrl, limits, 17)
        np.testing.assert_array_equal(actions, repeat)
        np.testing.assert_array_equal(noise, repeat_noise)
        np.testing.assert_array_equal(actions, np.clip(ctrl + noise, limits[:, 0], limits[:, 1]))
        np.testing.assert_allclose((noise / np.ptp(limits, axis=1)).std(0), 0.3, atol=0.005)

    def test_variants_noise_subset_mixed(self):
        clean = self.collect([0, 1, 2])
        noise = write_noise_labels(clean)
        self.assertEqual(noise["episodes"], 3)
        demo = read_demo(clean, "demo_1")
        labels = demo["action_labels"]
        np.testing.assert_array_equal(
            labels["noise30"], np.clip(demo["actions"] + labels["noise30_unclipped_noise"], -1.0, 1.0)
        )
        expected, _ = noisy_actions(demo["actions"], np.array([[-1.0, 1.0]]), 1)
        np.testing.assert_array_equal(labels["noise30"], expected)
        subset = write_subset_mask(clean, count=2, selection_seed=7)
        self.assertEqual(len(subset["seeds"]), 2)
        with h5py.File(clean) as file:
            self.assertEqual(file["mask/subset25"].dtype.kind, "S")
        self.assertEqual(list_demos(clean, "subset25"), read_filter_key(clean, "subset25"))
        meta = read_meta(clean)
        self.assertEqual(set(meta["variants"]), {"noise30", "subset25"})
        self.assertEqual(meta["masks"], ["subset25"])
        failures = self.collect([2], name="failures.hdf5")
        mixed_path = self.root / "mixed_fail.hdf5"
        mixed = mix_failed_dataset(clean, failures, mixed_path)
        self.assertEqual(mixed["replaced_seeds"], [2])
        mixed_meta = read_meta(mixed_path)
        self.assertEqual([e["seed"] for e in mixed_meta["episodes"]], [0, 1, 2])
        self.assertEqual(mixed_meta["total"], 15)
        np.testing.assert_array_equal(
            read_demo(mixed_path, "demo_2")["states"], read_demo(failures, "demo_0")["states"]
        )
        self.assertEqual(read_demo(mixed_path, "demo_0")["action_labels"], {})
        for path in (clean, failures, mixed_path):
            assert_no_task_labels(path, FORBIDDEN)
        self.assertEqual(verify_dataset_replay(TOY_TASK, self.build, mixed_path)["pass_rate"], 1.0)

    def test_label_leak_scan(self):
        path = self.collect([0])
        with h5py.File(path, "r+") as file:
            file["data/demo_0"].attrs["success"] = True
        with self.assertRaises(ValueError):
            assert_no_task_labels(path, FORBIDDEN)
        path = self.collect([0], name="b.hdf5")
        with h5py.File(path, "r+") as file:
            file["data/demo_0/expert"].create_dataset("reward", data=np.zeros(4))
        with self.assertRaises(ValueError):
            assert_no_task_labels(path, FORBIDDEN)

    def test_frozen_judge(self):
        judge_dir = self.root / "judge"
        judge_dir.mkdir()
        judge_path = judge_dir / "judge.py"
        judge_path.write_text("def judge(value):\n    return value + 1\n")
        (judge_dir / "FROZEN.sha256").write_text(f"{sha256(judge_path)}  judge.py\n")
        self.assertEqual(verify_frozen(judge_dir)["judge.py"], sha256(judge_path))
        judge, _ = load_frozen_judge(judge_dir)
        self.assertEqual(judge(1), 2)
        judge_path.write_text("def judge(value):\n    return value + 2\n")
        with self.assertRaises(ValueError):
            judge(1)
        with self.assertRaises(ValueError):
            verify_frozen(judge_dir)

    def test_load_dataset_filter_key_and_action_label(self):
        clean = self.collect([0, 1, 2])
        write_noise_labels(clean)
        write_subset_mask(clean, count=2, selection_seed=7)
        obs, acts, meta = load_dataset(
            clean, OBS_FN, ACT_FN, task=TOY_TASK, build_result=self.build,
            expected_episodes=3, allowed_seeds=[0, 1, 2],
        )
        self.assertEqual(obs.shape, (15, 1))
        self.assertEqual(meta["selected_demos"], ["demo_0", "demo_1", "demo_2"])
        _, noisy, _ = load_dataset(
            clean, OBS_FN, ACT_FN, task=TOY_TASK, build_result=self.build, action_label="noise30"
        )
        expected = np.concatenate([read_demo(clean, n)["action_labels"]["noise30"] for n in list_demos(clean)])
        np.testing.assert_array_equal(noisy, expected)
        sub_obs, _, sub_meta = load_dataset(
            clean, OBS_FN, ACT_FN, task=TOY_TASK, build_result=self.build, filter_key="subset25",
            expected_episodes=2,
        )
        self.assertEqual(sub_meta["selected_demos"], list_demos(clean, "subset25"))
        with self.assertRaises(ValueError):
            load_dataset(clean, OBS_FN, ACT_FN, task=TOY_TASK, build_result=self.build, allowed_seeds=[0])

    def test_train_and_rollout(self):
        clean = self.collect([0, 1])
        obs, acts, _ = load_dataset(
            clean, OBS_FN, ACT_FN, task=TOY_TASK, build_result=self.build, expected_episodes=2
        )
        x, mean_x, std_x = normalize(obs)
        y, mean_y, std_y = normalize(acts)
        stats = {"obs_mean": mean_x, "obs_std": std_x, "act_mean": mean_y, "act_std": std_y}
        settings = {
            "hidden_sizes": [8],
            "activation": "SiLU",
            "updates": 20,
            "batch_size": 8,
            "learning_rate_start": 0.01,
            "learning_rate_end": 0.001,
            "weight_decay": 0.0,
        }
        model, metrics = train("bc", x, y, stats, settings, 17)
        self.assertEqual(tuple(model(torch.zeros(1, 1)).shape), (1, 1))
        self.assertTrue(np.isfinite(metrics["normalized_train_mse"]))

        def toy_method(x, y, stats, settings, seed):
            trained, metrics = train_bc_reference(x, y, stats, settings, seed)
            return trained, {"toy": True, **metrics}

        train_bc_reference = TRAINING_METHODS["bc"]
        if "toy-copy" not in TRAINING_METHODS:
            register_training_method("toy-copy")(toy_method)
        _, custom_metrics = train("toy-copy", x, y, stats, settings, 17)
        self.assertTrue(custom_metrics["toy"])
        checkpoint_path = save_checkpoint(model, stats, settings, self.root / "students", 17, dataset="clean")
        self.assertTrue(checkpoint_path.is_file())

        policy = lambda step, model, data, robot, scene, last: np.array([0.1])
        arrays, scene = rollout(TOY_TASK, policy, 0, 4)
        self.assertEqual(arrays["ctrl"].shape, (4, 1))
        self.assertEqual(arrays["qpos"].shape, (5, 1))
        self.assertNotIn("model_sha256", arrays)
        self.assertEqual(float(arrays["start_q"].item()), scene["start_q"])
        summary = summarise(
            [
                {"success": True, "conditions": {"a": True}},
                {"success": False, "conditions": {"a": False}},
            ]
        )
        self.assertEqual(summary["successes"], 1)
        self.assertEqual(summary["failed_condition_counts"]["a"], 1)
        low, high = wilson(1, 2)
        self.assertTrue(0 <= low <= 0.5 <= high <= 1)


if __name__ == "__main__":
    unittest.main()
