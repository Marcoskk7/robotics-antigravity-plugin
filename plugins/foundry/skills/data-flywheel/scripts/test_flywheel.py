"""Tests for the task-agnostic data-flywheel pipeline using a toy pendulum task."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import numpy as np
import torch

from collect import collect_dataset, collect_episode, replay_dataset_episode
from dataset import read_episode, read_manifest, sha256, write_json
from degrade import (
    mix_failed_dataset,
    noisy_actions,
    write_noise_dataset,
    write_subset_dataset,
)
from episode import Recorder, model_hash, replay_episode
from evaluate import rollout, summarise, wilson
from frozen_judge import load_frozen_judge, verify_frozen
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
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom name="arm_geom" type="capsule" size="0.03 0.2" pos="0 0 -0.2"/>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="hinge" gear="1" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


def toy_build():
    model = mujoco.MjModel.from_xml_string(TOY_XML)
    return model, None, {}, model_hash(model)


def toy_initialize(model, robot, properties, seed):
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[0] = rng.uniform(-0.4, 0.4)
    mujoco.mj_forward(model, data)
    return data, {"start_q": float(data.qpos[0])}


def toy_expert(model, data, robot, properties, scene):
    for step in range(6):
        yield ExpertStep(
            name="push" if step < 3 else "hold",
            ctrl=np.array([0.4 if step < 3 else 0.0]),
        )


def toy_state(model, data, robot):
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}


def toy_facts(arrays, scene):
    return {"final_qpos": arrays["qpos"][-1].tolist()}


def toy_initial_arrays(data, scene):
    return {"start_q": np.asarray(scene["start_q"])}


TOY_TASK = Task(
    name="toy-pendulum",
    control_dt=0.02,
    build=toy_build,
    initialize=toy_initialize,
    expert=toy_expert,
    state=toy_state,
    facts=toy_facts,
    initial_arrays=toy_initial_arrays,
)

OBS_FN = lambda arrays, manifest: arrays["qpos"][:-1]
ACT_FN = lambda arrays, manifest: arrays["ctrl"]


class FlywheelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_collect_dataset_and_replay(self):
        folder = self.root / "clean"
        manifest = collect_dataset(TOY_TASK, [0, 1], folder)
        self.assertEqual(manifest["schema"], "foundry.dataset.v1")
        self.assertEqual(manifest["task"], "toy-pendulum")
        self.assertEqual([e["seed"] for e in manifest["episodes"]], [0, 1])
        entry = manifest["episodes"][0]
        arrays = read_episode(folder, entry)
        self.assertEqual(arrays["ctrl"].shape, (6, 1))
        self.assertEqual(arrays["qpos"].shape, (7, 1))
        self.assertEqual(arrays["phase_name"][0], "push")
        self.assertEqual(arrays["phase_name"][-1], "hold")
        self.assertEqual(int(arrays["seed"].item()), 0)
        self.assertEqual(float(arrays["start_q"].item()), entry["scene"]["start_q"])
        result = replay_dataset_episode(TOY_TASK.build()[0], folder, entry, 0.02)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["reason"], "ok")

    def test_replay_rejects_changed_model_and_ctrl(self):
        folder = self.root / "clean"
        manifest = collect_dataset(TOY_TASK, [0], folder)
        entry = manifest["episodes"][0]
        changed_model = TOY_TASK.build()[0]
        changed_model.opt.timestep *= 2
        self.assertEqual(
            replay_dataset_episode(changed_model, folder, entry, 0.02)["reason"],
            "model_hash_mismatch",
        )
        path = folder / entry["npz"]
        with np.load(path, allow_pickle=False) as file:
            arrays = {key: file[key].copy() for key in file.files}
        arrays["ctrl"][:] += 0.5
        np.savez_compressed(path, **arrays)
        entry["npz_sha256"] = sha256(path)
        result = replay_dataset_episode(TOY_TASK.build()[0], folder, entry, 0.02)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "state_error_exceeds_threshold")

    def test_noise_definition(self):
        limits = np.array([[-2, 2], [0, 0.072]])
        ctrl = np.tile([0.0, 0.036], (20000, 1))
        actions, noise = noisy_actions(ctrl, limits, 17)
        repeat, repeat_noise = noisy_actions(ctrl, limits, 17)
        np.testing.assert_array_equal(actions, repeat)
        np.testing.assert_array_equal(noise, repeat_noise)
        np.testing.assert_array_equal(actions, np.clip(ctrl + noise, limits[:, 0], limits[:, 1]))
        np.testing.assert_allclose((noise / np.ptp(limits, axis=1)).std(0), 0.3, atol=0.005)

    def test_degrade_pipeline(self):
        clean = self.root / "clean"
        collect_dataset(TOY_TASK, [0, 1], clean)
        noise = write_noise_dataset(clean, self.root / "noise30")
        self.assertEqual(len(noise["episodes"]), 2)
        self.assertEqual(noise["episodes"][0]["variant"], "offline_action_label_noise30")
        with np.load(clean / noise["episodes"][0]["npz"]) as c, np.load(
            self.root / "noise30" / noise["episodes"][0]["npz"]
        ) as n:
            np.testing.assert_array_equal(c["ctrl"], n["ctrl_clean"])
            np.testing.assert_array_equal(n["ctrl"], np.clip(n["ctrl_clean"] + n["action_noise_unclipped"], -1.0, 1.0))
            np.testing.assert_array_equal(c["qpos"], n["qpos"])
        subset = write_subset_dataset(clean, self.root / "subset25", count=1, selection_seed=7)
        self.assertEqual(len(subset["episodes"]), 1)
        entry = subset["episodes"][0]
        self.assertEqual(sha256(clean / entry["npz"]), sha256(self.root / "subset25" / entry["npz"]))
        failures = self.root / "failures"
        collect_dataset(TOY_TASK, [0], failures)
        mixed = mix_failed_dataset(clean, failures, self.root / "mixed_fail")
        self.assertEqual([e["seed"] for e in mixed["episodes"]], [0, 1])
        self.assertEqual(mixed["failure_fraction"], 0.5)
        self.assertEqual(
            sha256(self.root / "mixed_fail" / mixed["episodes"][0]["npz"]),
            sha256(failures / mixed["episodes"][0]["npz"]),
        )
        self.assertEqual(
            sha256(self.root / "mixed_fail" / mixed["episodes"][1]["npz"]),
            sha256(clean / mixed["episodes"][1]["npz"]),
        )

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

    def test_train_and_rollout(self):
        clean = self.root / "clean"
        collect_dataset(TOY_TASK, [0, 1], clean)
        obs, acts, manifest = load_dataset(
            clean, OBS_FN, ACT_FN, expected_episodes=2, allowed_seeds=[0, 1]
        )
        self.assertEqual(obs.shape, (12, 1))
        self.assertEqual(acts.shape, (12, 1))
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
        self.assertIn("normalized_train_mse", metrics)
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
        self.assertEqual(manifest["model_sha256"], TOY_TASK.build()[3])

        policy = lambda step, model, data, robot, scene, last: np.array([0.1])
        arrays, scene = rollout(TOY_TASK, policy, 0, 4)
        self.assertEqual(arrays["ctrl"].shape, (4, 1))
        self.assertEqual(arrays["qpos"].shape, (5, 1))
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

    def test_recorder_replay(self):
        model = toy_build()[0]
        original = model_hash(model)
        self.assertEqual(original, model_hash(toy_build()[0]))
        model.opt.timestep *= 2
        self.assertNotEqual(original, model_hash(model))
        model = toy_build()[0]
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        recorder = Recorder(model)
        recorder.start(data)
        for _ in range(8):
            data.ctrl[:] = 0.2
            mujoco.mj_step(model, data)
            recorder.append(data)
        manifest_path = recorder.save(self.root / "episode", 0)
        result = replay_episode(toy_build()[0], manifest_path, 1e-12)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["steps_compared"], 8)
        changed = toy_build()[0]
        changed.opt.timestep *= 2
        self.assertEqual(replay_episode(changed, manifest_path, 1e-12)["reason"], "model_hash_mismatch")


if __name__ == "__main__":
    unittest.main()
