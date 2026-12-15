"""Tests for exporting foundry datasets to the official LeRobot v3.0 format."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import numpy as np
import pytest

import datasets

datasets.disable_progress_bars()

from collect import collect_dataset
from dataset import read_episode, sha256, write_json
from episode import model_hash
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION, LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot_export import export_lerobot
from task import ExpertStep, Task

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
    return data, {"start_q": float(data.qpos[0]), "steps": 4 + seed % 3}


def toy_expert(model, data, robot, properties, scene):
    for step in range(scene["steps"]):
        yield ExpertStep(
            name="push" if step < 2 else "hold",
            ctrl=np.array([0.4 if step < 2 else -0.2]),
        )


def toy_state(model, data, robot):
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}


def toy_facts(arrays, scene):
    return {"final_qpos": arrays["qpos"][-1].tolist()}


def toy_initial_arrays(data, scene):
    return {"start_q": np.asarray(scene["start_q"])}


TOY_TASK = Task(
    name="toy-lerobot",
    control_dt=0.02,
    build=toy_build,
    initialize=toy_initialize,
    expert=toy_expert,
    state=toy_state,
    facts=toy_facts,
    initial_arrays=toy_initial_arrays,
)


def obs_fn(arrays, manifest):
    return np.concatenate([arrays["qpos"][:-1], arrays["qvel"][:-1]], axis=1)


def act_fn(arrays, manifest):
    return arrays["ctrl"]


def _make_source(tmp_path: Path, name: str = "clean", seeds=(2, 0, 1)):
    source = tmp_path / name
    manifest = collect_dataset(TOY_TASK, list(seeds), source)
    return source, manifest


def _expected_episodes(source: Path, manifest):
    expected = []
    for entry in manifest["episodes"]:
        arrays = read_episode(source, entry)
        expected.append(
            (
                obs_fn(arrays, manifest).astype(np.float32),
                act_fn(arrays, manifest).astype(np.float32),
            )
        )
    return expected


def test_export_official_loader_replay_and_provenance(tmp_path):
    source, manifest = _make_source(tmp_path)
    write_json(source / "labels.json", {"episodes": [{"seed": 2, "success": True}]})
    expected = _expected_episodes(source, manifest)
    export_dir = tmp_path / "lerobot"
    judge_hashes = {"judge.py": "a" * 64}

    provenance = export_lerobot(
        source, obs_fn, act_fn, export_dir, judge_hashes=judge_hashes
    )

    assert (export_dir / "meta" / "info.json").is_file()
    assert (export_dir / "meta" / "foundry_manifest.json").is_file()
    assert (export_dir / "meta" / "tasks.parquet").is_file()
    assert list((export_dir / "data").rglob("*.parquet"))
    assert not list(export_dir.rglob("labels.json"))

    metadata = LeRobotDatasetMetadata("foundry/dataset", root=export_dir)
    assert metadata.total_episodes == 3
    assert metadata.total_frames == 15
    assert metadata.fps == 50
    info = json.loads((export_dir / "meta" / "info.json").read_text())
    assert info["codebase_version"] == CODEBASE_VERSION == "v3.0"
    features = metadata.features
    assert set(features) == {
        "observation.state",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    assert features["observation.state"]["dtype"] == "float32"
    assert tuple(features["observation.state"]["shape"]) == (2,)
    assert features["action"]["dtype"] == "float32"
    assert tuple(features["action"]["shape"]) == (1,)
    for banned in ("success", "failure", "reward", "done", "label"):
        assert banned not in features

    episode_rows = list(metadata.episodes)
    assert [row["episode_index"] for row in episode_rows] == [0, 1, 2]
    assert [row["length"] for row in episode_rows] == [6, 4, 5]
    assert [row["dataset_from_index"] for row in episode_rows] == [0, 6, 10]
    assert [row["dataset_to_index"] for row in episode_rows] == [6, 10, 15]

    dataset = LeRobotDataset("foundry/dataset", root=export_dir)
    assert dataset.num_episodes == 3
    assert dataset.num_frames == 15
    assert len(dataset) == 15
    cursor = 0
    global_index = 0
    for episode_index, (obs_expected, act_expected) in enumerate(expected):
        for frame_index in range(len(obs_expected)):
            item = dataset[cursor]
            obs_loaded = item["observation.state"].numpy()
            act_loaded = item["action"].numpy().reshape(-1)
            assert obs_loaded.dtype == np.float32
            assert act_loaded.dtype == np.float32
            np.testing.assert_array_equal(obs_loaded, obs_expected[frame_index])
            np.testing.assert_array_equal(act_loaded, act_expected[frame_index])
            assert int(item["episode_index"]) == episode_index
            assert int(item["frame_index"]) == frame_index
            assert int(item["index"]) == global_index
            assert item["task"] == "toy-lerobot"
            assert int(item["task_index"]) == 0
            assert float(item["timestamp"]) == pytest.approx(
                frame_index / 50.0, rel=0, abs=1e-6
            )
            cursor += 1
            global_index += 1

    written = json.loads(
        (export_dir / "meta" / "foundry_manifest.json").read_text()
    )
    assert written == provenance
    assert written["schema"] == "foundry.lerobot_export.v1"
    assert written["source_dataset_schema"] == "foundry.dataset.v1"
    assert written["source_manifest_sha256"] == sha256(source / "manifest.json")
    assert written["model_sha256"] == manifest["model_sha256"]
    assert written["task"] == "toy-lerobot"
    assert written["judge_hashes"] == judge_hashes
    assert written["fps"] == 50
    assert written["control_dt_s"] == 0.02
    assert written["features"] == {
        "observation.state": {"dtype": "float32", "shape": [2], "names": None},
        "action": {"dtype": "float32", "shape": [1], "names": None},
    }
    assert written["total_episodes"] == 3
    assert written["total_frames"] == 15
    assert written["episodes"] == [
        {
            "episode_index": index,
            "seed": int(entry["seed"]),
            "source_npz": entry["npz"],
            "source_npz_sha256": entry["npz_sha256"],
            "frames": len(expected[index][0]),
        }
        for index, entry in enumerate(manifest["episodes"])
    ]
    assert [episode["seed"] for episode in written["episodes"]] == [2, 0, 1]
    assert written["exporter"]["script"] == "lerobot_export.py"
    assert written["exporter"]["script_sha256"] == sha256(
        Path(export_lerobot.__code__.co_filename)
    )
    assert written["exporter"]["lerobot_version"] == importlib.metadata.version(
        "lerobot"
    )
    assert written["exporter"]["lerobot_codebase_version"] == "v3.0"
    assert written["exporter"]["numpy_version"] == np.__version__


def test_tampered_episode_hash_is_rejected(tmp_path):
    source, manifest = _make_source(tmp_path)
    path = source / manifest["episodes"][0]["npz"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["ctrl"] = arrays["ctrl"] + 1.0
    np.savez_compressed(path, **arrays)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="hash mismatch"):
        export_lerobot(source, obs_fn, act_fn, output)
    assert not output.exists()


def test_missing_manifest_and_episode_npz_are_rejected(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    output = tmp_path / "out1"
    with pytest.raises(FileNotFoundError, match="manifest"):
        export_lerobot(empty, obs_fn, act_fn, output)
    assert not output.exists()

    source, manifest = _make_source(tmp_path, name="clean2", seeds=(0,))
    (source / manifest["episodes"][0]["npz"]).unlink()
    output = tmp_path / "out2"
    with pytest.raises(FileNotFoundError):
        export_lerobot(source, obs_fn, act_fn, output)
    assert not output.exists()


def test_manifest_and_fps_validation(tmp_path):
    source, manifest = _make_source(tmp_path, name="clean3", seeds=(0, 1))
    manifest_path = source / "manifest.json"

    changed = json.loads(manifest_path.read_text())
    changed["episodes"][0]["model_sha256"] = "0" * 64
    write_json(manifest_path, changed)
    with pytest.raises(ValueError, match="model_sha256"):
        export_lerobot(source, obs_fn, act_fn, tmp_path / "out-model")

    changed = json.loads(manifest_path.read_text())
    changed["model_sha256"] = manifest["model_sha256"]
    changed["episodes"][0]["model_sha256"] = manifest["model_sha256"]
    changed["episodes"][1]["control_dt_s"] = 0.01
    write_json(manifest_path, changed)
    with pytest.raises(ValueError, match="inconsistent control_dt_s"):
        export_lerobot(source, obs_fn, act_fn, tmp_path / "out-fps")

    changed = json.loads(manifest_path.read_text())
    changed["episodes"][1]["control_dt_s"] = 0.03
    changed["episodes"][0]["control_dt_s"] = 0.03
    write_json(manifest_path, changed)
    with pytest.raises(ValueError, match="non-integer fps"):
        export_lerobot(source, obs_fn, act_fn, tmp_path / "out-fps2")


def test_obs_and_action_shape_validation(tmp_path):
    source, manifest = _make_source(tmp_path, name="clean4", seeds=(0, 1))

    def short_obs(arrays, manifest):
        return obs_fn(arrays, manifest)[:-1]

    with pytest.raises(ValueError, match="observation length"):
        export_lerobot(source, short_obs, act_fn, tmp_path / "out-len")

    def one_dimensional_obs(arrays, manifest):
        return obs_fn(arrays, manifest)[:, 0]

    with pytest.raises(ValueError, match="2D"):
        export_lerobot(source, one_dimensional_obs, act_fn, tmp_path / "out-1d")

    def varying_obs(arrays, manifest):
        obs = obs_fn(arrays, manifest)
        return obs[:, :1] if int(arrays["seed"]) == 1 else obs

    with pytest.raises(ValueError, match="observation dimension"):
        export_lerobot(source, varying_obs, act_fn, tmp_path / "out-dim")

    def varying_act(arrays, manifest):
        act = act_fn(arrays, manifest)
        return np.concatenate([act, act], axis=1) if int(arrays["seed"]) == 1 else act

    with pytest.raises(ValueError, match="action dimension"):
        export_lerobot(source, obs_fn, varying_act, tmp_path / "out-act-dim")

    def nonfinite_obs(arrays, manifest):
        obs = obs_fn(arrays, manifest).copy()
        obs[0, 0] = np.nan
        return obs

    with pytest.raises(ValueError, match="non-finite"):
        export_lerobot(source, nonfinite_obs, act_fn, tmp_path / "out-nan")

    for name in ("out-len", "out-1d", "out-dim", "out-act-dim", "out-nan"):
        assert not (tmp_path / name).exists()


def test_existing_output_is_rejected(tmp_path):
    source, _ = _make_source(tmp_path, name="clean5", seeds=(0,))
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        export_lerobot(source, obs_fn, act_fn, output)
