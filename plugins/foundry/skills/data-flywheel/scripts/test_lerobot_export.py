"""Tests for exporting robomimic-HDF5 datasets to the official LeRobot v3.0 format."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataclasses

import h5py
import mujoco
import numpy as np
import pytest

import datasets

datasets.disable_progress_bars()

from collect import collect_dataset
from dataset import read_demo, read_meta, write_json
from degrade import write_noise_labels, write_subset_mask
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION, LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot_export import export_lerobot
from replay import replay_demo, replay_file
from test_flywheel import TOY_TASK

SIZE = (64, 64)
FPS = 50


def obs_fn(arrays, meta):
    return np.concatenate([arrays["qpos"][:-1], arrays["qvel"][:-1]], axis=1)


def act_fn(arrays, meta):
    return arrays["ctrl"]


@pytest.fixture(scope="module")
def built():
    return TOY_TASK.build()


def _make_source(tmp_path: Path, built, name: str = "clean.hdf5", seeds=(2, 0, 1)) -> Path:
    path = tmp_path / name
    collect_dataset(TOY_TASK, list(seeds), path, build_result=built)
    return path


def _expected(path: Path, built, names):
    out = []
    for name in names:
        arrays, _, _ = replay_file(TOY_TASK, built, path, name)
        out.append((obs_fn(arrays, None).astype(np.float32), act_fn(arrays, None).astype(np.float32)))
    return out


def _labels(path: Path):
    meta = read_meta(path)
    rows = [
        {"demo": e["demo"], "seed": e["seed"], "success": e["seed"] != 0,
         "conditions": {"a": e["seed"] != 0}, "values": {}}
        for e in meta["episodes"]
    ]
    labels = path.with_name(path.stem + ".labels.json")
    write_json(labels, {"dataset": path.name, "episodes": rows})
    return labels


def test_export_cameras_instruction_loader_and_replay(tmp_path, built):
    source = _make_source(tmp_path, built)
    labels = _labels(source)
    names = ["demo_0", "demo_1", "demo_2"]
    expected = _expected(source, built, names)
    export_dir = tmp_path / "lerobot"
    provenance = export_lerobot(
        source, TOY_TASK, export_dir, obs_fn=obs_fn, act_fn=act_fn, build_result=built,
        labels_path=labels, image_size=SIZE, robot_type="toy_pendulum",
    )
    assert (export_dir / "meta" / "info.json").is_file()
    assert (export_dir / "meta" / "tasks.parquet").is_file()
    assert list((export_dir / "videos" / "observation.images.side_cam").rglob("*.mp4"))

    metadata = LeRobotDatasetMetadata("foundry/dataset", root=export_dir)
    assert metadata.total_episodes == 3
    assert metadata.total_frames == 15
    assert metadata.fps == FPS
    assert metadata.video_keys == ["observation.images.side_cam"]
    assert metadata.robot_type == "toy_pendulum"
    info = json.loads((export_dir / "meta" / "info.json").read_text())
    assert info["codebase_version"] == CODEBASE_VERSION == "v3.0"
    for banned in ("success", "failure", "reward", "done", "label"):
        assert not any(banned in key for key in metadata.features)
    assert [row["length"] for row in metadata.episodes] == [6, 4, 5]

    dataset = LeRobotDataset("foundry/dataset", root=export_dir)
    assert len(dataset) == 15
    cursor = 0
    for episode_index, (obs_expected, act_expected) in enumerate(expected):
        for frame_index in range(len(obs_expected)):
            item = dataset[cursor]
            np.testing.assert_array_equal(item["observation.state"].numpy(), obs_expected[frame_index])
            np.testing.assert_array_equal(item["action"].numpy().reshape(-1), act_expected[frame_index])
            assert int(item["episode_index"]) == episode_index
            assert int(item["frame_index"]) == frame_index
            assert item["task"] == "swing the pendulum"
            image = item["observation.images.side_cam"]
            assert tuple(image.shape) == (3, *SIZE)
            assert float(image.mean()) > 0.0
            cursor += 1

    written = json.loads((export_dir / "meta" / "foundry_manifest.json").read_text())
    assert written == provenance
    assert written["schema"] == "foundry.lerobot_export.v2"
    assert written["source_file"] == "clean.hdf5"
    assert written["instruction"] == "swing the pendulum"
    assert written["asset_revisions"] == {"toy": "inline"}
    assert set(written["cameras"]) == {"side_cam"}
    assert written["cameras"]["side_cam"]["height"] == SIZE[0]
    assert [e["seed"] for e in written["episodes"]] == [2, 0, 1]
    assert [e["demo"] for e in written["episodes"]] == names
    assert written["exporter"]["lerobot_version"] == importlib.metadata.version("lerobot")
    assert not any("sha256" in key for key in json.dumps(written).split('"') if key)

    sidecar = json.loads((export_dir / "meta" / "foundry_labels.json").read_text())
    assert [(r["episode_index"], r["seed"], r["success"]) for r in sidecar["episodes"]] == [
        (0, 2, True), (1, 0, False), (2, 1, True),
    ]

    # Round trip: float32 LeRobot actions dynamically replayed from the source demo.
    meta = read_meta(source)
    for item in written["episodes"]:
        rows = [dataset[i] for i in range(len(dataset)) if int(dataset[i]["episode_index"]) == item["episode_index"]]
        actions = np.stack([row["action"].numpy().reshape(-1) for row in rows])
        demo = read_demo(source, item["demo"])
        assert int(demo["ep_meta"]["seed"]) == item["seed"]
        _, report = replay_demo(TOY_TASK, built, demo, meta, actions=actions)
        assert report["max_qpos_error_vs_states"] < 1e-5


def test_filter_key_action_label_and_state_only(tmp_path, built):
    source = _make_source(tmp_path, built, seeds=(0, 1, 2))
    write_noise_labels(source)
    write_subset_mask(source, count=2, selection_seed=7)
    output = tmp_path / "subset"
    provenance = export_lerobot(
        source, TOY_TASK, output, obs_fn=obs_fn, act_fn=act_fn, build_result=built,
        filter_key="subset25", action_label="noise30", cameras=(),
    )
    selected = [e["demo"] for e in provenance["episodes"]]
    assert len(selected) == 2 and provenance["filter_key"] == "subset25"
    metadata = LeRobotDatasetMetadata("foundry/dataset", root=output)
    assert metadata.video_keys == []
    dataset = LeRobotDataset("foundry/dataset", root=output)
    noisy = np.concatenate([read_demo(source, n)["action_labels"]["noise30"] for n in selected])
    loaded = np.stack([dataset[i]["action"].numpy().reshape(-1) for i in range(len(dataset))])
    np.testing.assert_array_equal(loaded, noisy.astype(np.float32))


def test_tampered_source_is_rejected(tmp_path, built):
    source = _make_source(tmp_path, built)
    with h5py.File(source, "r+") as file:
        file["data/demo_1/actions"][1, 0] += 0.3
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="state_error_exceeds_threshold"):
        export_lerobot(source, TOY_TASK, output, build_result=built, cameras=())
    assert not output.exists()


def test_missing_instruction_and_camera_are_rejected(tmp_path, built):
    source = _make_source(tmp_path, built, seeds=(0,))
    with h5py.File(source, "r+") as file:
        meta = json.loads(file["data"].attrs["foundry_meta"])
        meta["instruction"] = ""
        file["data"].attrs["foundry_meta"] = json.dumps(meta)
    with pytest.raises(ValueError, match="instruction"):
        export_lerobot(source, TOY_TASK, tmp_path / "out1", build_result=built)
    other = _make_source(tmp_path, built, name="other.hdf5", seeds=(0,))
    with pytest.raises(ValueError, match="camera 'nope' not found"):
        export_lerobot(other, TOY_TASK, tmp_path / "out2", build_result=built, cameras=("nope",))
    assert not (tmp_path / "out1").exists() and not (tmp_path / "out2").exists()


def test_fps_validation(tmp_path, built):
    task = dataclasses.replace(TOY_TASK, control_dt=0.03)
    source = tmp_path / "slow.hdf5"
    collect_dataset(task, [0], source, build_result=built)
    with pytest.raises(ValueError, match="non-integer fps"):
        export_lerobot(source, task, tmp_path / "out", build_result=built, cameras=())


def test_obs_and_action_shape_validation(tmp_path, built):
    source = _make_source(tmp_path, built, seeds=(0, 1))
    common = dict(build_result=built, cameras=())

    def short_obs(arrays, meta):
        return obs_fn(arrays, meta)[:-1]

    with pytest.raises(ValueError, match="observation length"):
        export_lerobot(source, TOY_TASK, tmp_path / "out-len", obs_fn=short_obs, act_fn=act_fn, **common)

    def one_dimensional_obs(arrays, meta):
        return obs_fn(arrays, meta)[:, 0]

    with pytest.raises(ValueError, match="2D"):
        export_lerobot(source, TOY_TASK, tmp_path / "out-1d", obs_fn=one_dimensional_obs, act_fn=act_fn, **common)

    def varying_obs(arrays, meta):
        obs = obs_fn(arrays, meta)
        return obs[:, :1] if int(arrays["seed"]) == 1 else obs

    with pytest.raises(ValueError, match="observation dimension"):
        export_lerobot(source, TOY_TASK, tmp_path / "out-dim", obs_fn=varying_obs, act_fn=act_fn, **common)

    def nonfinite_obs(arrays, meta):
        obs = obs_fn(arrays, meta).copy()
        obs[0, 0] = np.nan
        return obs

    with pytest.raises(ValueError, match="non-finite"):
        export_lerobot(source, TOY_TASK, tmp_path / "out-nan", obs_fn=nonfinite_obs, act_fn=act_fn, **common)
    for name in ("out-len", "out-1d", "out-dim", "out-nan"):
        assert not (tmp_path / name).exists()


def test_existing_output_is_rejected(tmp_path, built):
    source = _make_source(tmp_path, built, seeds=(0,))
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        export_lerobot(source, TOY_TASK, output, build_result=built)
