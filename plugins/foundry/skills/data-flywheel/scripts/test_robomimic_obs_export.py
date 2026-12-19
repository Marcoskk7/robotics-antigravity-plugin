"""Structure tests for the robomimic full-observation export (robomimic is not imported)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pytest

from collect import collect_dataset
from dataset import read_demo
from degrade import write_noise_labels, write_subset_mask
from replay import replay_file
from robomimic_obs_export import export_robomimic_obs
from test_flywheel import TOY_TASK

SIZE = (32, 48)


@pytest.fixture()
def source(tmp_path):
    built = TOY_TASK.build()
    path = tmp_path / "clean.hdf5"
    collect_dataset(TOY_TASK, [0, 1, 2], path, build_result=built)
    write_noise_labels(path)
    write_subset_mask(path, count=2, selection_seed=7)
    return path, built


def test_official_structure(source, tmp_path):
    path, built = source
    out = tmp_path / "exports" / "clean_robomimic_obs.hdf5"
    export_robomimic_obs(path, TOY_TASK, out, build_result=built, image_size=SIZE, include_next_obs=True)
    with h5py.File(path) as src, h5py.File(out) as f:
        data = f["data"]
        demos = sorted(data.keys(), key=lambda n: int(n[5:]))
        assert demos == ["demo_0", "demo_1", "demo_2"]
        assert int(data.attrs["total"]) == sum(int(data[n].attrs["num_samples"]) for n in demos) == 15
        env_args = json.loads(data.attrs["env_args"])
        assert {"env_name", "type", "env_kwargs"} <= set(env_args)
        assert isinstance(env_args["type"], int)
        export = json.loads(data.attrs["foundry_export"])
        assert export["source_file"] == "clean.hdf5"
        assert f["mask/subset25"].dtype.kind == "S"
        assert list(f["mask/subset25"][()]) == list(src["mask/subset25"][()])
        for name in demos:
            demo = data[name]
            n = int(demo.attrs["num_samples"])
            assert "rewards" not in demo and "dones" not in demo
            np.testing.assert_array_equal(demo["actions"][()], src[f"data/{name}/actions"][()])
            np.testing.assert_array_equal(demo["states"][()], src[f"data/{name}/states"][()])
            assert "noise30" in demo["action_labels"]
            image = demo["obs/side_cam_image"]
            assert image.dtype == np.uint8 and image.shape == (n, *SIZE, 3)
            assert demo["next_obs/side_cam_image"].shape == (n, *SIZE, 3)
            assert demo["obs/state"].shape == (n, 2)
            info = json.loads(demo.attrs["camera_info"])["side_cam"]
            assert info["height"] == SIZE[0] and info["width"] == SIZE[1]
            assert len(info["intrinsics"]) == 3
            assert demo.attrs["model_file"] == src[f"data/{name}"].attrs["model_file"]
        arrays, _, _ = replay_file(TOY_TASK, built, path, "demo_1")
        np.testing.assert_array_equal(data["demo_1/obs/state"][()][:, 0], arrays["qpos"][:-1, 0])
        np.testing.assert_array_equal(data["demo_1/next_obs/state"][()][:, 0], arrays["qpos"][1:, 0])
        assert float(data["demo_0/obs/side_cam_image"][()].mean()) > 0


def test_filter_key_restricts_demos_and_masks(source, tmp_path):
    path, built = source
    out = tmp_path / "subset.hdf5"
    export_robomimic_obs(path, TOY_TASK, out, build_result=built, filter_key="subset25", cameras=())
    with h5py.File(out) as f:
        kept = sorted(f["data"].keys())
        assert len(kept) == 2
        assert sorted(x.decode() for x in f["mask/subset25"][()]) == kept
        assert "obs/state" in f[f"data/{kept[0]}"]
        assert not any(key.endswith("_image") for key in f[f"data/{kept[0]}/obs"].keys())


def test_source_untouched_and_errors(source, tmp_path):
    path, built = source
    before = path.read_bytes()
    out = tmp_path / "x.hdf5"
    export_robomimic_obs(path, TOY_TASK, out, build_result=built, cameras=())
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        export_robomimic_obs(path, TOY_TASK, out, build_result=built, cameras=())
    with h5py.File(path, "r+") as f:
        f["data/demo_2/actions"][0, 0] += 0.2
    bad = tmp_path / "bad.hdf5"
    with pytest.raises(ValueError, match="state_error_exceeds_threshold"):
        export_robomimic_obs(path, TOY_TASK, bad, build_result=built, cameras=())
    assert not bad.exists()
    with pytest.raises(ValueError, match="generic_state_obs"):
        export_robomimic_obs(path, TOY_TASK, tmp_path / "y.hdf5", obs_fn=lambda a, m: a["qpos"][:-1], include_next_obs=True)
    assert read_demo(path, "demo_0")["actions"].shape == (4, 1)
