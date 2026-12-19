"""Tests for the shared replay module (``replay.py``) on the toy pendulum task."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import mujoco
import numpy as np
import pytest

from collect import collect_dataset, collect_episode, dataset_meta
from dataset import create_file, read_demo, read_meta
from replay import ReplayError, replay_demo, replay_file, verify_dataset_replay
from test_flywheel import TOY_TASK


@pytest.fixture()
def built():
    return TOY_TASK.build()


@pytest.fixture()
def clean(tmp_path, built):
    path = tmp_path / "clean.hdf5"
    collect_dataset(TOY_TASK, [0, 1, 2], path, build_result=built)
    return path


def test_replay_matches_collection_arrays_bit_for_bit(tmp_path, built):
    path = tmp_path / "one.hdf5"
    from collect import env_args

    with create_file(path, env_args=env_args(TOY_TASK, built), meta=dataset_meta(TOY_TASK, built)) as file:
        _, collected = collect_episode(TOY_TASK, 5, file, "demo_0", build_result=built)
    replayed, report, _ = replay_file(TOY_TASK, built, path, "demo_0")
    assert report["max_error"] == 0.0
    assert set(replayed) == set(collected)
    for key in collected:
        assert replayed[key].dtype == collected[key].dtype, key
        np.testing.assert_array_equal(replayed[key], collected[key], err_msg=key)


def test_returned_keys_match_former_npz_contract(clean, built):
    arrays, _, _ = replay_file(TOY_TASK, built, clean, "demo_0")
    expected = {
        "qpos", "qvel", "time_s", "ctrl", "phase_id", "phase_name", "initial_qpos",
        "initial_qvel", "initial_integration_state", "seed", "target", "start_q",
    }
    assert set(arrays) == expected
    assert "model_sha256" not in arrays
    assert arrays["phase_name"].dtype.kind == "U"


def test_tampered_states_are_rejected(clean, built):
    with h5py.File(clean, "r+") as file:
        file["data/demo_1/states"][3, 1] += 1e-9
    with pytest.raises(ReplayError) as caught:
        replay_file(TOY_TASK, built, clean, "demo_1")
    assert caught.value.reason == "state_error_exceeds_threshold"
    assert caught.value.step == 3


def test_tampered_final_state_is_rejected(clean, built):
    with h5py.File(clean, "r+") as file:
        file["data/demo_0/final_state"][1] += 1e-6
    with pytest.raises(ReplayError) as caught:
        replay_file(TOY_TASK, built, clean, "demo_0")
    assert caught.value.step == 4


def test_metadata_mismatches_are_rejected(clean, built):
    meta = read_meta(clean)
    demo = read_demo(clean, "demo_0")
    cases = {
        "asset_revisions_mismatch": dataclasses.replace(TOY_TASK, asset_revisions={"toy": "other"}),
        "task_mismatch": dataclasses.replace(TOY_TASK, name="other"),
    }
    for reason, task in cases.items():
        with pytest.raises(ReplayError, match=reason):
            replay_demo(task, built, demo, meta)
    bad_layout = dict(meta, state_layout=[["TIME", 0, 1]])
    with pytest.raises(ReplayError, match="state_layout_mismatch"):
        replay_demo(TOY_TASK, built, demo, bad_layout)
    with pytest.raises(ReplayError, match="mujoco_version_mismatch"):
        replay_demo(TOY_TASK, built, demo, dict(meta, mujoco_version="0.0.0"))
    with pytest.raises(ReplayError, match="state_width_mismatch"):
        replay_demo(TOY_TASK, built, dict(demo, states=demo["states"][:, :-1]), meta)


def test_render_called_once_per_control_step(clean, built):
    frames = []
    replay_file(TOY_TASK, built, clean, "demo_2", render=lambda model, data, t: frames.append((t, float(data.qpos[0]))))
    assert [t for t, _ in frames] == list(range(6))
    demo = read_demo(clean, "demo_2")
    np.testing.assert_array_equal([q for _, q in frames], demo["states"][:, 1])


def test_override_actions_float32_roundtrip(clean, built):
    demo = read_demo(clean, "demo_1")
    meta = read_meta(clean)
    arrays, report = replay_demo(
        TOY_TASK, built, demo, meta, actions=demo["actions"].astype(np.float32)
    )
    assert "max_qpos_error_vs_states" in report
    assert report["max_qpos_error_vs_states"] < 1e-6
    np.testing.assert_array_equal(arrays["ctrl"], demo["actions"].astype(np.float32).astype(np.float64))


def test_verify_dataset_replay_summary(clean, built):
    summary = verify_dataset_replay(TOY_TASK, built, clean)
    assert summary == {
        "episodes": 3, "accepted": 3, "rejected": 0, "pass_rate": 1.0,
        "max_error": 0.0, "rejections": [],
    }
    model = built[0]
    assert mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION) == read_demo(clean, "demo_0")["states"].shape[1]
