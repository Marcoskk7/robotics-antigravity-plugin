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
from replay import ReplayError, control_ratio, control_substeps, replay_demo, replay_file, verify_dataset_replay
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


def test_control_substeps_valid_and_invalid_ratios(built):
    assert control_ratio(TOY_TASK, built[0]) == 2
    assert control_substeps(0.02, 0.01) == 2
    assert control_substeps(0.03, 0.01) == 3
    assert control_substeps(0.06, 0.002) == 30
    assert control_substeps(1.0 / 30.0, 1.0 / 300.0) == 10
    assert control_substeps(np.float64(0.02), np.float64(0.01)) == 2
    assert control_substeps(np.int64(1), np.float32(0.5)) == 2
    # Just inside the relative tolerance boundary:
    assert control_substeps(0.02 * (1.0 + 9e-10), 0.002) == 10

    for bad_control_dt, bad_physics_dt in (
        (0.025, 0.01),              # non-integer 2.5 (would round to 2)
        (0.004, 0.01),              # < 0.5x timestep (would round to 0)
        (0.015, 0.01),              # 1.5
        (5e-13, 2e-13),             # small-scale non-integer 2.5 (scale-invariant check)
        (0.02 * (1.0 + 2e-9), 0.002),  # just outside relative tolerance
        (1e308, 1e-10),             # ratio overflow to inf (must raise ValueError, not OverflowError)
        (10**400, 0.01),            # int-to-float overflow (must raise ValueError, not OverflowError)
        (0.0, 0.01),
        (-0.02, 0.01),
        (0.02, 0.0),
        (0.02, -0.01),
        (float("nan"), 0.01),
        (0.02, float("nan")),
        (float("inf"), 0.01),
        (0.02, float("inf")),
        (True, 0.01),
        (0.02, True),
        (np.bool_(True), 0.01),
        (None, 0.01),
        (0.02, None),
    ):
        with pytest.raises(ValueError):
            control_substeps(bad_control_dt, bad_physics_dt)


def test_non_integer_control_dt_rejected_in_collect_replay_evaluate_and_batch_report(tmp_path, built):
    import json
    from batch_report import Camera, replay_frames
    from evaluate import rollout
    from robomimic_obs_export import export_robomimic_obs

    bad_task = dataclasses.replace(TOY_TASK, control_dt=0.025)
    out = tmp_path / "bad.hdf5"
    with pytest.raises(ValueError, match="integer multiple"):
        collect_dataset(bad_task, [0], out, build_result=built)
    assert not out.exists()

    # Fail fast before task.initialize in rollout.
    initialized = False

    def fail_if_initialized(*args):
        nonlocal initialized
        initialized = True
        return TOY_TASK.initialize(*args)

    with pytest.raises(ValueError, match="integer multiple"):
        rollout(
            dataclasses.replace(bad_task, initialize=fail_if_initialized),
            lambda *_: np.zeros(1),
            seed=0,
            steps=2,
            build_result=built,
        )
    assert not initialized

    # Legacy HDF5 whose metadata records a non-integer ratio (e.g. 0.025 / 0.01).
    clean_path = tmp_path / "clean.hdf5"
    collect_dataset(TOY_TASK, [0], clean_path, build_result=built)
    meta = dict(read_meta(clean_path), control_dt_s=0.025)
    demo = read_demo(clean_path, "demo_0")
    with pytest.raises(ReplayError, match="non_integer_control_ratio"):
        replay_demo(bad_task, built, demo, meta)

    # verify_dataset_replay catches ReplayError cleanly (does not raise unhandled ValueError).
    legacy_path = tmp_path / "legacy_bad_ratio.hdf5"
    legacy_path.write_bytes(clean_path.read_bytes())
    with h5py.File(legacy_path, "r+") as file:
        stored = json.loads(file["data"].attrs["foundry_meta"])
        stored["control_dt_s"] = 0.025
        file["data"].attrs["foundry_meta"] = json.dumps(stored)
    summary = verify_dataset_replay(bad_task, built, legacy_path)
    assert summary["pass_rate"] == 0.0
    assert summary["rejected"] == 1
    assert summary["rejections"][0]["reason"].startswith("non_integer_control_ratio")

    # Exporter rejects legacy non-integer ratio and leaves no partial output file.
    exported = tmp_path / "exported_obs.hdf5"
    with pytest.raises(ReplayError, match="non_integer_control_ratio"):
        export_robomimic_obs(legacy_path, bad_task, exported, build_result=built, cameras=())
    assert not exported.exists()

    arrays, _, _ = replay_file(TOY_TASK, built, clean_path, "demo_0")
    with pytest.raises(ValueError, match="integer multiple"):
        replay_frames(
            built[0],
            arrays,
            0.025,
            [0, 1],
            Camera(lookat=(0.0, 0.0, 1.0), distance=1.5, azimuth=90.0, elevation=0.0),
        )


def test_rational_timestep_and_boundary_tolerance_roundtrip(tmp_path):
    """Rational timesteps (1/30 vs 1/300) and boundary-tolerance dt replay cleanly."""
    from test_flywheel import TOY_XML

    def make_built(timestep: float):
        spec = mujoco.MjSpec.from_string(TOY_XML)
        spec.option.timestep = timestep
        return spec.compile(), None, {"model_xml": spec.to_xml()}

    def init_offset(model, robot, properties, seed):
        data, scene = TOY_TASK.initialize(model, robot, properties, seed)
        data.time = 12.5
        mujoco.mj_forward(model, data)
        scene["steps"] = 120
        return data, scene

    # 1. Rational 30 Hz control / 300 Hz physics with non-zero initial_time
    rat_task = dataclasses.replace(TOY_TASK, control_dt=1.0 / 30.0, initialize=init_offset)
    rat_built = make_built(1.0 / 300.0)
    rat_path = tmp_path / "rational.hdf5"
    collect_dataset(rat_task, [0], rat_path, build_result=rat_built)
    assert verify_dataset_replay(rat_task, rat_built, rat_path)["pass_rate"] == 1.0

    # 2. Config right at the control_substeps tolerance boundary must not false-fail replay_demo
    bnd_task = dataclasses.replace(
        TOY_TASK, control_dt=np.float64(0.02 * (1.0 + 9.999e-10)), initialize=init_offset
    )
    bnd_built = make_built(0.002)
    bnd_path = tmp_path / "boundary.hdf5"
    collect_dataset(bnd_task, [0], bnd_path, build_result=bnd_built)
    assert verify_dataset_replay(bnd_task, bnd_built, bnd_path)["pass_rate"] == 1.0


def test_replay_detects_simulation_time_drift_and_nonfinite_initial_time(clean, built):
    def drift_time(model, data, step):
        if step == 1:
            data.time += 0.005

    demo = read_demo(clean, "demo_0")
    meta = read_meta(clean)
    # Caught during strict replay and also during overridden-action replay.
    with pytest.raises(ReplayError, match="simulation_time_drift"):
        replay_demo(TOY_TASK, built, demo, meta, render=drift_time)
    with pytest.raises(ReplayError, match="simulation_time_drift"):
        replay_demo(
            TOY_TASK,
            built,
            demo,
            meta,
            render=drift_time,
            actions=demo["actions"].astype(np.float32),
        )

    # Tampered non-finite TIME in states[0] fails at step 0 before stepping.
    for bad_t in (float("nan"), float("inf")):
        bad_states = demo["states"].copy()
        bad_states[0, 0] = bad_t
        bad_demo = dict(demo, states=bad_states)
        with pytest.raises(ReplayError, match="simulation_time_drift") as caught:
            replay_demo(TOY_TASK, built, bad_demo, meta)
        assert caught.value.step == 0
        with pytest.raises(ReplayError, match="simulation_time_drift") as caught_ovr:
            replay_demo(
                TOY_TASK,
                built,
                bad_demo,
                meta,
                actions=demo["actions"].astype(np.float32),
            )
        assert caught_ovr.value.step == 0

    # Clock stagnation at huge initial_time (2**50 + 0.01 rounds back to 2**50) must be caught.
    stagnant_states = demo["states"].copy()
    stagnant_states[:, 0] = float(2**50)
    stagnant_final = demo["final_state"].copy()
    stagnant_final[0] = float(2**50)
    stagnant_demo = dict(demo, states=stagnant_states, final_state=stagnant_final)
    with pytest.raises(ReplayError, match="simulation_time_drift"):
        replay_demo(TOY_TASK, built, stagnant_demo, meta)
    with pytest.raises(ReplayError, match="simulation_time_drift"):
        replay_demo(
            TOY_TASK,
            built,
            stagnant_demo,
            meta,
            actions=demo["actions"].astype(np.float32),
        )

    # Boolean timing metadata (True == 1.0) must be rejected even when task/model dt is 1.0,
    # overflowing metadata integers (10**400) and non-numeric task.control_dt must raise ReplayError.
    from test_flywheel import TOY_XML

    one_spec = mujoco.MjSpec.from_string(TOY_XML)
    one_spec.option.timestep = 1.0
    one_built = (one_spec.compile(), None, {"model_xml": one_spec.to_xml()})
    one_task = dataclasses.replace(TOY_TASK, control_dt=1.0)
    one_meta = dict(meta, physics_dt_s=1.0, control_dt_s=1.0)
    with pytest.raises(ReplayError, match="timestep_mismatch"):
        replay_demo(one_task, one_built, demo, dict(one_meta, control_dt_s=True))
    with pytest.raises(ReplayError, match="timestep_mismatch"):
        replay_demo(one_task, one_built, demo, dict(one_meta, physics_dt_s=True))
    with pytest.raises(ReplayError, match="timestep_mismatch"):
        replay_demo(TOY_TASK, built, demo, dict(meta, control_dt_s=10**400))
    with pytest.raises(ReplayError, match="timestep_mismatch"):
        replay_demo(TOY_TASK, built, demo, dict(meta, physics_dt_s=10**400))
    with pytest.raises(ReplayError, match="non_integer_control_ratio"):
        replay_demo(dataclasses.replace(TOY_TASK, control_dt=None), built, demo, meta)
