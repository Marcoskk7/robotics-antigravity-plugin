"""Tests for ``batch_report.py`` with real MuJoCo offscreen rendering (no renderer mocks)."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from batch_report import (
    Camera,
    EpisodeRow,
    ReportInputs,
    build_batch_report,
    collapse_taxonomy,
    failure_key,
    failure_taxonomy,
    headline_numbers,
    keyframe_indices,
    rate_with_ci,
    render_episode_row,
    replay_frames,
)
from collect import collect_dataset
from dataset import read_episode, read_manifest, write_json
from episode import model_hash
from evaluate import rollout
from task import ExpertStep, Task

TOY_XML = """
<mujoco>
  <option timestep="0.01"/>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <light pos="0 -1 2" dir="0 0.5 -1"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="arm" pos="0 0 0.6">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom name="arm_geom" type="capsule" size="0.04 0.2" pos="0 0 -0.2" rgba="0.9 0.2 0.1 1"/>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="hinge" gear="1" ctrlrange="-2 2"/></actuator>
</mujoco>
"""
CAMERA = Camera(lookat=(0.0, 0.0, 0.4), distance=1.4, azimuth=90.0, elevation=-10.0)
STEPS = 12


def _build():
    model = mujoco.MjModel.from_xml_string(TOY_XML)
    return model, None, {}, model_hash(model)


def _initialize(model, robot, properties, seed):
    data = mujoco.MjData(model)
    data.qpos[0] = np.random.default_rng(seed).uniform(-0.2, 0.2)
    mujoco.mj_forward(model, data)
    return data, {"start_q": float(data.qpos[0])}


def _expert(model, data, robot, properties, scene):
    for _ in range(STEPS):
        yield ExpertStep(name="swing", ctrl=np.array([2.0]))


def _state(model, data, robot):
    return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy()}


TASK = Task(
    name="toy",
    control_dt=0.05,
    build=_build,
    initialize=_initialize,
    expert=_expert,
    state=_state,
)


def _swung(arrays) -> bool:
    return abs(float(arrays["qpos"][-1][0])) > 0.5


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A tiny closed-loop output folder in the layout ``build_batch_report`` reads."""
    out = tmp_path_factory.mktemp("run")
    build = TASK.build()
    manifest = collect_dataset(TASK, [0, 1, 2], out / "clean", build_result=build)
    labels = []
    for entry in manifest["episodes"]:
        arrays = read_episode(out / "clean", entry)
        ok = _swung(arrays)
        labels.append(
            {"seed": entry["seed"], "success": ok, "conditions": {"swung": ok, "still": True}}
        )
    write_json(out / "clean" / "labels.json", {"episodes": labels})
    collect_dataset(TASK, [5], out / "failures", build_result=build)
    write_json(
        out / "failures" / "labels.json",
        {
            "episodes": [
                {
                    "seed": 5,
                    "success": False,
                    "failure_type": "weak",
                    "conditions": {"swung": False, "still": True},
                }
            ]
        },
    )
    episodes = {
        "clean": [(100, True), (101, True)],
        "noisy": [(100, False), (101, True)],
    }
    write_json(
        out / "student_evaluation.json",
        {
            "models": [
                {
                    "dataset": name,
                    "training_seed": 17,
                    "episodes": [
                        {"seed": s, "success": ok, "conditions": {"swung": ok, "still": True}}
                        for s, ok in eps
                    ],
                }
                for name, eps in episodes.items()
            ]
        },
    )
    write_json(
        out / "results.json",
        {
            "demonstration_count": 3,
            "all_degraded_gap_at_least_20pp": True,
            "datasets": {
                "clean": {
                    "labels": {"episodes": 3, "successes": sum(x["success"] for x in labels)},
                    "replay": {"episodes": 3, "accepted": 3, "max_error": 0.0},
                }
            },
            "held_out_rows": [
                {"dataset": "clean", "successes": 2, "trials": 2},
                {"dataset": "noisy", "successes": 1, "trials": 2},
            ],
        },
    )
    return out, build


def _toy_student(build):
    def run(dataset, training_seed, seed):
        torque = 2.0 if dataset == "clean" or seed != 100 else 0.0
        arrays, _ = rollout(TASK, lambda *args: np.array([torque]), seed, STEPS, build_result=build)
        return arrays, _swung(arrays)

    return run


def test_keyframe_indices_cover_first_and_last():
    assert keyframe_indices(12, 4) == [0, 4, 8, 12]
    with pytest.raises(ValueError):
        keyframe_indices(0, 4)


def test_replay_frames_render_real_pixels_that_change_over_time(run_dir):
    out, (model, *_) = run_dir
    entry = read_manifest(out / "clean")["episodes"][0]
    arrays = read_episode(out / "clean", entry)
    frames = replay_frames(
        model, arrays, TASK.control_dt, [0, STEPS], CAMERA, width=160, height=120
    )
    assert [f.shape for f in frames] == [(120, 160, 3)] * 2
    assert all(f.dtype == np.uint8 and f.std() > 5 for f in frames)
    assert np.abs(frames[0].astype(int) - frames[1].astype(int)).mean() > 0.5


def test_replay_frames_reject_diverged_trajectory(run_dir):
    out, (model, *_) = run_dir
    entry = read_manifest(out / "clean")["episodes"][0]
    arrays = dict(read_episode(out / "clean", entry))
    arrays["ctrl"] = np.zeros_like(arrays["ctrl"])
    with pytest.raises(RuntimeError, match="diverged"):
        replay_frames(model, arrays, TASK.control_dt, [STEPS], CAMERA)
    with pytest.raises(ValueError, match="out of range"):
        replay_frames(model, arrays, TASK.control_dt, [STEPS + 1], CAMERA)


def test_render_episode_row_dimensions(run_dir):
    out, (model, *_) = run_dir
    entry = read_manifest(out / "clean")["episodes"][1]
    row = EpisodeRow("demo", read_episode(out / "clean", entry))
    image = render_episode_row(model, row, TASK.control_dt, CAMERA, keyframes=3)
    assert image.width > 3 * 240 and image.height > 180


def test_rate_with_ci_and_failure_taxonomy():
    cell = rate_with_ci(3, 4)
    assert cell["rate"] == 0.75 and 0 < cell["wilson95"][0] < 0.75 < cell["wilson95"][1] <= 1
    assert failure_key({"a": True, "b": False, "c": False}) == "b, c"
    rows = failure_taxonomy(
        [
            {"category": "x", "group": "g1", "seed": 1},
            {"category": "y", "group": "g2", "seed": 2},
            {"category": "y", "group": "g1", "seed": 3},
        ],
        ["g1", "g2"],
    )
    assert [r["category"] for r in rows] == ["y", "x"]
    assert rows[0]["counts"] == {"g1": 1, "g2": 1} and rows[0]["example"]["seed"] == 2
    collapsed = collapse_taxonomy(rows, ["g1", "g2"], keep=1)
    assert [r["category"] for r in collapsed] == ["y", "other (1 categories)"]
    assert collapsed[1]["counts"] == {"g1": 1, "g2": 0} and collapsed[1]["example"] is None
    assert collapse_taxonomy(rows, ["g1", "g2"], keep=5) == rows


def test_headline_numbers(run_dir):
    out, _ = run_dir
    headline = headline_numbers(out)
    assert headline["demonstrations"] == 3
    assert headline["replay"]["rate"] == 1.0
    assert headline["student"]["noisy"]["successes"] == 1


def test_build_batch_report_end_to_end(run_dir):
    out, build = run_dir
    path = build_batch_report(
        ReportInputs(
            title="toy",
            output_dir=out,
            model=build[0],
            control_dt=TASK.control_dt,
            camera=CAMERA,
            rollout_student=_toy_student(build),
            keyframes=3,
        )
    )
    text = path.read_text()
    for needle in (
        "expert success rate",
        "replay pass rate",
        "demonstrations admitted",
        "student held-out success, `noisy`",
        "batch_report/mosaic.png",
        "| `swung` | 0 | 1 | 1 |",
        "weak: swung",
    ):
        assert needle in text, needle
    mosaic = Image.open(out / "batch_report" / "mosaic.png")
    # 2 expert demos + 1 student success + 1 student failure.
    assert mosaic.height > 4 * 180
    for name in ("student_swung.png", "injected_weak_swung.png"):
        assert (out / "batch_report" / name).is_file()


def test_build_batch_report_rejects_mismatched_student_verdict(run_dir):
    out, build = run_dir

    def wrong(dataset, training_seed, seed):
        arrays, ok = _toy_student(build)(dataset, training_seed, seed)
        return arrays, not ok

    with pytest.raises(RuntimeError, match="differs"):
        build_batch_report(
            ReportInputs(
                title="toy",
                output_dir=out,
                model=build[0],
                control_dt=TASK.control_dt,
                camera=CAMERA,
                rollout_student=wrong,
                keyframes=3,
            )
        )
