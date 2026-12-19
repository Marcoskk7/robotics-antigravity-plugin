"""Tests for ``batch_report.py`` on HDF5 datasets of the toy pendulum task.

Uses real MuJoCo offscreen rendering and real replay (no renderer mocks).
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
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
    replay_demo_frames,
    replay_frames,
)
from collect import collect_dataset
from dataset import list_demos, read_meta, write_json
from evaluate import rollout
from replay import ReplayError, replay_file
from test_flywheel import TOY_TASK

CAMERA = Camera(lookat=(0.0, 0.0, 0.8), distance=1.4, azimuth=90.0, elevation=-10.0)
STUDENT_STEPS = 12


def _swung(arrays) -> bool:
    """Toy 'judge': the pendulum ends at a larger angle than it started."""
    return float(arrays["qpos"][-1][0]) > float(arrays["qpos"][0][0])


def _label(build, path: Path, name: str, **extra):
    arrays, _, demo = replay_file(TOY_TASK, build, path, name)
    ok = _swung(arrays)
    return {
        "demo": name,
        "seed": int(demo["ep_meta"]["seed"]),
        "success": ok,
        "conditions": {"swung": ok, "still": True},
        **extra,
    }


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A tiny closed-loop output folder in the HDF5 layout ``build_batch_report`` reads."""
    out = tmp_path_factory.mktemp("run")
    build = TOY_TASK.build()
    clean = out / "clean.hdf5"
    collect_dataset(TOY_TASK, [0, 1, 2], clean, build_result=build)
    labels = [_label(build, clean, name) for name in list_demos(clean)]
    write_json(out / "clean.labels.json", {"dataset": "clean.hdf5", "episodes": labels})

    failures = out / "failures.hdf5"
    collect_dataset(TOY_TASK, [5], failures, build_result=build)
    failure = {
        **_label(build, failures, "demo_0", failure_type="weak"),
        "success": False,
        "conditions": {"swung": False, "still": True},
    }
    write_json(out / "failures.labels.json", {"dataset": "failures.hdf5", "episodes": [failure]})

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
        torque = 1.0 if dataset == "clean" or seed != 100 else -1.0
        arrays, _ = rollout(
            TOY_TASK, lambda *args: np.array([torque]), seed, STUDENT_STEPS, build_result=build
        )
        return arrays, _swung(arrays)

    return run


def _inputs(out, build, rollout_student):
    return ReportInputs(
        title="toy",
        output_dir=out,
        task=TOY_TASK,
        build_result=build,
        camera=CAMERA,
        rollout_student=rollout_student,
        keyframes=3,
    )


def test_keyframe_indices_cover_first_and_last():
    assert keyframe_indices(12, 4) == [0, 4, 8, 12]
    with pytest.raises(ValueError):
        keyframe_indices(0, 4)


def test_replay_demo_frames_render_real_pixels_that_change_over_time(run_dir):
    out, build = run_dir
    clean = out / "clean.hdf5"
    steps = read_meta(clean)["episodes"][0]["num_samples"]
    frames = replay_demo_frames(
        TOY_TASK, build, clean, "demo_0", [0, steps], CAMERA, width=160, height=120
    )
    assert [f.shape for f in frames] == [(120, 160, 3)] * 2
    assert all(f.dtype == np.uint8 and f.std() > 5 for f in frames)
    # The toy demo is only 4-6 steps long: the swing is small but the pixels change.
    assert not np.array_equal(frames[0], frames[1])
    # Different seeds start at different angles: the first frames differ clearly.
    other = replay_demo_frames(TOY_TASK, build, clean, "demo_2", [0], CAMERA, width=160, height=120)
    assert np.abs(frames[0].astype(int) - other[0].astype(int)).mean() > 0.5
    with pytest.raises(ValueError, match="out of range"):
        replay_demo_frames(TOY_TASK, build, clean, "demo_0", [steps + 1], CAMERA)


def test_replay_demo_frames_reject_tampered_states(run_dir, tmp_path):
    out, build = run_dir
    tampered = tmp_path / "clean.hdf5"
    tampered.write_bytes((out / "clean.hdf5").read_bytes())
    with h5py.File(tampered, "r+") as file:
        file["data/demo_0/states"][2, 1] += 1e-6
    with pytest.raises(ReplayError, match="state_error_exceeds_threshold"):
        replay_demo_frames(TOY_TASK, build, tampered, "demo_0", [0], CAMERA)


def test_replay_frames_reject_diverged_rollout(run_dir):
    _, build = run_dir
    arrays, _ = _toy_student(build)("clean", 17, 101)
    frames = replay_frames(build[0], arrays, TOY_TASK.control_dt, [0, STUDENT_STEPS], CAMERA)
    assert len(frames) == 2
    diverged = {**arrays, "ctrl": np.zeros_like(arrays["ctrl"])}
    with pytest.raises(RuntimeError, match="diverged"):
        replay_frames(build[0], diverged, TOY_TASK.control_dt, [STUDENT_STEPS], CAMERA)
    with pytest.raises(ValueError, match="out of range"):
        replay_frames(build[0], arrays, TOY_TASK.control_dt, [STUDENT_STEPS + 1], CAMERA)


def test_render_episode_row_dimensions(run_dir):
    out, build = run_dir
    row = EpisodeRow("demo", source=(out / "clean.hdf5", "demo_1"))
    image = render_episode_row(TOY_TASK, build, row, CAMERA, keyframes=3)
    assert image.width > 3 * 240 and image.height > 180
    with pytest.raises(ValueError, match="exactly one"):
        render_episode_row(TOY_TASK, build, EpisodeRow("empty"), CAMERA, keyframes=3)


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
    path = build_batch_report(_inputs(out, build, _toy_student(build)))
    text = path.read_text()
    for needle in (
        "expert success rate",
        "replay pass rate",
        "demonstrations admitted",
        "student held-out success, `noisy`",
        "batch_report/mosaic.png",
        "| `swung` | 0 | 1 | 1 |",
        "weak: swung",
        "`failures.hdf5` demo_0, seed 5 (weak)",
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
        build_batch_report(_inputs(out, build, wrong))
