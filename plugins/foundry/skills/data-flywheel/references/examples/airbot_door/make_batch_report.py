"""One-page batch report for a finished AIRBOT door closed-loop run.

Reads ``results.json`` / ``student_evaluation.json`` / ``clean.hdf5`` /
``failures.hdf5`` and their ``*.labels.json`` sidecars written by
``run_closed_loop.py`` and writes ``batch_report.md`` plus
``batch_report/*.png`` (keyframe mosaic, failure examples) into the same
folder. See ``data-flywheel/scripts/batch_report.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import closed_loop_common as common
from batch_report import Camera, ReportInputs, build_batch_report
from closed_loop_student import load_locked_models, make_student_policy
from dataset import read_meta
from evaluate import rollout

CAMERA = Camera(lookat=(0.38, 0.0, 0.22), distance=1.25, azimuth=40.0, elevation=-30.0)


def make_student_rollout(task, task_module, build_result, scorer, output_dir: Path):
    model = build_result[0]
    clean_meta = read_meta(output_dir / "clean.hdf5")
    summary = json.loads((output_dir / "student_training.json").read_text())
    locked = {
        (item["record"]["dataset"], int(item["record"]["training_seed"])): item
        for item in load_locked_models(summary, output_dir)
    }
    arm_q, arm_ctrl, grip_ctrl = task_module.indices(clean_meta)
    names = [model.geom(i).name for i in range(model.ngeom)]

    def run(dataset: str, training_seed: int, seed: int):
        item = locked[(dataset, training_seed)]
        policy = make_student_policy(
            item["policy"],
            item["checkpoint"],
            task_module,
            arm_q,
            arm_ctrl,
            grip_ctrl,
            int(model.nu),
            model.actuator_ctrlrange.copy(),
        )
        arrays, scene = rollout(task, policy, seed, common.STEPS, build_result=build_result)
        return arrays, bool(scorer(arrays, names, scene)["success"])

    return run


def make_report(output_dir: Path, asset_xml: Path | None = None) -> Path:
    output_dir = Path(output_dir)
    task_module = common.load_door_task_module()
    judge_dir = common.HERE / "judge"
    scorer, _ = task_module.make_scorer(judge_dir)
    task = task_module.make_task(common.resolve_asset_xml(asset_xml), judge_dir)
    build_result = task.build()
    inputs = ReportInputs(
        title="AIRBOT door",
        output_dir=output_dir,
        task=task,
        build_result=build_result,
        camera=CAMERA,
        rollout_student=make_student_rollout(task, task_module, build_result, scorer, output_dir),
    )
    return build_batch_report(inputs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=common.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--asset-xml", type=Path, default=None)
    args = parser.parse_args(argv)
    print(make_report(args.output_dir, args.asset_xml))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
