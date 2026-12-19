"""Pipeline stages for the AIRBOT door closed-loop runner."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from closed_loop_common import (
    DATASETS,
    DEFAULT_OUTPUT_DIR,
    FAILURE_COUNT,
    FAILURE_TYPES,
    HELD_OUT_SEEDS_FILE,
    HERE,
    RECIPE_SETTINGS,
    SUBSET_COUNT,
    TRAIN_SEEDS_FILE,
    TRAINING_SEEDS,
    failure_seed_plan,
    load_door_task_module,
    load_held_out_seeds,
    load_train_seeds,
    resolve_asset_xml,
)
from closed_loop_data import (
    assert_no_task_labels,
    build_failures_dataset,
    build_mixed_dataset,
    build_noise30_labels,
    build_subset25_mask,
    collect_clean_dataset,
    label_dataset,
    labels_path,
)
from dataset import write_json
from closed_loop_report import (
    aggregate_evaluation,
    build_dataset_info,
    build_provenance,
    build_results_payload,
    build_student_data_payload,
    render_wilson_table,
)
from closed_loop_student import (
    evaluate_locked_models,
    load_locked_models,
    train_students,
)
from frozen_judge import sha256, verify_frozen


def _prepare_context(asset_xml: Path | None, output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Validate training seeds before work. The held-out seed file is not read
    # until all 12 final student checkpoints have been trained and verified.
    train_seeds_path = HERE / TRAIN_SEEDS_FILE
    train_seeds = load_train_seeds(train_seeds_path)
    resolved_asset_xml = resolve_asset_xml(asset_xml)
    task_module = load_door_task_module()
    if tuple(task_module.FAILURE_TYPES) != FAILURE_TYPES:
        raise ValueError("airbot_door failure types do not match runner constants")
    judge_dir = HERE / "judge"
    judge_hashes_before = verify_frozen(judge_dir)
    scorer, scorer_hashes = task_module.make_scorer(judge_dir)
    judge_hashes_after = verify_frozen(judge_dir)
    if judge_hashes_before != judge_hashes_after or scorer_hashes != judge_hashes_after:
        raise ValueError("frozen judge hashes changed while importing")
    task = task_module.make_task(resolved_asset_xml, judge_dir)
    build_result = task.build()
    return {
        "output_dir": output_dir,
        "train_seeds_path": train_seeds_path,
        "train_seeds": train_seeds,
        "asset_xml": resolved_asset_xml,
        "task_module": task_module,
        "judge_dir": judge_dir,
        "judge_hashes": dict(judge_hashes_after),
        "scorer": scorer,
        "task": task,
        "build_result": build_result,
    }


def _collect_clean_stage(
    ctx: dict[str, Any], timings: dict[str, Any], progress: bool
) -> dict[str, Any]:
    task, build_result = ctx["task"], ctx["build_result"]
    clean_path = ctx["output_dir"] / "clean.hdf5"
    stage_start = time.perf_counter()
    collect_clean_dataset(
        task, ctx["train_seeds"], clean_path, build_result, progress=progress
    )
    timings["collect_clean"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    assert_no_task_labels(clean_path)
    # Exact replay admission and frozen-judge scoring on the replayed arrays.
    clean_meta, clean_labels, clean_replay = label_dataset(
        task, build_result, clean_path, ctx["scorer"], label="clean"
    )
    timings["replay_and_labels_clean"] = time.perf_counter() - stage_start
    return {
        "path": clean_path,
        "meta": clean_meta,
        "replay": clean_replay,
        "labels": clean_labels,
    }


def _build_noise_subset(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    degrade_timings: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    clean_path = clean_stage["path"]
    stage_start = time.perf_counter()
    noise_variant = build_noise30_labels(clean_path)
    degrade_timings["noise30"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    subset_variant = build_subset25_mask(clean_path)
    degrade_timings["subset25"] = time.perf_counter() - stage_start
    return (
        {"path": clean_path, "action_label": "noise30", "variant": noise_variant},
        {"path": clean_path, "filter_key": "subset25", "variant": subset_variant},
    )


def _build_failures_stage(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    failure_plan: Sequence[tuple[int, str]],
    degrade_timings: dict[str, Any],
) -> dict[str, Any]:
    output_dir = ctx["output_dir"]
    stage_start = time.perf_counter()
    failures_path = output_dir / "failures.hdf5"
    failures_meta, failure_labels, failure_replay = build_failures_dataset(
        ctx["task"],
        ctx["task_module"],
        ctx["train_seeds"],
        clean_stage["path"],
        clean_stage["meta"],
        failures_path,
        output_dir,
        ctx["build_result"],
        ctx["scorer"],
        plan=failure_plan,
    )
    degrade_timings["failures"] = time.perf_counter() - stage_start
    return {
        "path": failures_path,
        "meta": failures_meta,
        "labels": failure_labels,
        "replay": failure_replay,
    }


def _build_mixed_stage(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    failures_stage: dict[str, Any],
    degrade_timings: dict[str, Any],
) -> dict[str, Any]:
    stage_start = time.perf_counter()
    assert_no_task_labels(failures_stage["path"])
    mixed_path = ctx["output_dir"] / "mixed_fail.hdf5"
    mixed_meta, mixed_labels = build_mixed_dataset(
        ctx["task"],
        ctx["build_result"],
        clean_stage["path"],
        failures_stage["path"],
        mixed_path,
        ctx["scorer"],
    )
    degrade_timings["mixed_fail"] = time.perf_counter() - stage_start
    return {"path": mixed_path, "meta": mixed_meta, "labels": mixed_labels}


def _scan_label_separation(
    clean_stage: dict[str, Any],
    mixed_stage: dict[str, Any],
    degrade_timings: dict[str, Any],
) -> None:
    stage_start = time.perf_counter()
    # noise30/subset25 live inside clean.hdf5 (action_labels/, mask/).
    for stage in (clean_stage, mixed_stage):
        assert_no_task_labels(stage["path"])
    degrade_timings["label_separation_scan"] = time.perf_counter() - stage_start


def _check_dataset_counts(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    noise_stage: dict[str, Any],
    subset_stage: dict[str, Any],
    failures_stage: dict[str, Any],
    mixed_stage: dict[str, Any],
) -> None:
    episode_counts = {
        "clean": len(clean_stage["meta"]["episodes"]),
        "noise30": int(noise_stage["variant"]["episodes"]),
        "subset25": int(subset_stage["variant"]["episodes"]),
        "failures": len(failures_stage["meta"]["episodes"]),
        "mixed_fail": len(mixed_stage["meta"]["episodes"]),
    }
    expected = {
        "clean": len(ctx["train_seeds"]),
        "noise30": len(ctx["train_seeds"]),
        "subset25": SUBSET_COUNT,
        "failures": FAILURE_COUNT,
        "mixed_fail": len(ctx["train_seeds"]),
    }
    if episode_counts != expected:
        raise ValueError(f"unexpected dataset episode counts: {episode_counts}")


def _mixed_reference_check(mixed_labels: dict[str, Any]) -> dict[str, Any]:
    return {
        "expected_from_d1_reference": {"successes": 140, "failures": 60},
        "actual": {
            "successes": mixed_labels["successes"],
            "failures": mixed_labels["failures"],
        },
        "matches": mixed_labels["successes"] == 140 and mixed_labels["failures"] == 60,
    }


def _build_degradation_stage(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    timings: dict[str, Any],
) -> dict[str, Any]:
    degrade_timings: dict[str, Any] = {}
    noise_stage, subset_stage = _build_noise_subset(ctx, clean_stage, degrade_timings)
    failure_plan = failure_seed_plan(ctx["train_seeds"])
    failures_stage = _build_failures_stage(
        ctx, clean_stage, failure_plan, degrade_timings
    )
    mixed_stage = _build_mixed_stage(ctx, clean_stage, failures_stage, degrade_timings)
    _scan_label_separation(clean_stage, mixed_stage, degrade_timings)
    _check_dataset_counts(
        ctx, clean_stage, noise_stage, subset_stage, failures_stage, mixed_stage
    )
    return {
        "noise": noise_stage,
        "subset": subset_stage,
        "failures": failures_stage,
        "mixed": mixed_stage,
        "failure_plan": failure_plan,
        "mixed_reference_check": _mixed_reference_check(mixed_stage["labels"]),
        "timings": degrade_timings,
    }


def _write_student_data(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    degradation_stage: dict[str, Any],
) -> None:
    payload = build_student_data_payload(
        judge_hashes=ctx["judge_hashes"],
        train_seeds_path=ctx["train_seeds_path"],
        failure_plan=degradation_stage["failure_plan"],
        clean_stage=clean_stage,
        degradation_stage=degradation_stage,
    )
    write_json(ctx["output_dir"] / "student_data.json", payload)


def _train_and_lock_stage(
    ctx: dict[str, Any], timings: dict[str, Any], progress: bool
) -> dict[str, Any]:
    output_dir = ctx["output_dir"]
    stage_start = time.perf_counter()
    training_summary = train_students(
        output_dir,
        ctx["task_module"],
        ctx["train_seeds"],
        task=ctx["task"],
        build_result=ctx["build_result"],
        datasets=DATASETS,
        training_seeds=TRAINING_SEEDS,
        settings=RECIPE_SETTINGS,
        progress=progress,
    )
    timings["training"] = time.perf_counter() - stage_start
    training_summary_path = output_dir / "student_training.json"

    # Lock and verify all 12 final checkpoints before reading held-out seeds.
    locked_models = load_locked_models(training_summary, output_dir)
    for item in locked_models:
        if (
            item["record"]["asset_revisions"] != dict(ctx["task"].asset_revisions)
            or item["checkpoint"]["asset_revisions"] != dict(ctx["task"].asset_revisions)
        ):
            raise ValueError("student checkpoint asset revisions do not match the task")
    return {
        "summary": training_summary,
        "summary_path": training_summary_path,
        "locked_models": locked_models,
    }


def _finalize_evaluation(
    ctx: dict[str, Any],
    evaluation_records: list[dict[str, Any]],
    evaluation_summary: dict[str, Any],
    held_out_seeds_sha: str,
    training_summary_path: Path,
) -> tuple[Path, Path, str, dict[str, Any]]:
    aggregation = aggregate_evaluation(evaluation_records)
    rows = aggregation["rows"]
    all_met = aggregation["all_degraded_gap_at_least_20pp"]
    evaluation_summary["judge_sha256"] = ctx["judge_hashes"]
    evaluation_summary["held_out_seeds_sha256"] = held_out_seeds_sha
    evaluation_summary["training_summary_sha256"] = sha256(training_summary_path)
    evaluation_summary["held_out_rows"] = rows
    evaluation_summary["all_degraded_gap_at_least_20pp"] = all_met
    evaluation_path = ctx["output_dir"] / "student_evaluation.json"
    write_json(evaluation_path, evaluation_summary)
    table_path = ctx["output_dir"] / "wilson_table.md"
    table_markdown = render_wilson_table(rows, all_degraded_gap_at_least_20pp=all_met)
    table_path.write_text(table_markdown, encoding="utf-8")
    return evaluation_path, table_path, table_markdown, aggregation


def _evaluate_stage(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    training_stage: dict[str, Any],
    timings: dict[str, Any],
    progress: bool,
) -> dict[str, Any]:
    held_out_seeds_path = HERE / HELD_OUT_SEEDS_FILE
    held_out_seeds = load_held_out_seeds(
        held_out_seeds_path, train_seeds=ctx["train_seeds"]
    )
    held_out_seeds_sha = sha256(held_out_seeds_path)
    stage_start = time.perf_counter()
    evaluation_records, evaluation_summary = evaluate_locked_models(
        ctx["task"],
        ctx["task_module"],
        ctx["build_result"],
        clean_stage["meta"],
        training_stage["locked_models"],
        held_out_seeds,
        ctx["output_dir"],
        ctx["scorer"],
        progress=progress,
    )
    timings["evaluation"] = time.perf_counter() - stage_start
    evaluation_path, table_path, table_markdown, aggregation = _finalize_evaluation(
        ctx,
        evaluation_records,
        evaluation_summary,
        held_out_seeds_sha,
        training_stage["summary_path"],
    )
    return {
        "records": evaluation_records,
        "summary": evaluation_summary,
        "held_out_seeds_sha": held_out_seeds_sha,
        "aggregation": aggregation,
        "evaluation_path": evaluation_path,
        "table_path": table_path,
        "table_markdown": table_markdown,
    }


def _write_results(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    degradation_stage: dict[str, Any],
    training_stage: dict[str, Any],
    evaluation_stage: dict[str, Any],
    timings: dict[str, Any],
    total_start: float,
) -> dict[str, Any]:
    dataset_info = build_dataset_info(clean_stage, degradation_stage)
    total_seconds = time.perf_counter() - total_start
    provenance = build_provenance(
        judge_dir=ctx["judge_dir"],
        judge_hashes=ctx["judge_hashes"],
        asset_revisions=dict(ctx["task"].asset_revisions),
        train_seeds_path=ctx["train_seeds_path"],
        held_out_seeds_sha=evaluation_stage["held_out_seeds_sha"],
        resolved_asset_xml=ctx["asset_xml"],
        dataset_info=dataset_info,
        timings=timings,
        degradation_timings=degradation_stage["timings"],
        total_seconds=total_seconds,
    )
    results = build_results_payload(
        task_name=ctx["task"].name,
        clean_stage=clean_stage,
        training_stage=training_stage,
        training_summary_path=training_stage["summary_path"],
        evaluation_stage=evaluation_stage,
        evaluation_path=evaluation_stage["evaluation_path"],
        aggregation=evaluation_stage["aggregation"],
        dataset_info=dataset_info,
        provenance=provenance,
        output_dir=ctx["output_dir"],
    )
    write_json(ctx["output_dir"] / "results.json", results)
    return results


def _print_summary(
    results: dict[str, Any],
    table_markdown: str,
    output_dir: Path,
    table_path: Path,
) -> None:
    print("\nP0-2 numbers:")
    print(
        json.dumps(
            {
                "expert_success_rate": results["expert_success_rate"],
                "demonstration_count": results["demonstration_count"],
                "replay_pass_rate": results["replay_pass_rate"],
                "student_held_out_success_rate": results[
                    "student_held_out_success_rate"
                ],
            },
            indent=2,
        )
    )
    print()
    print(table_markdown, flush=True)
    print(f"results: {output_dir / 'results.json'}")
    print(f"wilson_table: {table_path}")


EXPORT_FORMATS = ("lerobot", "robomimic_obs")


def _export_stage(
    ctx: dict[str, Any],
    clean_stage: dict[str, Any],
    formats: Sequence[str],
    timings: dict[str, Any],
) -> dict[str, str]:
    """Optional exports of clean.hdf5 (off by default; never changes the numbers)."""
    unknown = sorted(set(formats) - set(EXPORT_FORMATS))
    if unknown:
        raise ValueError(f"unknown export formats: {unknown}; choose from {EXPORT_FORMATS}")
    exports_dir = ctx["output_dir"] / "exports"
    written: dict[str, str] = {}
    labels = labels_path(clean_stage["path"])
    for name in formats:
        stage_start = time.perf_counter()
        if name == "lerobot":
            from lerobot_export import export_lerobot

            target = exports_dir / "clean_lerobot"
            export_lerobot(
                clean_stage["path"], ctx["task"], target, build_result=ctx["build_result"],
                labels_path=labels, robot_type="airbot_play_g2",
            )
        else:
            from robomimic_obs_export import export_robomimic_obs

            target = exports_dir / "clean_robomimic_obs.hdf5"
            export_robomimic_obs(
                clean_stage["path"], ctx["task"], target, build_result=ctx["build_result"]
            )
        timings[f"export_{name}"] = time.perf_counter() - stage_start
        written[name] = str(target)
    return written


def run_pipeline(
    asset_xml: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    progress: bool = True,
    exports: Sequence[str] = (),
) -> dict[str, Any]:
    total_start = time.perf_counter()
    ctx = _prepare_context(asset_xml, output_dir)
    timings: dict[str, Any] = {}
    clean_stage = _collect_clean_stage(ctx, timings, progress)
    degradation_stage = _build_degradation_stage(ctx, clean_stage, timings)
    _write_student_data(ctx, clean_stage, degradation_stage)
    training_stage = _train_and_lock_stage(ctx, timings, progress)
    evaluation_stage = _evaluate_stage(
        ctx, clean_stage, training_stage, timings, progress
    )
    results = _write_results(
        ctx,
        clean_stage,
        degradation_stage,
        training_stage,
        evaluation_stage,
        timings,
        total_start,
    )
    if exports:
        results["exports"] = _export_stage(ctx, clean_stage, exports, timings)
        write_json(ctx["output_dir"] / "results.json", results)
    _print_summary(
        results,
        evaluation_stage["table_markdown"],
        ctx["output_dir"],
        evaluation_stage["table_path"],
    )
    return results
