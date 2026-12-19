"""Aggregation, Wilson table rendering, source hashes and result payloads."""

from __future__ import annotations

import platform
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
import torch

import closed_loop_common as common
from closed_loop_data import dataset_file_info
from frozen_judge import sha256
from evaluate import wilson


def _validate_dataset_models(
    models: Sequence[Mapping[str, Any]],
    name: str,
    expected_seeds: Sequence[int],
    trials_per_model: int,
) -> list[list[Mapping[str, Any]]]:
    if len(models) != len(expected_seeds):
        raise ValueError(f"{name}: expected {len(expected_seeds)} models, got {len(models)}")
    if [int(record["training_seed"]) for record in models] != list(expected_seeds):
        raise ValueError(f"{name}: training seeds/order do not match {list(expected_seeds)}")
    episode_lists = [list(record["episodes"]) for record in models]
    first_seeds = None
    for record, episodes in zip(models, episode_lists):
        if len(episodes) != trials_per_model:
            raise ValueError(
                f"{name} seed {record['training_seed']}: expected {trials_per_model} "
                f"trials, got {len(episodes)}"
            )
        seeds = [int(episode["seed"]) for episode in episodes]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{name} seed {record['training_seed']}: duplicate seeds")
        if first_seeds is None:
            first_seeds = seeds
        elif seeds != first_seeds:
            raise ValueError(
                f"{name} seed {record['training_seed']}: held-out seed list differs"
            )
    return episode_lists


def _validate_condition_keys(
    episodes: Sequence[Mapping[str, Any]], name: str
) -> list[str]:
    if not episodes:
        raise ValueError(f"{name}: no episodes")
    condition_names = list(episodes[0]["conditions"])
    for episode in episodes:
        if list(episode["conditions"]) != condition_names:
            raise ValueError(f"{name}: inconsistent condition keys")
    return condition_names


def _seed_successes(
    models: Sequence[Mapping[str, Any]],
    episode_lists: Sequence[Sequence[Mapping[str, Any]]],
    name: str,
) -> list[int]:
    seed_successes = []
    for record, episode_list in zip(models, episode_lists):
        seed_success = sum(1 for episode in episode_list if bool(episode["success"]))
        if "successes" in record and int(record["successes"]) != seed_success:
            raise ValueError(f"{name}: recorded successes count mismatch")
        seed_successes.append(seed_success)
    return seed_successes


def _dataset_row(
    name: str,
    models: Sequence[Mapping[str, Any]],
    episode_lists: Sequence[Sequence[Mapping[str, Any]]],
    trials_per_model: int,
) -> dict[str, Any]:
    episodes = [episode for episode_list in episode_lists for episode in episode_list]
    condition_names = _validate_condition_keys(episodes, name)
    seed_successes = _seed_successes(models, episode_lists, name)
    trials = len(episodes)
    successes = sum(seed_successes)
    seed_rates = [success / trials_per_model for success in seed_successes]
    condition_counts = {
        condition: sum(1 for episode in episodes if not bool(episode["conditions"][condition]))
        for condition in condition_names
    }
    combinations = Counter(
        ", ".join(
            condition for condition, ok in episode["conditions"].items() if not bool(ok)
        )
        for episode in episodes
        if not bool(episode["success"])
    )
    return {
        "dataset": name,
        "trials": trials,
        "successes": successes,
        "seed_successes": seed_successes,
        "seed_success_rates": seed_rates,
        "success_rate_mean": float(np.mean(seed_rates)),
        "wilson95": wilson(successes, trials),
        "failed_condition_counts": condition_counts,
        "failure_combinations": dict(combinations),
        "evaluation_wall_seconds": sum(
            float(record.get("wall_seconds", 0.0)) for record in models
        ),
    }


def aggregate_evaluation(
    model_results: Sequence[Mapping[str, Any]],
    *,
    datasets: Sequence[str] = common.DATASETS,
    training_seeds: Sequence[int] = common.TRAINING_SEEDS,
    trials_per_model: int = common.HELD_OUT_SEED_COUNT,
) -> dict[str, Any]:
    expected_seeds = [int(seed) for seed in training_seeds]
    rows = []
    for name in datasets:
        models = [record for record in model_results if record["dataset"] == name]
        episode_lists = _validate_dataset_models(
            models, name, expected_seeds, trials_per_model
        )
        rows.append(_dataset_row(name, models, episode_lists, trials_per_model))
    clean_row = next((row for row in rows if row["dataset"] == "clean"), None)
    if clean_row is None:
        raise ValueError("clean dataset row is required for the degradation gap")
    clean_mean = clean_row["success_rate_mean"]
    for row in rows:
        gap_pp = 100.0 * (clean_mean - row["success_rate_mean"])
        row["clean_minus_dataset_pp"] = gap_pp
        row["gap_at_least_20pp"] = gap_pp >= 20.0 - 1e-10
    all_met = all(row["gap_at_least_20pp"] for row in rows if row["dataset"] != "clean")
    return {"rows": rows, "all_degraded_gap_at_least_20pp": bool(all_met)}


def _wilson_header_lines(seeds: Sequence[int]) -> list[str]:
    return [
        "# AIRBOT door held-out closed-loop results",
        "",
        "Wilson 95% intervals use the combined trials per group via "
        "`evaluate.wilson(successes, trials)`; "
        "`clean_minus_dataset_pp = 100 * (clean_mean - dataset_mean)`.",
        "",
        "| dataset | trials | successes | "
        + " | ".join(f"seed_{seed}" for seed in seeds)
        + " | success_rate_mean | wilson95_ci | clean_minus_dataset_pp | gap_at_least_20pp |",
        "|---|---:|---:|" + "---:|" * len(seeds) + "---:|---|---:|---:|",
    ]


def _wilson_row_line(row: Mapping[str, Any]) -> str:
    seed_cells = " | ".join(
        f"{100.0 * float(rate):.2f}%" for rate in row["seed_success_rates"]
    )
    low, high = row["wilson95"]
    gap_cell = "—" if row["dataset"] == "clean" else f"{row['clean_minus_dataset_pp']:.2f}"
    gap_flag = (
        "—"
        if row["dataset"] == "clean"
        else ("yes" if row["gap_at_least_20pp"] else "no")
    )
    return (
        f"| `{row['dataset']}` | {row['trials']} | {row['successes']} | "
        f"{seed_cells} | {100.0 * row['success_rate_mean']:.2f}% | "
        f"[{100.0 * low:.2f}%, {100.0 * high:.2f}%] | {gap_cell} | {gap_flag} |"
    )


def _condition_table_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    condition_names = list(rows[0]["failed_condition_counts"]) if rows else []
    lines = ["| dataset | " + " | ".join(f"`{name}`" for name in condition_names) + " |"]
    lines.append("|---|" + "---:|" * len(condition_names))
    for row in rows:
        counts = row["failed_condition_counts"]
        lines.append(
            f"| `{row['dataset']}` | "
            + " | ".join(f"{counts[name]}/{row['trials']}" for name in condition_names)
            + " |"
        )
    return lines


def _failure_combo_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = []
    for row in rows:
        combinations = sorted(
            row["failure_combinations"].items(), key=lambda item: (-item[1], item[0])
        )[:3]
        text = (
            "; ".join(f"`{key}`={value}" for key, value in combinations)
            if combinations
            else "none"
        )
        lines.append(f"- `{row['dataset']}`: {text}")
    return lines


def render_wilson_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    all_degraded_gap_at_least_20pp: bool,
    training_seeds: Sequence[int] = common.TRAINING_SEEDS,
) -> str:
    seeds = [int(seed) for seed in training_seeds]
    lines = _wilson_header_lines(seeds)
    for row in rows:
        lines.append(_wilson_row_line(row))
    lines += [
        "",
        f"All degraded groups reach >= 20 pp gap: "
        f"**{'yes' if all_degraded_gap_at_least_20pp else 'no'}**.",
        "",
        "## Failed condition counts per group (conditions are not mutually exclusive)",
        "",
    ]
    lines += _condition_table_lines(rows)
    lines += ["", "Most common failure combinations:", ""]
    lines += _failure_combo_lines(rows)
    return "\n".join(lines) + "\n"


def source_hashes() -> dict[str, str]:
    paths = [
        common.HERE / "run_closed_loop.py",
        common.HERE / "closed_loop_common.py",
        common.HERE / "closed_loop_data.py",
        common.HERE / "closed_loop_student.py",
        common.HERE / "closed_loop_report.py",
        common.HERE / "closed_loop_pipeline.py",
        common.HERE / "task.py",
        common.HERE / "judge" / "judge.py",
        common.HERE / "judge" / "FROZEN.sha256",
        common.SCRIPTS_DIR / "collect.py",
        common.SCRIPTS_DIR / "degrade.py",
        common.SCRIPTS_DIR / "dataset.py",
        common.SCRIPTS_DIR / "replay.py",
        common.SCRIPTS_DIR / "evaluate.py",
        common.SCRIPTS_DIR / "frozen_judge.py",
        common.SCRIPTS_DIR / "train_student.py",
        common.SCRIPTS_DIR / "task.py",
        common.SKILLS_DIR / "asset-intake" / "scripts" / "robosuite_assets.py",
        common.SKILLS_DIR / "airbot-play-g2" / "scripts" / "airbot_robot.py",
        common.SKILLS_DIR / "airbot-play-g2" / "scripts" / "airbot_mjcf.py",
    ]
    hashes = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            key = str(path.resolve().relative_to(common.SKILLS_DIR.resolve()))
        except ValueError:
            key = str(path)
        hashes[key] = sha256(path)
    return hashes


def build_student_data_payload(
    *,
    judge_hashes: Mapping[str, str],
    train_seeds_path: Path,
    failure_plan: Sequence[tuple[int, str]],
    clean_stage: Mapping[str, Any],
    degradation_stage: Mapping[str, Any],
) -> dict[str, Any]:
    noise, subset = degradation_stage["noise"], degradation_stage["subset"]
    failures, mixed = degradation_stage["failures"], degradation_stage["mixed"]
    return {
        "judge_sha256": dict(judge_hashes),
        "mix_seed": common.MIX_SEED,
        "train_seeds_sha256": sha256(train_seeds_path),
        "failure_plan": [
            {"seed": int(seed), "failure_type": kind} for seed, kind in failure_plan
        ],
        "failure_type_counts": dict(Counter(kind for _, kind in failure_plan)),
        "replay": {
            "clean": clean_stage["replay"],
            "failures": failures["replay"],
        },
        "clean_labels": clean_stage["labels"],
        "failure_labels": failures["labels"],
        "mixed_fail_labels": mixed["labels"],
        "mixed_reference_check": degradation_stage["mixed_reference_check"],
        "datasets": _dataset_files(clean_stage, degradation_stage),
    }


def _dataset_files(
    clean_stage: Mapping[str, Any], degradation_stage: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    noise, subset = degradation_stage["noise"], degradation_stage["subset"]
    failures, mixed = degradation_stage["failures"], degradation_stage["mixed"]
    clean_meta = clean_stage["meta"]
    return {
        "clean": dataset_file_info(clean_stage["path"], clean_meta),
        "noise30": dataset_file_info(
            noise["path"], clean_meta, action_label=noise["action_label"]
        ),
        "subset25": dataset_file_info(
            subset["path"], clean_meta, filter_key=subset["filter_key"]
        ),
        "failures": dataset_file_info(failures["path"], failures["meta"]),
        "mixed_fail": dataset_file_info(mixed["path"], mixed["meta"]),
    }


def build_dataset_info(
    clean_stage: Mapping[str, Any],
    degradation_stage: Mapping[str, Any],
) -> dict[str, Any]:
    failures, mixed = degradation_stage["failures"], degradation_stage["mixed"]
    files = _dataset_files(clean_stage, degradation_stage)
    return {
        "clean": {
            **files["clean"],
            "labels": clean_stage["labels"],
            "replay": clean_stage["replay"],
        },
        "noise30": files["noise30"],
        "subset25": {
            **files["subset25"],
            "selection_seed": common.SUBSET_SELECTION_SEED,
        },
        "failures": {
            **files["failures"],
            "labels": failures["labels"],
            "replay": failures["replay"],
            "failure_type_counts": failures["meta"]["variants"]["failures"]["failure_type_counts"],
        },
        "mixed_fail": {
            **files["mixed_fail"],
            "labels": mixed["labels"],
            "failure_fraction": mixed["meta"]["variants"]["mixed_fail"]["failure_fraction"],
            "mixed_reference_check": degradation_stage["mixed_reference_check"],
        },
    }


def _arena_xml() -> Path:
    return common.load_door_task_module().resolve_arena_xml()


def build_provenance(
    *,
    judge_dir: Path,
    judge_hashes: Mapping[str, str],
    asset_revisions: Mapping[str, str],
    train_seeds_path: Path,
    held_out_seeds_sha: str,
    resolved_asset_xml: Path,
    dataset_info: Mapping[str, Any],
    timings: Mapping[str, Any],
    degradation_timings: Mapping[str, Any],
    total_seconds: float,
) -> dict[str, Any]:
    return {
        "judge_sha256": dict(judge_hashes),
        "judge_frozen_sha256": sha256(judge_dir / "FROZEN.sha256"),
        "asset_revisions": dict(asset_revisions),
        "train_seeds_sha256": sha256(train_seeds_path),
        "held_out_seeds_sha256": held_out_seeds_sha,
        "door_xml": str(resolved_asset_xml),
        "door_xml_sha256": sha256(resolved_asset_xml),
        "arena_xml": str(_arena_xml()),
        "arena_xml_sha256": sha256(_arena_xml()),
        "robosuite_revision": common.ROBOSUITE_REVISION,
        "dataset_files": {
            name: {k: v for k, v in info.items() if k in ("file", "filter_key", "action_label")}
            for name, info in dataset_info.items()
        },
        "source_sha256": source_hashes(),
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "mujoco": str(mujoco.__version__),
            "platform": platform.platform(),
        },
        "durations_seconds": {
            **timings,
            "degradation": degradation_timings,
            "total": total_seconds,
        },
    }


def _training_results_payload(
    training_stage: Mapping[str, Any], training_summary_path: Path
) -> dict[str, Any]:
    training_summary = training_stage["summary"]
    return {
        "settings": dict(common.RECIPE_SETTINGS),
        "training_seeds": list(common.TRAINING_SEEDS),
        "summary_path": str(training_summary_path),
        "summary_sha256": sha256(training_summary_path),
        "models": [
            {
                key: record[key]
                for key in (
                    "dataset",
                    "training_seed",
                    "episodes",
                    "transitions",
                    "weights",
                    "weights_sha256",
                    "asset_revisions",
                    "dataset_source",
                    "normalized_train_mse",
                    "wall_seconds",
                )
            }
            for record in training_summary["models"]
        ],
    }


def _evaluation_results_payload(
    evaluation_stage: Mapping[str, Any],
    evaluation_path: Path,
) -> dict[str, Any]:
    return {
        "summary_path": str(evaluation_path),
        "summary_sha256": sha256(evaluation_path),
        "held_out_trials_per_model": common.HELD_OUT_SEED_COUNT,
        "model_count": len(evaluation_stage["records"]),
        "held_out_seeds_sha256": evaluation_stage["held_out_seeds_sha"],
        "wall_seconds": evaluation_stage["summary"]["wall_seconds"],
    }


def build_results_payload(
    *,
    task_name: str,
    clean_stage: Mapping[str, Any],
    training_stage: Mapping[str, Any],
    training_summary_path: Path,
    evaluation_stage: Mapping[str, Any],
    evaluation_path: Path,
    aggregation: Mapping[str, Any],
    dataset_info: Mapping[str, Any],
    provenance: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    rows = aggregation["rows"]
    return {
        "schema": "foundry.airbot_door.closed_loop.v1",
        "task": task_name,
        "expert_success_rate": clean_stage["labels"]["success_rate"],
        "expert_successes": clean_stage["labels"]["successes"],
        "demonstration_count": len(clean_stage["meta"]["episodes"]),
        "replay_pass_rate": clean_stage["replay"]["pass_rate"],
        "student_held_out_success_rate": {
            row["dataset"]: row["success_rate_mean"] for row in rows
        },
        "all_degraded_gap_at_least_20pp": aggregation[
            "all_degraded_gap_at_least_20pp"
        ],
        "held_out_rows": rows,
        "datasets": dataset_info,
        "training": _training_results_payload(training_stage, training_summary_path),
        "evaluation": _evaluation_results_payload(evaluation_stage, evaluation_path),
        "wilson_table_path": str(evaluation_stage["table_path"]),
        "student_data_path": str(output_dir / "student_data.json"),
        "student_data_sha256": sha256(output_dir / "student_data.json"),
        "provenance": provenance,
    }
