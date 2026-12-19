"""Clean collection, replay admission, labels and degradation datasets (HDF5)."""

from __future__ import annotations

import dataclasses
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import closed_loop_common as common
from collect import collect_dataset
from dataset import assert_no_task_labels as _scan_labels
from dataset import copy_demos, list_demos, read_meta, write_json
from degrade import mix_failed_dataset, write_noise_labels, write_subset_mask
from replay import ReplayError, replay_file
from task import Task

BuildResult = tuple[Any, Any, dict[str, Any]]


def labels_path(path: Path) -> Path:
    """``clean.hdf5`` -> ``clean.labels.json`` (judge labels sidecar)."""
    path = Path(path)
    return path.with_name(path.stem + ".labels.json")


def bind_failure_expert(task: Task, task_module: Any, failure_type: str) -> Task:
    """Return a new Task whose expert applies ``transform(..., failure_type)``."""
    if failure_type not in common.FAILURE_TYPES:
        raise ValueError(f"unknown failure type: {failure_type}")
    original_expert = task.expert
    transform_fn = task_module.transform

    def expert(model, data, robot, properties, scene):
        return original_expert(
            model,
            data,
            robot,
            properties,
            scene,
            transform_fn=lambda schedule: transform_fn(schedule, failure_type),
        )

    return dataclasses.replace(task, expert=expert)


def _check_episode_scene(arrays: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    if "door_anchor_pose" not in arrays or "scene" not in entry or "door_anchor_pose" not in entry["scene"]:
        raise ValueError(f"episode is missing door_anchor_pose/scene anchor: seed={entry.get('seed')}")
    if not np.array_equal(
        np.asarray(arrays["door_anchor_pose"], dtype=np.float64),
        np.asarray(entry["scene"]["door_anchor_pose"], dtype=np.float64),
    ):
        raise ValueError(f"episode door_anchor_pose does not match recorded scene: seed={entry.get('seed')}")
    if "handle_initial_xyz_m" not in arrays:
        raise ValueError(f"episode is missing handle_initial_xyz_m: seed={entry.get('seed')}")
    if not np.array_equal(
        np.asarray(arrays["handle_initial_xyz_m"], dtype=np.float64),
        np.asarray(entry["scene"]["handle_initial_xyz_m"], dtype=np.float64),
    ):
        raise ValueError(f"episode handle_initial_xyz_m does not match recorded scene: seed={entry.get('seed')}")
    for key in ("initial_arm_qpos", "pull_target_rad"):
        if key not in arrays or key not in entry["scene"]:
            raise ValueError(f"episode is missing {key}/scene field: seed={entry.get('seed')}")
        if not np.array_equal(
            np.asarray(arrays[key], dtype=np.float64),
            np.asarray(entry["scene"][key], dtype=np.float64),
        ):
            raise ValueError(f"episode {key} does not match recorded scene: seed={entry.get('seed')}")


def _verdict_label(
    entry: Mapping[str, Any], verdict: Mapping[str, Any]
) -> dict[str, Any]:
    if not {"success", "conditions", "values"} <= set(verdict):
        raise ValueError(f"unexpected judge verdict keys: {sorted(verdict)}")
    success = verdict["success"]
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError(f"judge success must be boolean: seed={entry.get('seed')}")
    label = {
        "demo": entry["demo"],
        "seed": int(entry["seed"]),
        "success": bool(success),
        "conditions": dict(verdict["conditions"]),
        "values": dict(verdict["values"]),
    }
    if entry.get("failure_type") is not None:
        label["failure_type"] = entry["failure_type"]
    return label


def replay_and_score(
    task: Task,
    build_result: BuildResult,
    path: Path,
    meta: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
    *,
    label: str = "dataset",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay every demo exactly and score the replayed arrays with the frozen judge.

    Any replay rejection raises. Returns ``(labels, replay_summary)``.
    """
    entries = list(meta["episodes"])
    if not entries:
        raise ValueError(f"{label}: no episodes to replay")
    labels, max_error = [], 0.0
    for entry in entries:
        try:
            arrays, report, _ = replay_file(task, build_result, path, entry["demo"], meta)
        except ReplayError as exc:
            raise RuntimeError(f"{label}: replay rejected seed={entry['seed']}: {exc}") from exc
        error = report["max_error"]
        if not math.isfinite(float(error)):
            raise RuntimeError(f"{label}: replay accepted without finite max_error: seed={entry['seed']}")
        max_error = max(max_error, float(error))
        _check_episode_scene(arrays, entry)
        labels.append(_verdict_label(entry, scorer(arrays, meta["geometry_names"], entry["scene"])))
    summary = {
        "episodes": len(entries),
        "accepted": len(entries),
        "rejected": 0,
        "pass_rate": 1.0,
        "max_error": max_error,
    }
    return labels, summary


def _label_summary(path: Path, labels: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    successes = sum(1 for label in labels if label["success"])
    return {
        "episodes": len(labels),
        "successes": successes,
        "failures": len(labels) - successes,
        "success_rate": successes / len(labels),
        "labels_path": str(labels_path(path)),
    }


def write_labels(path: Path, labels: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    write_json(labels_path(path), {"dataset": Path(path).name, "episodes": list(labels)})
    return _label_summary(path, labels)


def label_dataset(
    task: Task,
    build_result: BuildResult,
    path: Path,
    scorer: Callable[..., Mapping[str, Any]],
    *,
    label: str = "dataset",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Replay-admit + score ``path``; write its labels sidecar.

    Returns ``(meta, label_summary, replay_summary)``.
    """
    meta = read_meta(path)
    labels, replay_summary = replay_and_score(task, build_result, path, meta, scorer, label=label)
    return meta, write_labels(path, labels), replay_summary


def assert_no_task_labels(path: Path) -> None:
    _scan_labels(path, common.FORBIDDEN_LABEL_KEYS)


def collect_clean_dataset(
    task: Task,
    train_seeds: Sequence[int],
    clean_path: Path,
    build_result: BuildResult,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    collect_dataset(task, train_seeds, clean_path, build_result=build_result, progress=progress)
    meta = read_meta(clean_path)
    seeds = [int(entry["seed"]) for entry in meta["episodes"]]
    if seeds != [int(seed) for seed in train_seeds]:
        raise ValueError("clean demo seeds do not match train_seeds order")
    return meta


def _validate_failure_plan(
    plan: Sequence[tuple[int, str]], train_seeds: Sequence[int]
) -> list[tuple[int, str]]:
    plan = list(plan)
    if not plan:
        raise ValueError("failure plan must not be empty")
    plan_seeds = [int(seed) for seed, _ in plan]
    train_set = {int(seed) for seed in train_seeds}
    if len(set(plan_seeds)) != len(plan_seeds) or not set(plan_seeds) <= train_set:
        raise ValueError("failure plan seeds must be unique seeds from train_seeds")
    for _, kind in plan:
        if kind not in common.FAILURE_TYPES:
            raise ValueError(f"unknown failure type in plan: {kind}")
    return plan


def _collect_failure_candidates(
    task: Task,
    task_module: Any,
    plan: Sequence[tuple[int, str]],
    clean_meta: Mapping[str, Any],
    candidate_root: Path,
    build_result: BuildResult,
    scorer: Callable[..., Mapping[str, Any]],
) -> dict[int, tuple[Path, dict[str, Any]]]:
    """Collect, replay-admit and score candidates; returns ``seed -> (file, label)``."""
    candidates: dict[int, tuple[Path, dict[str, Any]]] = {}
    for kind in dict.fromkeys(kind for _, kind in plan):
        kind_seeds = [seed for seed, item_kind in plan if item_kind == kind]
        kind_path = candidate_root / f"{kind}.hdf5"
        collect_dataset(
            bind_failure_expert(task, task_module, kind), kind_seeds, kind_path,
            build_result=build_result, ep_extra={"failure_type": kind},
        )
        kind_meta = read_meta(kind_path)
        if [int(entry["seed"]) for entry in kind_meta["episodes"]] != kind_seeds:
            raise ValueError(f"failure candidates for {kind} do not match the planned seeds")
        if kind_meta["asset_revisions"] != clean_meta["asset_revisions"]:
            raise ValueError(f"failure candidates for {kind} used different asset revisions")
        labels, _ = replay_and_score(task, build_result, kind_path, kind_meta, scorer, label=kind)
        for label in labels:
            if label["seed"] in candidates:
                raise ValueError(f"duplicate failure candidate seed: {label['seed']}")
            candidates[label["seed"]] = (kind_path, label)
    return candidates


def _admit_failure_candidates(
    plan: Sequence[tuple[int, str]],
    candidates: Mapping[int, tuple[Path, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    admitted = []
    for seed, kind in plan:
        if seed not in candidates:
            raise RuntimeError(f"missing failure candidate for seed {seed}")
        label = dict(candidates[seed][1])
        if label.get("failure_type") != kind:
            raise ValueError(f"failure type mismatch for seed {seed}")
        if label["success"]:
            raise ValueError(
                f"predetermined failure candidate was judged successful; refusing to mix: "
                f"seed={seed}, failure_type={kind}"
            )
        admitted.append(label)
    return admitted


def _failures_variant(plan: Sequence[tuple[int, str]]) -> dict[str, Any]:
    return {
        "kind": "failures",
        "selection_seed": common.MIX_SEED,
        "mix_seed": common.MIX_SEED,
        "failure_types": list(common.FAILURE_TYPES),
        "failure_seeds": [int(seed) for seed, _ in plan],
        "failure_type_counts": dict(Counter(kind for _, kind in plan)),
        "definition": (
            "fixed failure seeds and types from the training seed permutation; "
            "real simulated failures only"
        ),
        "source_files": {"clean": "clean.hdf5"},
    }


def build_failures_dataset(
    task: Task,
    task_module: Any,
    train_seeds: Sequence[int],
    clean_path: Path,
    clean_meta: Mapping[str, Any],
    failures_path: Path,
    output_dir: Path,
    build_result: BuildResult,
    scorer: Callable[..., Mapping[str, Any]],
    *,
    plan: Sequence[tuple[int, str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = _validate_failure_plan(
        plan if plan is not None else common.failure_seed_plan(train_seeds), train_seeds
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix="failure_candidates_") as temp:
        candidates = _collect_failure_candidates(
            task, task_module, plan, clean_meta, Path(temp), build_result, scorer
        )
        # Validate every candidate before writing failures_path.
        _admit_failure_candidates(plan, candidates)
        copy_demos(
            failures_path,
            [(candidates[seed][0], candidates[seed][1]["demo"]) for seed, _ in plan],
            template=clean_path,
            variants={"failures": _failures_variant(plan)},
        )
    failures_meta, label_summary, replay_summary = label_dataset(
        task, build_result, failures_path, scorer, label="failures"
    )
    if label_summary["successes"]:
        raise ValueError("failures dataset contains judged successes after copying")
    return failures_meta, label_summary, replay_summary


def build_mixed_dataset(
    task: Task,
    build_result: BuildResult,
    clean_path: Path,
    failures_path: Path,
    mixed_path: Path,
    scorer: Callable[..., Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mix_failed_dataset(clean_path, failures_path, mixed_path)
    mixed_meta, label_summary, _ = label_dataset(
        task, build_result, mixed_path, scorer, label="mixed_fail"
    )
    return mixed_meta, label_summary


def dataset_file_info(
    path: Path,
    meta: Mapping[str, Any],
    *,
    filter_key: str | None = None,
    action_label: str | None = None,
) -> dict[str, Any]:
    episodes = len(list_demos(path, filter_key)) if filter_key is not None else len(meta["episodes"])
    info: dict[str, Any] = {"file": Path(path).name, "episodes": episodes}
    if filter_key is not None:
        info["filter_key"] = filter_key
    if action_label is not None:
        info["action_label"] = action_label
    return info


def build_noise30_labels(clean_path: Path) -> dict[str, Any]:
    return write_noise_labels(
        clean_path,
        fraction=common.NOISE_FRACTION,
        rng_tag=common.NOISE_RNG_TAG,
        variant="noise30",
    )


def build_subset25_mask(clean_path: Path) -> dict[str, Any]:
    return write_subset_mask(
        clean_path,
        count=common.SUBSET_COUNT,
        selection_seed=common.SUBSET_SELECTION_SEED,
        variant="subset25",
    )
