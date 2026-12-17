"""Clean collection, replay admission, labels and degradation datasets."""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

import closed_loop_common as common
from collect import collect_dataset, replay_dataset_episode
from dataset import copy_episode, read_episode, sha256, write_json
from degrade import mix_failed_dataset, write_noise_dataset, write_subset_dataset
from task import Task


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


def verify_replay(
    model: Any,
    folder: Path,
    manifest: Mapping[str, Any],
    control_dt: float,
    *,
    label: str = "dataset",
) -> dict[str, Any]:
    entries = list(manifest["episodes"])
    if not entries:
        raise ValueError(f"{label}: no episodes to replay")
    accepted = 0
    max_error = 0.0
    for entry in entries:
        result = replay_dataset_episode(model, Path(folder), entry, control_dt)
        if not result.get("accepted"):
            raise RuntimeError(f"{label}: replay rejected seed={entry['seed']}: {result}")
        error = result.get("max_error")
        if error is None or not math.isfinite(float(error)):
            raise RuntimeError(
                f"{label}: replay accepted without finite max_error for seed "
                f"{entry['seed']}: {result}"
            )
        max_error = max(max_error, float(error))
        accepted += 1
    return {
        "episodes": len(entries),
        "accepted": accepted,
        "rejected": len(entries) - accepted,
        "pass_rate": accepted / len(entries),
        "max_error": max_error,
    }


def _check_episode_scene(arrays: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    if "door_anchor_pose" not in arrays or "scene" not in entry or "door_anchor_pose" not in entry["scene"]:
        raise ValueError(f"episode is missing door_anchor_pose/scene anchor: seed={entry.get('seed')}")
    if not np.array_equal(
        np.asarray(arrays["door_anchor_pose"], dtype=np.float64),
        np.asarray(entry["scene"]["door_anchor_pose"], dtype=np.float64),
    ):
        raise ValueError(f"episode door_anchor_pose does not match manifest scene: seed={entry.get('seed')}")
    if "handle_initial_xyz_m" not in arrays:
        raise ValueError(f"episode is missing handle_initial_xyz_m: seed={entry.get('seed')}")
    if not np.array_equal(
        np.asarray(arrays["handle_initial_xyz_m"], dtype=np.float64),
        np.asarray(entry["scene"]["handle_initial_xyz_m"], dtype=np.float64),
    ):
        raise ValueError(f"episode handle_initial_xyz_m does not match manifest scene: seed={entry.get('seed')}")
    for key in ("initial_arm_qpos", "pull_target_rad"):
        if key not in arrays or key not in entry["scene"]:
            raise ValueError(f"episode is missing {key}/scene field: seed={entry.get('seed')}")
        if not np.array_equal(
            np.asarray(arrays[key], dtype=np.float64),
            np.asarray(entry["scene"][key], dtype=np.float64),
        ):
            raise ValueError(f"episode {key} does not match manifest scene: seed={entry.get('seed')}")


def score_episode(
    folder: Path,
    entry: Mapping[str, Any],
    manifest: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    arrays = read_episode(folder, entry)
    _check_episode_scene(arrays, entry)
    verdict = scorer(arrays, manifest["geometry_names"], entry["scene"])
    if not {"success", "conditions", "values"} <= set(verdict):
        raise ValueError(f"unexpected judge verdict keys: {sorted(verdict)}")
    success = verdict["success"]
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError(f"judge success must be boolean: seed={entry.get('seed')}")
    label = {
        "seed": int(entry["seed"]),
        "npz": entry["npz"],
        "npz_sha256": entry["npz_sha256"],
        "success": bool(success),
        "conditions": dict(verdict["conditions"]),
        "values": dict(verdict["values"]),
    }
    if entry.get("failure_type") is not None:
        label["failure_type"] = entry["failure_type"]
    return label


def write_dataset_labels(
    folder: Path,
    manifest: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
    judge_hashes: Mapping[str, str],
) -> dict[str, Any]:
    entries = list(manifest["episodes"])
    if not entries:
        raise ValueError(f"{folder}: no episodes to label")
    labels = [score_episode(folder, entry, manifest, scorer) for entry in entries]
    labels_path = Path(folder) / "labels.json"
    write_json(labels_path, {"judge_sha256": dict(judge_hashes), "episodes": labels})
    successes = sum(1 for label in labels if label["success"])
    return {
        "episodes": len(labels),
        "successes": successes,
        "failures": len(labels) - successes,
        "success_rate": successes / len(labels),
        "labels_path": str(labels_path),
        "labels_sha256": sha256(labels_path),
    }


def assert_no_task_labels(folder: Path, manifest: Mapping[str, Any]) -> None:
    folder = Path(folder)
    forbidden = tuple(name.casefold() for name in common.FORBIDDEN_LABEL_KEYS)
    for entry in manifest["episodes"]:
        npz_path = folder / entry["npz"]
        with np.load(npz_path, allow_pickle=False) as archive:
            keys = list(archive.files)
        for key in keys:
            if any(token in key.casefold() for token in forbidden):
                raise ValueError(f"task label leaked into episode arrays: {npz_path}:{key}")
        facts_path = folder / entry["facts"]
        facts = json.loads(facts_path.read_text())
        if not isinstance(facts, dict):
            raise ValueError(f"facts must be a JSON object: {facts_path}")
        for key in facts:
            if any(token in key.casefold() for token in forbidden):
                raise ValueError(f"task label leaked into episode facts: {facts_path}:{key}")


def collect_clean_dataset(
    task: Task,
    train_seeds: Sequence[int],
    clean_dir: Path,
    build_result: tuple[Any, Any, dict[str, Any], str],
    *,
    progress: bool = True,
) -> dict[str, Any]:
    manifest = collect_dataset(
        task, train_seeds, clean_dir, build_result=build_result, progress=progress
    )
    seeds = [int(entry["seed"]) for entry in manifest["episodes"]]
    if seeds != [int(seed) for seed in train_seeds]:
        raise ValueError("clean manifest episode seeds do not match train_seeds order")
    return manifest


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
    clean_manifest: Mapping[str, Any],
    candidate_root: Path,
    build_result: tuple[Any, Any, dict[str, Any], str],
) -> dict[int, tuple[str, Path, Mapping[str, Any]]]:
    candidates: dict[int, tuple[str, Path, Mapping[str, Any]]] = {}
    kind_order = list(dict.fromkeys(kind for _, kind in plan))
    for kind in kind_order:
        kind_seeds = [seed for seed, item_kind in plan if item_kind == kind]
        kind_task = bind_failure_expert(task, task_module, kind)
        kind_dir = candidate_root / kind
        kind_manifest = collect_dataset(
            kind_task, kind_seeds, kind_dir, build_result=build_result, progress=False
        )
        if [int(entry["seed"]) for entry in kind_manifest["episodes"]] != kind_seeds:
            raise ValueError(f"failure candidates for {kind} do not match the planned seeds")
        if kind_manifest["model_sha256"] != clean_manifest["model_sha256"]:
            raise ValueError(f"failure candidates for {kind} used a different model hash")
        for entry in kind_manifest["episodes"]:
            seed = int(entry["seed"])
            if seed in candidates:
                raise ValueError(f"duplicate failure candidate seed: {seed}")
            candidates[seed] = (kind, kind_dir, entry)
    return candidates


def _admit_failure_candidate(
    seed: int,
    kind: str,
    candidates: Mapping[int, tuple[str, Path, Mapping[str, Any]]],
    clean_manifest: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if seed not in candidates:
        raise RuntimeError(f"missing failure candidate for seed {seed}")
    candidate_kind, candidate_dir, candidate_entry = candidates[seed]
    if candidate_kind != kind:
        raise ValueError(f"failure type mismatch for seed {seed}")
    entry = dict(candidate_entry, failure_type=kind)
    label = score_episode(candidate_dir, entry, clean_manifest, scorer)
    if label["success"]:
        raise ValueError(
            f"predetermined failure candidate was judged successful; refusing to mix: "
            f"seed={seed}, failure_type={kind}"
        )
    meta_path = candidate_dir / f"episode_{seed:06d}.json"
    meta = json.loads(meta_path.read_text())
    meta["failure_type"] = kind
    return label, meta


def _admit_failure_candidates(
    plan: Sequence[tuple[int, str]],
    candidates: Mapping[int, tuple[str, Path, Mapping[str, Any]]],
    clean_manifest: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    failed_labels: list[dict[str, Any]] = []
    failure_metas: dict[int, dict[str, Any]] = {}
    for seed, kind in plan:
        label, meta = _admit_failure_candidate(seed, kind, candidates, clean_manifest, scorer)
        failed_labels.append(label)
        failure_metas[seed] = meta
    return failed_labels, failure_metas


def _copy_failure_episodes(
    plan: Sequence[tuple[int, str]],
    candidates: Mapping[int, tuple[str, Path, Mapping[str, Any]]],
    failure_metas: Mapping[int, dict[str, Any]],
    failures_dir: Path,
) -> list[dict[str, Any]]:
    failed_entries = []
    for seed, kind in plan:
        _, candidate_dir, candidate_entry = candidates[seed]
        copy_episode(candidate_dir, failures_dir, candidate_entry)
        write_json(failures_dir / f"episode_{seed:06d}.json", failure_metas[seed])
        failed_entries.append(dict(candidate_entry, failure_type=kind))
    return failed_entries


def _failures_manifest(
    clean_manifest: Mapping[str, Any],
    clean_manifest_hash: str,
    plan: Sequence[tuple[int, str]],
    failed_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    common_fields = {
        k: v for k, v in clean_manifest.items() if k not in ("episodes", "total_seconds")
    }
    return dict(
        common_fields,
        episodes=list(failed_entries),
        selection_seed=common.MIX_SEED,
        mix_seed=common.MIX_SEED,
        failure_types=list(common.FAILURE_TYPES),
        failure_seeds=[int(seed) for seed, _ in plan],
        failure_type_counts=dict(Counter(kind for _, kind in plan)),
        definition=(
            "fixed failure seeds and types from the training seed permutation; "
            "real simulated failures only"
        ),
        source_clean_manifest_sha256=clean_manifest_hash,
    )


def _failure_label_summary(
    failures_dir: Path, failed_labels: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    successes = sum(1 for label in failed_labels if label["success"])
    return {
        "episodes": len(failed_labels),
        "successes": successes,
        "failures": len(failed_labels) - successes,
        "success_rate": successes / len(failed_labels),
        "labels_path": str(failures_dir / "labels.json"),
        "labels_sha256": sha256(failures_dir / "labels.json"),
    }


def build_failures_dataset(
    task: Task,
    task_module: Any,
    train_seeds: Sequence[int],
    clean_dir: Path,
    clean_manifest: Mapping[str, Any],
    failures_dir: Path,
    output_dir: Path,
    build_result: tuple[Any, Any, dict[str, Any], str],
    scorer: Callable[..., Mapping[str, Any]],
    judge_hashes: Mapping[str, str],
    *,
    plan: Sequence[tuple[int, str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = _validate_failure_plan(
        plan if plan is not None else common.failure_seed_plan(train_seeds), train_seeds
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    failures_dir = Path(failures_dir)
    clean_manifest_hash = sha256(Path(clean_dir) / "manifest.json")

    with tempfile.TemporaryDirectory(dir=output_dir, prefix="failure_candidates_") as temp:
        candidates = _collect_failure_candidates(
            task, task_module, plan, clean_manifest, Path(temp), build_result
        )
        # Validate every candidate before copying any file into failures_dir.
        failed_labels, failure_metas = _admit_failure_candidates(
            plan, candidates, clean_manifest, scorer
        )
        failures_dir.mkdir(parents=True, exist_ok=True)
        failed_entries = _copy_failure_episodes(
            plan, candidates, failure_metas, failures_dir
        )

    failures_manifest = _failures_manifest(
        clean_manifest, clean_manifest_hash, plan, failed_entries
    )
    write_json(failures_dir / "manifest.json", failures_manifest)
    write_json(
        failures_dir / "labels.json",
        {"judge_sha256": dict(judge_hashes), "episodes": failed_labels},
    )
    replay_summary = verify_replay(
        build_result[0], failures_dir, failures_manifest, task.control_dt, label="failures"
    )
    label_summary = _failure_label_summary(failures_dir, failed_labels)
    return failures_manifest, label_summary, replay_summary


def build_mixed_dataset(
    clean_dir: Path,
    failures_dir: Path,
    mixed_dir: Path,
    scorer: Callable[..., Mapping[str, Any]],
    judge_hashes: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    mixed_manifest = mix_failed_dataset(clean_dir, failures_dir, mixed_dir)
    label_summary = write_dataset_labels(mixed_dir, mixed_manifest, scorer, judge_hashes)
    return mixed_manifest, label_summary


def dataset_manifest_info(folder: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "episodes": len(manifest["episodes"]),
        "manifest_sha256": sha256(Path(folder) / "manifest.json"),
    }


def build_noise30_dataset(clean_dir: Path, noise30_dir: Path) -> dict[str, Any]:
    return write_noise_dataset(
        clean_dir,
        noise30_dir,
        fraction=common.NOISE_FRACTION,
        rng_tag=common.NOISE_RNG_TAG,
    )


def build_subset25_dataset(clean_dir: Path, subset25_dir: Path) -> dict[str, Any]:
    return write_subset_dataset(
        clean_dir,
        subset25_dir,
        count=common.SUBSET_COUNT,
        selection_seed=common.SUBSET_SELECTION_SEED,
        variant="subset25",
    )
