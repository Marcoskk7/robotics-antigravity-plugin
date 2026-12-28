"""Student training, checkpoint locking, evaluation and aggregation."""

from __future__ import annotations

import platform
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from diversity_ablation_common import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_RNG_SEED,
    SCHEMA_EVALUATION,
    SCHEMA_TRAINING,
    common,
)
from closed_loop_student import (
    configure_torch_determinism,
    load_student_dataset,
    make_student_policy,
)
from dataset import read_meta, write_json
from evaluate import rollout, wilson
from frozen_judge import sha256
from train_student import build_student, normalize, save_checkpoint, train


def paired_bootstrap_diff(
    arm_successes: Sequence[float] | np.ndarray,
    baseline_successes: Sequence[float] | np.ndarray,
    *,
    rng_seed: int = BOOTSTRAP_RNG_SEED,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    arm = np.asarray(arm_successes, dtype=np.float64)
    base = np.asarray(baseline_successes, dtype=np.float64)
    if arm.ndim != 1 or base.ndim != 1 or arm.size == 0 or arm.shape != base.shape:
        raise ValueError("paired bootstrap requires two non-empty 1-D arrays of equal length")
    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not np.isin(arm, (0.0, 1.0)).all() or not np.isin(base, (0.0, 1.0)).all():
        raise ValueError("paired bootstrap outcomes must be binary 0/1")
    diffs = arm - base
    rng = np.random.default_rng(int(rng_seed))
    indices = rng.integers(0, diffs.size, size=(int(n_bootstrap), diffs.size))
    means = diffs[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(low), float(high)],
        "n_pairs": int(diffs.size),
        "n_bootstrap": int(n_bootstrap),
        "rng_seed": int(rng_seed),
        "method": (
            "paired bootstrap over (training_seed, held_out_seed) cells of "
            "arm - baseline binary success differences"
        ),
    }


def train_arm_students(
    arm: str,
    arm_path: Path,
    can_task: Any,
    base_task: Any,
    build_result: Any,
    train_seeds: Sequence[int],
    training_seeds: Sequence[int],
    settings: Mapping[str, Any],
    output_dir: Path,
    *,
    smoke: bool,
    progress: bool = True,
) -> list[dict[str, Any]]:
    observations, actions, meta = load_student_dataset(
        Path(arm_path),
        can_task,
        task=base_task,
        build_result=build_result,
        expected_episodes=len(train_seeds),
        train_seeds=[int(seed) for seed in train_seeds],
    )
    x, obs_mean, obs_std = normalize(observations, settings["obs_std_floor"])
    y, act_mean, act_std = normalize(actions)
    stats = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
    }
    source = {"file": Path(arm_path).name, "arm": arm, "kind": "diversity_ablation"}
    student_folder = Path(output_dir) / "students" / arm
    records: list[dict[str, Any]] = []
    for seed in training_seeds:
        start = time.perf_counter()
        model, metrics = train("bc", x, y, stats, dict(settings), int(seed))
        checkpoint_path = save_checkpoint(
            model,
            stats,
            dict(settings),
            student_folder,
            int(seed),
            dataset=arm,
            asset_revisions=dict(base_task.asset_revisions),
            dataset_source=dict(source),
            dataset_demos=list(meta["selected_demos"]),
            smoke=bool(smoke),
        )
        record = {
            "arm": arm,
            "dataset": arm,
            "training_seed": int(seed),
            "episodes": len(meta["selected_demos"]),
            "transitions": int(len(x)),
            "settings": dict(settings),
            "asset_revisions": dict(base_task.asset_revisions),
            "dataset_source": dict(source),
            "dataset_demos": list(meta["selected_demos"]),
            "weights": str(checkpoint_path.relative_to(Path(output_dir))),
            "weights_sha256": sha256(checkpoint_path),
            "normalized_train_mse": float(metrics["normalized_train_mse"]),
            "normalized_train_mse_by_action": [
                float(value) for value in metrics["normalized_train_mse_by_action"]
            ],
            "wall_seconds": float(time.perf_counter() - start),
            "smoke": bool(smoke),
        }
        write_json(student_folder / f"seed_{int(seed)}.json", record)
        records.append(record)
        if progress:
            print(
                f"trained {arm} seed {seed}: "
                f"mse={record['normalized_train_mse']:.6f} in {record['wall_seconds']:.2f}s",
                flush=True,
            )
    return records


def train_students_all(
    output_dir: Path,
    arms: Sequence[str],
    arm_paths: Mapping[str, Path],
    can_task: Any,
    base_task: Any,
    build_result: Any,
    train_seeds: Sequence[int],
    training_seeds: Sequence[int],
    settings: Mapping[str, Any],
    *,
    smoke: bool,
    progress: bool = True,
) -> dict[str, Any]:
    configure_torch_determinism()
    begin = time.perf_counter()
    models: list[dict[str, Any]] = []
    for arm in arms:
        models.extend(
            train_arm_students(
                arm,
                Path(arm_paths[arm]),
                can_task,
                base_task,
                build_result,
                train_seeds,
                training_seeds,
                settings,
                Path(output_dir),
                smoke=smoke,
                progress=progress,
            )
        )
    summary = {
        "schema": SCHEMA_TRAINING,
        "smoke": bool(smoke),
        "arms": list(arms),
        "training_seeds": [int(seed) for seed in training_seeds],
        "settings": dict(settings),
        "models": models,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "wall_seconds": float(time.perf_counter() - begin),
    }
    write_json(Path(output_dir) / "student_training.json", summary)
    return summary


def lock_student_checkpoints(
    summary: Mapping[str, Any],
    output_dir: Path,
    arms: Sequence[str],
    training_seeds: Sequence[int],
    settings: Mapping[str, Any],
    asset_revisions: Mapping[str, str],
    *,
    smoke: bool,
) -> list[dict[str, Any]]:
    records = list(summary.get("models", []))
    expected = [(arm, int(seed)) for arm in arms for seed in training_seeds]
    actual = [
        (str(record.get("arm")), int(record.get("training_seed", -1)))
        for record in records
    ]
    if actual != expected:
        raise ValueError("student training summary does not match the expected arm/seed order")
    locked: list[dict[str, Any]] = []
    for record in records:
        path = Path(output_dir) / str(record["weights"])
        if not path.is_file():
            raise FileNotFoundError(f"missing student weights: {path}")
        if sha256(path) != record["weights_sha256"]:
            raise ValueError(f"student weights hash mismatch: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if dict(checkpoint.get("settings", {})) != dict(settings):
            raise ValueError(f"unexpected checkpoint settings: {path}")
        if checkpoint.get("dataset") != record["arm"]:
            raise ValueError(f"checkpoint dataset mismatch: {path}")
        if int(checkpoint.get("training_seed", -1)) != int(record["training_seed"]):
            raise ValueError(f"checkpoint training seed mismatch: {path}")
        if dict(checkpoint.get("asset_revisions", {})) != dict(asset_revisions):
            raise ValueError(f"checkpoint asset revisions mismatch: {path}")
        if checkpoint.get("dataset_demos") != record["dataset_demos"]:
            raise ValueError(f"checkpoint dataset demos mismatch: {path}")
        if checkpoint.get("smoke") != bool(smoke) or bool(record.get("smoke")) != bool(smoke):
            raise ValueError(f"checkpoint smoke marker mismatch: {path}")
        obs_mean, act_mean = checkpoint["obs_mean"], checkpoint["act_mean"]
        if len(obs_mean) != 17 or len(act_mean) != 7:
            raise ValueError(
                f"unexpected student dimensions: obs={len(obs_mean)}, act={len(act_mean)}"
            )
        policy = build_student(len(obs_mean), len(act_mean), settings).cpu().eval()
        policy.load_state_dict(checkpoint["state_dict"])
        locked.append(
            {"record": dict(record), "checkpoint": checkpoint, "policy": policy}
        )
    return locked


@torch.inference_mode()
def _rollout_verdict(
    policy: Any,
    base_task: Any,
    build_result: Any,
    scorer: Any,
    geometry_names: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    arrays, scene = rollout(
        base_task, policy, int(seed), steps=common.STEPS, build_result=build_result
    )
    verdict = scorer(arrays, geometry_names, scene)
    if not {"success", "conditions", "values"} <= set(verdict):
        raise ValueError(f"scorer returned unexpected keys: {sorted(verdict)}")
    return {
        "seed": int(seed),
        "scene": scene,
        "success": bool(verdict["success"]),
        "conditions": dict(verdict["conditions"]),
        "values": dict(verdict["values"]),
    }


def evaluate_locked_students(
    base_task: Any,
    can_task: Any,
    build_result: Any,
    arm_paths: Mapping[str, Path],
    arms: Sequence[str],
    locked_models: Sequence[Mapping[str, Any]],
    held_out_seeds: Sequence[int],
    output_dir: Path,
    scorer: Any,
    *,
    smoke: bool,
    progress: bool = True,
) -> list[dict[str, Any]]:
    model = build_result[0]
    geometry_names = [model.geom(index).name for index in range(model.ngeom)]
    first_meta = read_meta(Path(arm_paths[arms[0]]))
    if list(first_meta["geometry_names"]) != geometry_names:
        raise ValueError("dataset geometry_names do not match the built model")
    arm_q, arm_ctrl, grip_ctrl = can_task.indices(first_meta)
    ctrl_range = np.asarray(model.actuator_ctrlrange, dtype=np.float64)
    nu = int(model.nu)
    seeds = [int(seed) for seed in held_out_seeds]
    results: list[dict[str, Any]] = []
    for item in locked_models:
        record = item["record"]
        arm = str(record["arm"])
        seed = int(record["training_seed"])
        if dict(record["asset_revisions"]) != dict(base_task.asset_revisions):
            raise ValueError(f"student asset revisions mismatch: {arm} seed {seed}")
        start = time.perf_counter()
        policy = make_student_policy(
            item["policy"],
            item["checkpoint"],
            can_task,
            arm_q,
            arm_ctrl,
            grip_ctrl,
            nu,
            ctrl_range,
        )
        episodes = [
            _rollout_verdict(policy, base_task, build_result, scorer, geometry_names, eval_seed)
            for eval_seed in seeds
        ]
        successes = sum(1 for episode in episodes if episode["success"])
        folder = Path(output_dir) / "evaluation" / arm / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA_EVALUATION,
            "smoke": bool(smoke),
            "arm": arm,
            "dataset": arm,
            "training_seed": seed,
            "weights": record["weights"],
            "weights_sha256": record["weights_sha256"],
            "asset_revisions": dict(record["asset_revisions"]),
            "held_out_seeds": seeds,
            "episodes": episodes,
            "successes": int(successes),
            "trials": len(episodes),
            "success_rate": successes / len(episodes) if episodes else None,
            "wall_seconds": float(time.perf_counter() - start),
        }
        path = folder / "results.json"
        write_json(path, payload)
        results.append({**payload, "results_path": str(path)})
        if progress:
            print(
                f"held-out {arm} seed {seed}: {successes}/{len(episodes)} "
                f"in {payload['wall_seconds']:.2f}s",
                flush=True,
            )
    return results


def aggregate_student_evaluation(
    evaluation_records: Sequence[Mapping[str, Any]],
    arms: Sequence[str],
    training_seeds: Sequence[int],
    held_out_seeds: Sequence[int],
    *,
    baseline_arm: str = "baseline",
) -> dict[str, Any]:
    held = [int(seed) for seed in held_out_seeds]
    seeds = [int(seed) for seed in training_seeds]
    if not held or not seeds:
        raise ValueError("training_seeds and held_out_seeds must not be empty")
    by_key: dict[tuple[str, int], Mapping[str, Any]] = {}
    for record in evaluation_records:
        key = (str(record["arm"]), int(record["training_seed"]))
        if key in by_key:
            raise ValueError(f"duplicate evaluation record: {key}")
        by_key[key] = record
    expected_keys = {(str(arm), seed) for arm in arms for seed in seeds}
    if set(by_key) != expected_keys:
        missing = sorted(expected_keys - set(by_key))
        extra = sorted(set(by_key) - expected_keys)
        raise ValueError(f"evaluation records mismatch: missing={missing}, extra={extra}")
    vectors: dict[str, np.ndarray] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for arm in arms:
        models: list[dict[str, Any]] = []
        vector: list[float] = []
        for seed in seeds:
            record = by_key[(str(arm), seed)]
            episodes = list(record["episodes"])
            episode_seeds = [int(episode["seed"]) for episode in episodes]
            if episode_seeds != held:
                raise ValueError(f"{arm} seed {seed}: held-out seed order mismatch")
            flags = [1.0 if bool(episode["success"]) else 0.0 for episode in episodes]
            successes = int(sum(flags))
            if "successes" in record and int(record["successes"]) != successes:
                raise ValueError(f"{arm} seed {seed}: recorded successes mismatch")
            vector.extend(flags)
            models.append(
                {
                    "training_seed": seed,
                    "successes": successes,
                    "trials": len(episodes),
                    "success_rate": successes / len(episodes) if episodes else None,
                    "results_path": record.get("results_path"),
                }
            )
        arm_vector = np.asarray(vector, dtype=np.float64)
        vectors[str(arm)] = arm_vector
        trials = int(arm_vector.size)
        successes = int(arm_vector.sum())
        summaries[str(arm)] = {
            "training_seeds": seeds,
            "trials_per_model": len(held),
            "models": models,
            "pooled": {
                "successes": successes,
                "trials": trials,
                "success_rate": successes / trials if trials else None,
                "wilson95": wilson(successes, trials) if trials else None,
            },
            "paired_diff_vs_baseline": None,
        }
    baseline_vector = vectors.get(str(baseline_arm))
    if baseline_vector is not None:
        for arm in arms:
            if str(arm) == str(baseline_arm):
                continue
            summaries[str(arm)]["paired_diff_vs_baseline"] = paired_bootstrap_diff(
                vectors[str(arm)],
                baseline_vector,
                rng_seed=BOOTSTRAP_RNG_SEED,
                n_bootstrap=BOOTSTRAP_RESAMPLES,
            )
    return summaries
