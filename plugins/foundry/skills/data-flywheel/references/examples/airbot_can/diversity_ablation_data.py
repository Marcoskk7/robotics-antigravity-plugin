"""Collection, attempt filtering and diversity metrics for the AIRBOT can ablation."""

from __future__ import annotations

import importlib
import inspect
import json
import math
import numbers
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from diversity_ablation_common import (
    MAX_ATTEMPTS,
    SCHEMA_METRICS,
    common,
    validate_arms,
    validate_dataset_seeds,
    validate_seed_list,
)
from closed_loop_data import (
    assert_no_task_labels,
    label_dataset,
    labels_path,
)
from collect import collect_episode, dataset_meta, env_args
from dataset import (
    copy_demos,
    create_file,
    demo_name,
    read_meta,
    write_json,
)
from frozen_judge import sha256
from replay import ReplayError, replay_file


def phase_step_counts(
    phase_name: Sequence[Any] | np.ndarray, *, total_steps: int | None = None
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in np.asarray(phase_name).tolist():
        name = item.decode() if isinstance(item, (bytes, np.bytes_)) else str(item)
        counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("phase_name must not be empty")
    if total_steps is not None and total != int(total_steps):
        raise ValueError(f"phase steps total {total} != expected {total_steps}")
    return counts


def summarize_tempo(
    per_episode_counts: Sequence[Mapping[str, int]],
    total_steps: int,
    *,
    preferred_order: Sequence[str] = (),
) -> dict[str, Any]:
    if not per_episode_counts:
        raise ValueError("per_episode_counts must not be empty")
    total_steps = int(total_steps)
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    for index, counts in enumerate(per_episode_counts):
        if sum(int(value) for value in counts.values()) != total_steps:
            raise ValueError(
                f"episode {index}: phase steps do not sum to {total_steps}"
            )
    seen: list[str] = []
    for counts in per_episode_counts:
        for name in counts:
            if name not in seen:
                seen.append(str(name))
    order = [str(name) for name in preferred_order if str(name) in seen]
    order += sorted(name for name in seen if name not in order)
    n = len(per_episode_counts)
    phase_mean: dict[str, float] = {}
    phase_std: dict[str, float] = {}
    share_mean: dict[str, float] = {}
    share_std: dict[str, float] = {}
    for name in order:
        values = np.asarray(
            [float(per_episode_counts[i].get(name, 0)) for i in range(n)],
            dtype=np.float64,
        )
        shares = values / total_steps
        phase_mean[name] = float(values.mean())
        phase_std[name] = float(values.std())
        share_mean[name] = float(shares.mean())
        share_std[name] = float(shares.std())
    stds = np.asarray([phase_std[name] for name in order], dtype=np.float64)
    share_stds = np.asarray([share_std[name] for name in order], dtype=np.float64)
    return {
        "episodes": n,
        "total_steps": total_steps,
        "std_ddof": 0,
        "phase_order": order,
        "phase_steps_mean": phase_mean,
        "phase_steps_std": phase_std,
        "phase_steps_std_mean": float(stds.mean()),
        "phase_steps_std_max": float(stds.max()),
        "relative_tempo_mean": share_mean,
        "relative_tempo_std": share_std,
        "relative_tempo_std_mean_across_phases": float(share_stds.mean()),
        "relative_tempo_std_max_across_phases": float(share_stds.max()),
    }


def summarize_action_diffs(ctrl_episodes: Sequence[np.ndarray]) -> dict[str, Any]:
    if not ctrl_episodes:
        raise ValueError("ctrl_episodes must not be empty")
    first = np.asarray(ctrl_episodes[0], dtype=np.float64)
    if first.ndim != 2 or first.shape[0] < 2 or first.shape[1] < 1:
        raise ValueError("each ctrl episode must be a 2-D array with >= 2 steps and >= 1 actuator")
    sums = np.zeros((first.shape[0] - 1, first.shape[1]), dtype=np.float64)
    squares = np.zeros_like(sums)
    for index, ctrl in enumerate(ctrl_episodes):
        arr = np.asarray(ctrl, dtype=np.float64)
        if arr.shape != first.shape:
            raise ValueError(
                f"ctrl shape mismatch at episode {index}: {arr.shape} != {first.shape}"
            )
        diff = np.diff(arr, axis=0)
        sums += diff
        squares += diff * diff
    n = len(ctrl_episodes)
    mean = sums / n
    variance = np.maximum(squares / n - mean * mean, 0.0)
    by_actuator = variance.mean(axis=0)
    return {
        "episodes": n,
        "steps": int(first.shape[0]),
        "actuators": int(first.shape[1]),
        "ctrl_first_diff_variance_mean": float(by_actuator.mean()),
        "ctrl_first_diff_variance_by_actuator": [float(value) for value in by_actuator],
        "method": (
            "population variance across episodes of diff(ctrl, axis=0) at each "
            "(step, actuator), averaged over steps"
        ),
    }


def trajectory_deviation(
    arm_trajectories: Mapping[int, np.ndarray],
    baseline_trajectories: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    arm_keys = {int(seed) for seed in arm_trajectories}
    base_keys = {int(seed) for seed in baseline_trajectories}
    common_seeds = sorted(arm_keys & base_keys)
    metric = "per-seed mean L2 distance between tcp_pose[:, :3] trajectories over all states"
    if not common_seeds:
        return {
            "seeds_compared": 0,
            "episodes_compared": 0,
            "mean_m": None,
            "median_m": None,
            "min_m": None,
            "max_m": None,
            "metric": metric,
            "note": "no common seeds (baseline arm not run)",
        }
    per_seed: list[float] = []
    arm_by_seed = {int(seed): value for seed, value in arm_trajectories.items()}
    base_by_seed = {int(seed): value for seed, value in baseline_trajectories.items()}
    for seed in common_seeds:
        arm = np.asarray(arm_by_seed[seed], dtype=np.float64)
        base = np.asarray(base_by_seed[seed], dtype=np.float64)
        if arm.ndim != 2 or base.ndim != 2 or arm.shape != base.shape or arm.shape[1] < 3:
            raise ValueError(
                f"trajectory shape mismatch for seed {seed}: {arm.shape} vs {base.shape}"
            )
        distances = np.linalg.norm(arm[:, :3] - base[:, :3], axis=1)
        per_seed.append(float(distances.mean()))
    values = np.asarray(per_seed, dtype=np.float64)
    return {
        "seeds_compared": len(common_seeds),
        "episodes_compared": len(common_seeds),
        "mean_m": float(values.mean()),
        "median_m": float(np.median(values)),
        "min_m": float(values.min()),
        "max_m": float(values.max()),
        "metric": metric,
    }


def _scalar_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _xy_norm(value: Any) -> float | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        return None
    x, y = _scalar_float(value[0]), _scalar_float(value[1])
    if x is None or y is None:
        return None
    return float(math.hypot(x, y))


def _variant_dicts(value: Any) -> list[Mapping[str, Any]]:
    found: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        found.append(value)
        for child in value.values():
            if isinstance(child, Mapping):
                found.extend(_variant_dicts(child))
    return found


def _mimic_features(segments: Mapping[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    grasp = segments.get("grasp")
    if isinstance(grasp, Mapping):
        height = _scalar_float(grasp.get("pregrasp_height_m"))
        if height is not None:
            features["pregrasp_height_m"] = height
        norm = _xy_norm(grasp.get("approach_offset_xy_m"))
        if norm is not None:
            features["approach_offset_norm_m"] = norm
    transport = segments.get("transport")
    if isinstance(transport, Mapping):
        for key in ("lift_height_m", "transfer_height_m"):
            value = _scalar_float(transport.get(key))
            if value is not None:
                features[key] = value
        norm = _xy_norm(transport.get("transfer_detour_xy_m"))
        if norm is not None:
            features["transfer_detour_norm_m"] = norm
    return features


_GRASPGENX_SCALAR_FIELDS = (
    "confidence",
    "pitch_deg",
    "pregrasp_offset_m",
    "n_candidates",
    "n_validated",
    "candidate_rank",
)


def _graspgenx_features(node: Mapping[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    for key in _GRASPGENX_SCALAR_FIELDS:
        value = _scalar_float(node.get(key))
        if value is not None:
            features[key] = value
    tcp_pose = node.get("tcp_pose")
    if (
        isinstance(tcp_pose, Sequence)
        and not isinstance(tcp_pose, (str, bytes))
        and len(tcp_pose) == 4
    ):
        for row_index, label in ((0, "tcp_x_m"), (1, "tcp_y_m"), (2, "tcp_z_m")):
            row = tcp_pose[row_index]
            if (
                isinstance(row, Sequence)
                and not isinstance(row, (str, bytes))
                and len(row) >= 4
            ):
                value = _scalar_float(row[3])
                if value is not None:
                    features[label] = value
    return features


def _numeric_stats(values: Mapping[str, Sequence[float]]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for key, items in sorted(values.items()):
        values_array = np.asarray(items, dtype=np.float64)
        stats[key] = {
            "count": int(values_array.size),
            "mean": float(values_array.mean()),
            "std": float(values_array.std()),
            "min": float(values_array.min()),
            "max": float(values_array.max()),
        }
    return stats


def summarize_variants(variants: Sequence[Any]) -> dict[str, Any]:
    nonempty = [variant for variant in variants if isinstance(variant, Mapping) and variant]
    signatures = Counter(
        json.dumps(variant, sort_keys=True, separators=(",", ":"), default=str)
        for variant in nonempty
    )
    kind_counts: Counter[str] = Counter()
    dwell: Counter[int] = Counter()
    mimic_values: dict[str, list[float]] = {}
    graspgenx_values: dict[str, list[float]] = {}
    for variant in nonempty:
        episode_kinds: set[str] = set()
        for node in _variant_dicts(variant):
            kind = node.get("kind")
            if not isinstance(kind, str):
                continue
            episode_kinds.add(kind)
            if kind == "adatempo":
                steps = node.get("dwell_steps")
                if isinstance(steps, numbers.Integral) and not isinstance(steps, bool):
                    dwell[int(steps)] += 1
            elif kind == "mimicgen":
                segments = node.get("segments")
                if isinstance(segments, Mapping):
                    for key, value in _mimic_features(segments).items():
                        mimic_values.setdefault(key, []).append(value)
                noise = node.get("noise")
                if isinstance(noise, Mapping):
                    sigma = _scalar_float(noise.get("sigma_m"))
                    if sigma is not None:
                        mimic_values.setdefault("noise_sigma_m", []).append(sigma)
            elif kind == "graspgenx":
                for key, value in _graspgenx_features(node).items():
                    graspgenx_values.setdefault(key, []).append(value)
        for kind in sorted(episode_kinds) or ["none"]:
            kind_counts[kind] += 1
    return {
        "episodes": len(variants),
        "nonempty": len(nonempty),
        "distinct": len(signatures),
        "most_common_count": int(max(signatures.values())) if signatures else 0,
        "kind_episode_counts": {key: int(value) for key, value in sorted(kind_counts.items())},
        "dwell_steps_histogram": {str(key): int(value) for key, value in sorted(dwell.items())},
        "mimicgen_segment_stats": _numeric_stats(mimic_values),
        "graspgenx_stats": _numeric_stats(graspgenx_values),
    }


def _load_diversity_module() -> Any:
    try:
        return importlib.import_module("diversity")
    except ModuleNotFoundError as exc:
        if exc.name == "diversity":
            raise RuntimeError(
                "diversity skill scripts are missing: expected "
                f"{common.SKILLS_DIR / 'diversity' / 'scripts' / 'diversity.py'}"
            ) from exc
        raise


def _wrap_task_supports_external_samplers(wrap_task: Any) -> bool:
    try:
        parameters = inspect.signature(wrap_task).parameters
    except (TypeError, ValueError):
        return True
    return "external_samplers" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _candidate_task(
    base_task: Any,
    arm: str,
    spec: Mapping[str, Any] | None,
    attempt: int,
    *,
    external_samplers: Mapping[str, Any] | None = None,
) -> Any:
    if arm == "baseline":
        return base_task
    if not isinstance(spec, Mapping) or not spec:
        raise ValueError(f"{arm}: diversity arm requires a non-empty spec")
    module = _load_diversity_module()
    if "graspgenx" in spec:
        samplers = external_samplers if isinstance(external_samplers, Mapping) else {}
        sampler = samplers.get("graspgenx")
        if not callable(sampler):
            raise ValueError(
                f"{arm}: graspgenx arm requires a callable "
                "external_samplers['graspgenx']"
            )
        if not _wrap_task_supports_external_samplers(module.wrap_task):
            raise RuntimeError(
                "diversity.wrap_task does not accept external_samplers; the "
                "diversity skill is missing the graspgenx integration (SPEC 9.2)"
            )
        return module.wrap_task(
            base_task,
            spec,
            attempt=attempt,
            external_samplers={"graspgenx": sampler},
        )
    return module.wrap_task(base_task, spec, attempt=attempt)


def _check_candidate(
    base_task: Any,
    build_result: Any,
    scorer: Any,
    path: Path,
    seed: int,
) -> tuple[bool, str]:
    meta = read_meta(path)
    entries = meta["episodes"]
    if len(entries) != 1 or int(entries[0]["seed"]) != int(seed):
        raise ValueError(f"candidate file must contain exactly the requested seed: {path}")
    entry = entries[0]
    try:
        arrays, report, _ = replay_file(base_task, build_result, path, entry["demo"], meta)
    except ReplayError as exc:
        return False, f"replay:{exc.reason}"
    if not math.isfinite(float(report.get("max_error", float("nan")))):
        return False, "replay:non_finite_error"
    verdict = scorer(arrays, meta["geometry_names"], entry["scene"])
    if not {"success", "conditions", "values"} <= set(verdict):
        raise ValueError(f"scorer returned unexpected keys: {sorted(verdict)}")
    if bool(verdict["success"]):
        return True, ""
    failed = sorted(
        str(name) for name, ok in verdict["conditions"].items() if not bool(ok)
    )
    return False, "judge:" + ("+".join(failed) if failed else "failed")


def _collection_stats_record(
    *,
    arm: str,
    seeds: Sequence[int],
    attempts_used: Sequence[int],
    failure_counts: Mapping[int, Counter[str]],
    variants: Sequence[Any],
    label_summary: Mapping[str, Any],
    replay_summary: Mapping[str, Any],
    arm_path: Path,
    smoke: bool,
    max_attempts: int,
    wall_seconds: float,
) -> dict[str, Any]:
    count = len(seeds)
    first = sum(1 for used in attempts_used if int(used) == 1)
    return {
        "arm": arm,
        "smoke": bool(smoke),
        "episodes": count,
        "max_attempts": int(max_attempts),
        "first_attempt_passes": int(first),
        "first_attempt_pass_rate": first / count if count else None,
        "mean_attempts": float(np.mean(attempts_used)) if attempts_used else None,
        "attempts_used_histogram": {
            str(key): int(value) for key, value in sorted(Counter(attempts_used).items())
        },
        "failures_by_attempt": [
            {
                "attempt": int(attempt),
                "total": int(sum(failure_counts[attempt].values())),
                "reasons": dict(sorted(failure_counts[attempt].items())),
            }
            for attempt in sorted(failure_counts)
        ],
        "total_failed_attempts": int(
            sum(sum(counter.values()) for counter in failure_counts.values())
        ),
        "variant_distribution": summarize_variants(variants),
        "replay": dict(replay_summary),
        "labels": dict(label_summary),
        "dataset_path": str(arm_path),
        "dataset_sha256": sha256(arm_path),
        "wall_seconds": float(wall_seconds),
    }


def _patch_labels_smoke(path: Path, smoke: bool) -> None:
    payload = json.loads(labels_path(path).read_text())
    payload["smoke"] = bool(smoke)
    write_json(labels_path(path), payload)


def collect_arm_dataset(
    base_task: Any,
    arm: str,
    spec: Mapping[str, Any] | None,
    seeds: Sequence[int],
    output_dir: Path,
    build_result: Any,
    scorer: Any,
    *,
    smoke: bool,
    max_attempts: int = MAX_ATTEMPTS,
    progress: bool = True,
    external_samplers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    begin = time.perf_counter()
    seeds = validate_seed_list(list(seeds), label=f"{arm} seeds")
    if int(max_attempts) <= 0:
        raise ValueError("max_attempts must be positive")
    output_dir = Path(output_dir)
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    arm_path = dataset_dir / f"{arm}.hdf5"
    if arm_path.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {arm_path}")
    template_env_args = env_args(base_task, build_result)
    template_meta = dataset_meta(base_task, build_result)
    accepted_sources: list[tuple[Path, str]] = []
    accepted_variants: list[Any] = []
    attempts_used: list[int] = []
    failure_counts: dict[int, Counter[str]] = {
        attempt: Counter() for attempt in range(int(max_attempts))
    }
    with tempfile.TemporaryDirectory(prefix=f".candidates_{arm}_", dir=dataset_dir) as temp:
        temp_dir = Path(temp)
        for seed in seeds:
            accepted = False
            for attempt in range(int(max_attempts)):
                task_used = _candidate_task(
                    base_task,
                    arm,
                    spec,
                    attempt,
                    external_samplers=external_samplers,
                )
                candidate_path = temp_dir / f"seed_{seed}_attempt_{attempt}.hdf5"
                ep_extra = (
                    {"diversity_attempt": int(attempt)} if arm != "baseline" else None
                )
                with create_file(
                    candidate_path, env_args=template_env_args, meta=template_meta
                ) as file:
                    collect_episode(
                        task_used,
                        int(seed),
                        file,
                        demo_name(0),
                        build_result=build_result,
                        ep_extra=ep_extra,
                    )
                ok, reason = _check_candidate(
                    base_task, build_result, scorer, candidate_path, int(seed)
                )
                if not ok:
                    failure_counts[attempt][reason] += 1
                    if progress:
                        print(
                            f"collect {arm} seed {seed} attempt {attempt}: rejected ({reason})",
                            flush=True,
                        )
                    continue
                candidate_meta = read_meta(candidate_path)
                entry = candidate_meta["episodes"][0]
                variant = entry.get("scene", {}).get("diversity")
                if arm != "baseline" and not (
                    isinstance(variant, Mapping) and len(variant) > 0
                ):
                    raise ValueError(
                        f"{arm}: seed {seed} attempt {attempt} has no non-empty scene.diversity"
                    )
                accepted_sources.append((candidate_path, entry["demo"]))
                accepted_variants.append(variant)
                attempts_used.append(attempt + 1)
                accepted = True
                if progress:
                    print(
                        f"collect {arm} seed {seed}: accepted at attempt {attempt}",
                        flush=True,
                    )
                break
            if not accepted:
                details = {
                    str(attempt): dict(counter)
                    for attempt, counter in failure_counts.items()
                    if counter
                }
                raise RuntimeError(
                    f"{arm}: seed {seed} failed all {max_attempts} attempts: {details}"
                )
        arm_variant = {
            "kind": "diversity_arm",
            "arm": arm,
            "spec": dict(spec) if isinstance(spec, Mapping) else {},
            "selection": (
                "per seed: first attempt passing exact replay admission and the frozen "
                f"judge; up to {max_attempts} attempts; no fallback to baseline"
            ),
            "max_attempts": int(max_attempts),
            "smoke": bool(smoke),
        }
        if not accepted_sources:
            raise RuntimeError(f"{arm}: no accepted episodes collected")
        copy_demos(
            arm_path,
            accepted_sources,
            template=accepted_sources[0][0],
            variants={"diversity_arm": arm_variant},
        )
    assert_no_task_labels(arm_path)
    meta, label_summary, replay_summary = label_dataset(
        base_task, build_result, arm_path, scorer, label=arm
    )
    validate_dataset_seeds(
        [int(entry["seed"]) for entry in meta["episodes"]], seeds, label=arm
    )
    if int(label_summary["failures"]) != 0 or int(label_summary["successes"]) != len(seeds):
        raise RuntimeError(f"{arm}: final judge labels are not all successful: {label_summary}")
    if float(replay_summary["pass_rate"]) != 1.0:
        raise RuntimeError(f"{arm}: final replay pass rate is not 1.0: {replay_summary}")
    for entry in meta["episodes"]:
        variant = entry.get("scene", {}).get("diversity")
        if arm != "baseline" and not (isinstance(variant, Mapping) and len(variant) > 0):
            raise ValueError(f"{arm}: final dataset has an episode without diversity")
    _patch_labels_smoke(arm_path, smoke)
    return _collection_stats_record(
        arm=arm,
        seeds=seeds,
        attempts_used=attempts_used,
        failure_counts=failure_counts,
        variants=accepted_variants,
        label_summary=label_summary,
        replay_summary=replay_summary,
        arm_path=arm_path,
        smoke=smoke,
        max_attempts=int(max_attempts),
        wall_seconds=time.perf_counter() - begin,
    )


def compute_diversity_metrics(
    base_task: Any,
    build_result: Any,
    arm_paths: Mapping[str, Path],
    arms: Sequence[str],
    *,
    expected_seeds: Sequence[int],
    smoke: bool,
    phase_order: Sequence[str] = (),
) -> dict[str, Any]:
    arms = validate_arms(arms)
    expected = [int(seed) for seed in expected_seeds]
    arm_results: dict[str, dict[str, Any]] = {}
    trajectories: dict[str, dict[int, np.ndarray]] = {}
    for arm in arms:
        path = Path(arm_paths[arm])
        meta = read_meta(path)
        entries = list(meta["episodes"])
        seeds = [int(entry["seed"]) for entry in entries]
        validate_dataset_seeds(seeds, expected, label=f"{arm} dataset")
        per_episode_counts: list[dict[str, int]] = []
        ctrl_episodes: list[np.ndarray] = []
        arm_trajectories: dict[int, np.ndarray] = {}
        diversity_nonempty = 0
        for seed, entry in zip(seeds, entries):
            scene = entry.get("scene", {})
            variant = scene.get("diversity") if isinstance(scene, Mapping) else None
            if isinstance(variant, Mapping) and len(variant) > 0:
                diversity_nonempty += 1
            arrays, report, _ = replay_file(
                base_task, build_result, path, entry["demo"], meta
            )
            if not math.isfinite(float(report.get("max_error", float("nan")))):
                raise RuntimeError(f"{arm}: non-finite replay error for seed {seed}")
            if len(arrays["ctrl"]) != common.STEPS:
                raise ValueError(
                    f"{arm}: seed {seed} has {len(arrays['ctrl'])} control steps, "
                    f"expected {common.STEPS}"
                )
            per_episode_counts.append(
                phase_step_counts(arrays["phase_name"], total_steps=common.STEPS)
            )
            ctrl_episodes.append(arrays["ctrl"])
            arm_trajectories[seed] = arrays["tcp_pose"]
        trajectories[arm] = arm_trajectories
        arm_results[arm] = {
            "episodes": len(entries),
            "tempo": summarize_tempo(
                per_episode_counts, common.STEPS, preferred_order=phase_order
            ),
            "action": summarize_action_diffs(ctrl_episodes),
            "scene_diversity": {
                "episodes_total": len(entries),
                "episodes_with_nonempty_diversity": diversity_nonempty,
                "all_nonempty": diversity_nonempty == len(entries),
                "expected_nonempty": arm != "baseline",
                "passes": (
                    diversity_nonempty == len(entries)
                    if arm != "baseline"
                    else diversity_nonempty == 0
                ),
            },
        }
    baseline_trajectories = trajectories.get("baseline")
    for arm in arms:
        if baseline_trajectories is None:
            deviation = trajectory_deviation({}, {})
        else:
            deviation = trajectory_deviation(trajectories[arm], baseline_trajectories)
        arm_results[arm]["trajectory_vs_baseline"] = deviation
    return {
        "schema": SCHEMA_METRICS,
        "smoke": bool(smoke),
        "task": base_task.name,
        "steps": int(common.STEPS),
        "control_dt_s": float(base_task.control_dt),
        "train_seed_count": len(expected),
        "baseline_arm": "baseline" if "baseline" in arms else None,
        "arms": arm_results,
    }
