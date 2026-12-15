"""Closed-loop data-flywheel runner for the AIRBOT Play + G2 can example.

One command runs the full P0-2/P0-1 pipeline:

1. validate the fixed training seeds (the held-out seed file is not read until
   all 12 final student checkpoints have been trained and locked);
2. collect 200 clean demonstrations and admit every one by exact replay;
3. score clean episodes with the user-authored frozen judge (labels live in a
   separate ``labels.json``, never in trajectory arrays);
4. build noise30, subset25 and mixed_fail (60 real failed demonstrations);
5. train the fixed BC recipe for 4 datasets x 3 training seeds;
6. evaluate all 12 students on the 50 held-out seeds;
7. write ``results.json`` and ``wilson_table.md``.

The CLI defaults are the full experiment scale; do not shrink them.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# Ensure foundry pipeline modules resolve first (``task`` must be
# data-flywheel/scripts/task.py, not the sibling airbot_can/task.py).
HERE = Path(__file__).resolve().parent
SKILLS_DIR = HERE.parents[3]
SCRIPTS_DIR = HERE.parents[2] / "scripts"
for _relative in ("asset-intake/scripts", "airbot-play-g2/scripts", "data-flywheel/scripts"):
    _path = str(SKILLS_DIR / _relative)
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from collect import collect_dataset, replay_dataset_episode  # noqa: E402
from dataset import copy_episode, read_episode, read_manifest, sha256, write_json  # noqa: E402
from degrade import mix_failed_dataset, write_noise_dataset, write_subset_dataset  # noqa: E402
from evaluate import rollout, wilson  # noqa: E402
from frozen_judge import verify_frozen  # noqa: E402
from task import Task  # noqa: E402
from train_student import Student, load_dataset, normalize, save_checkpoint, train  # noqa: E402

DATASETS = ("clean", "noise30", "subset25", "mixed_fail")
TRAIN_SEEDS_FILE = "train_seeds.json"
HELD_OUT_SEEDS_FILE = "held_out_seeds.json"
TRAIN_SEED_COUNT = 200
HELD_OUT_SEED_COUNT = 50
TRAINING_SEEDS = (17, 29, 43)
STEPS = 740
MIX_SEED = 20261215
FAILURE_COUNT = 60
FAILURE_SEEDS_PER_TYPE = 20
FAILURE_TYPES = ("outside_target", "never_close", "never_release")
SUBSET_COUNT = 25
SUBSET_SELECTION_SEED = 20261214
NOISE_FRACTION = 0.30
NOISE_RNG_TAG = 30
CAN_ASSET = "food_beverage_can_c01"
CAN_REVISION = "c87614185fef57102b9c9dc1d44b5fa7a2a5d844"
CAN_MJCF_CACHE_NAME = "food_beverage_can_c01_mjcf"
DEFAULT_OUTPUT_DIR = HERE / "generated"
FORBIDDEN_LABEL_KEYS = ("success", "failure", "reward", "label", "done", "terminated", "truncated")

RECIPE_SETTINGS: dict[str, Any] = {
    "hidden_sizes": [128, 128, 128],
    "activation": "SiLU",
    "updates": 12000,
    "batch_size": 512,
    "optimizer": "Adam",
    "learning_rate_start": 0.001,
    "learning_rate_end": 0.0001,
    "lr_schedule": "cosine",
    "weight_decay": 0.0,
    "loss": "MSE on standardized actions (equal weight across 7 dimensions)",
    "cpu_threads": 1,
    "checkpoint": "fixed final update; no model selection",
    "observation": [
        "arm_qpos(6)",
        "gripper_opening_m(1)",
        "can_pose_xyz_wxyz(7)",
        "target_xy_m(2)",
        "episode_step / 740 (1)",
    ],
    "action": "ctrl[t,arm] absolute; ctrl[t,gripper] absolute",
    "normalization": "per-dataset training-only mean/std; minimum std 1e-6",
    "quaternion": "canonical sign w>=0",
    "device": "cpu",
    "episode_time": True,
    "absolute_action": True,
    "obs_noise_std": [0.01] * 6 + [0.002] + [0.002] * 3 + [0.01] * 4 + [0.0] * 3,
    "obs_std_floor": [1e-6] * 17,
}


def load_can_task_module(path: Path | None = None) -> Any:
    """Load ``airbot_can/task.py`` under a distinct module name.

    Both the foundry pipeline and this example ship a ``task.py``; loading via
    importlib avoids the circular name collision.
    """
    target = (Path(path) if path is not None else HERE / "task.py").resolve()
    name = "airbot_can_reference_task"
    existing = sys.modules.get(name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == target:
        return existing
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load airbot_can task module from {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _asset_ready(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "properties.json").is_file()
        and ((path / "can.xml").is_file() or (path / "model.xml").is_file())
    )


def resolve_asset_dir(asset_dir: Path | None = None) -> Path:
    """Return the SimReady can MJCF folder, fetching/converting if needed."""
    if asset_dir is not None:
        path = Path(asset_dir).expanduser().resolve()
        if not _asset_ready(path):
            raise FileNotFoundError(
                f"asset directory needs properties.json and can.xml/model.xml: {path}"
            )
        return path
    from simready_assets import cache_root, convert_simready_to_mjcf, fetch_simready_asset

    path = cache_root() / "simready" / CAN_MJCF_CACHE_NAME
    if _asset_ready(path):
        return path
    try:
        package, info = fetch_simready_asset(CAN_ASSET, revision=CAN_REVISION)
    except Exception as exc:
        raise RuntimeError(
            f"failed to fetch SimReady asset {CAN_ASSET} at revision {CAN_REVISION}: {exc}"
        ) from exc
    if info.get("revision") != CAN_REVISION:
        raise ValueError(f"unexpected SimReady revision: {info.get('revision')}")
    # ``convert_simready_to_mjcf`` reads .metadata/ from the package root.
    convert_simready_to_mjcf(
        package,
        path,
        model_name="simready_c01",
        body_name="can",
        freejoint=True,
        asset=CAN_ASSET,
        revision=CAN_REVISION,
    )
    if not _asset_ready(path):
        raise RuntimeError(f"SimReady conversion did not produce a usable asset: {path}")
    return path


def validate_seed_values(seeds: Any, *, expected_count: int, label: str) -> list[int]:
    if not isinstance(seeds, (list, tuple)):
        raise ValueError(f"{label}: seeds must be a list")
    if len(seeds) != expected_count:
        raise ValueError(f"{label}: expected {expected_count} seeds, got {len(seeds)}")
    if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) for seed in seeds):
        raise ValueError(f"{label}: every seed must be an integer")
    values = [int(seed) for seed in seeds]
    if len(set(values)) != len(values):
        raise ValueError(f"{label}: seeds must be unique")
    return values


def validate_seed_lists(
    train_seeds: Sequence[int],
    held_out_seeds: Sequence[int],
    *,
    train_count: int = TRAIN_SEED_COUNT,
    held_out_count: int = HELD_OUT_SEED_COUNT,
) -> tuple[list[int], list[int]]:
    train = validate_seed_values(list(train_seeds), expected_count=train_count, label="train_seeds")
    held_out = validate_seed_values(
        list(held_out_seeds), expected_count=held_out_count, label="held_out_seeds"
    )
    overlap = sorted(set(train) & set(held_out))
    if overlap:
        raise ValueError(f"held-out seeds overlap train seeds: {overlap[:10]}")
    return train, held_out


def load_train_seeds(
    path: Path | None = None, *, expected_count: int = TRAIN_SEED_COUNT
) -> list[int]:
    path = Path(path) if path is not None else HERE / TRAIN_SEEDS_FILE
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return validate_seed_values(
        payload.get("seeds"), expected_count=expected_count, label=path.name
    )


def load_held_out_seeds(
    path: Path | None = None,
    *,
    train_seeds: Sequence[int],
    expected_count: int = HELD_OUT_SEED_COUNT,
) -> list[int]:
    path = Path(path) if path is not None else HERE / HELD_OUT_SEEDS_FILE
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    held_out = validate_seed_values(
        payload.get("seeds"), expected_count=expected_count, label=path.name
    )
    overlap = sorted(set(int(seed) for seed in train_seeds) & set(held_out))
    if overlap:
        raise ValueError(f"held-out seeds overlap train seeds: {overlap[:10]}")
    return held_out


def failure_seed_plan(
    train_seeds: Sequence[int],
    *,
    mix_seed: int = MIX_SEED,
    failure_count: int = FAILURE_COUNT,
    per_type: int = FAILURE_SEEDS_PER_TYPE,
    failure_types: Sequence[str] = FAILURE_TYPES,
) -> list[tuple[int, str]]:
    """Fixed d1 rule: permute training seeds, take 60, assign 20 per type."""
    train = [int(seed) for seed in train_seeds]
    if len(set(train)) != len(train):
        raise ValueError("train_seeds must be unique")
    if failure_count != per_type * len(failure_types):
        raise ValueError("failure_count must equal per_type * number of failure types")
    if not 0 < failure_count <= len(train):
        raise ValueError("failure_count must be between 1 and len(train_seeds)")
    permutation = np.random.default_rng(mix_seed).permutation(train).tolist()
    return [
        (int(seed), failure_types[index // per_type])
        for index, seed in enumerate(permutation[:failure_count])
    ]


def bind_failure_expert(task: Task, can_task_module: Any, failure_type: str) -> Task:
    """Return a new Task whose expert applies ``transform(..., failure_type)``."""
    if failure_type not in FAILURE_TYPES:
        raise ValueError(f"unknown failure type: {failure_type}")
    original_expert = task.expert
    transform_fn = can_task_module.transform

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


def score_episode(
    folder: Path,
    entry: Mapping[str, Any],
    manifest: Mapping[str, Any],
    scorer: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    arrays = read_episode(folder, entry)
    if (
        "target_xy_m" not in arrays
        or "scene" not in entry
        or "target_xy_m" not in entry["scene"]
    ):
        raise ValueError(f"episode is missing target_xy_m/scene target: seed={entry.get('seed')}")
    if not np.array_equal(
        np.asarray(arrays["target_xy_m"], dtype=np.float64),
        np.asarray(entry["scene"]["target_xy_m"], dtype=np.float64),
    ):
        raise ValueError(f"episode target_xy_m does not match manifest scene: seed={entry.get('seed')}")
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
    forbidden = tuple(name.casefold() for name in FORBIDDEN_LABEL_KEYS)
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


def build_failures_dataset(
    task: Task,
    can_task_module: Any,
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
    plan = list(plan) if plan is not None else failure_seed_plan(train_seeds)
    if not plan:
        raise ValueError("failure plan must not be empty")
    plan_seeds = [int(seed) for seed, _ in plan]
    train_set = {int(seed) for seed in train_seeds}
    if len(set(plan_seeds)) != len(plan_seeds) or not set(plan_seeds) <= train_set:
        raise ValueError("failure plan seeds must be unique seeds from train_seeds")
    for _, kind in plan:
        if kind not in FAILURE_TYPES:
            raise ValueError(f"unknown failure type in plan: {kind}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    failures_dir = Path(failures_dir)
    clean_manifest_hash = sha256(Path(clean_dir) / "manifest.json")
    kind_order = list(dict.fromkeys(kind for _, kind in plan))

    with tempfile.TemporaryDirectory(dir=output_dir, prefix="failure_candidates_") as temp:
        candidate_root = Path(temp)
        candidates: dict[int, tuple[str, Path, Mapping[str, Any]]] = {}
        for kind in kind_order:
            kind_seeds = [seed for seed, item_kind in plan if item_kind == kind]
            kind_task = bind_failure_expert(task, can_task_module, kind)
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

        # Validate every candidate before copying any file into failures_dir.
        failed_labels = []
        failure_metas: dict[int, dict[str, Any]] = {}
        for seed, kind in plan:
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
            failure_metas[seed] = meta
            failed_labels.append(label)

        failures_dir.mkdir(parents=True, exist_ok=True)
        failed_entries = []
        for seed, kind in plan:
            _, candidate_dir, candidate_entry = candidates[seed]
            copy_episode(candidate_dir, failures_dir, candidate_entry)
            write_json(failures_dir / f"episode_{seed:06d}.json", failure_metas[seed])
            failed_entries.append(dict(candidate_entry, failure_type=kind))

    common = {k: v for k, v in clean_manifest.items() if k not in ("episodes", "total_seconds")}
    failures_manifest = dict(
        common,
        episodes=failed_entries,
        selection_seed=MIX_SEED,
        mix_seed=MIX_SEED,
        failure_types=list(FAILURE_TYPES),
        failure_seeds=[int(seed) for seed, _ in plan],
        failure_type_counts=dict(Counter(kind for _, kind in plan)),
        definition=(
            "fixed failure seeds and types from the training seed permutation; "
            "real simulated failures only"
        ),
        source_clean_manifest_sha256=clean_manifest_hash,
    )
    write_json(failures_dir / "manifest.json", failures_manifest)
    write_json(
        failures_dir / "labels.json",
        {"judge_sha256": dict(judge_hashes), "episodes": failed_labels},
    )
    replay_summary = verify_replay(
        build_result[0], failures_dir, failures_manifest, task.control_dt, label="failures"
    )
    successes = sum(1 for label in failed_labels if label["success"])
    label_summary = {
        "episodes": len(failed_labels),
        "successes": successes,
        "failures": len(failed_labels) - successes,
        "success_rate": successes / len(failed_labels),
        "labels_path": str(failures_dir / "labels.json"),
        "labels_sha256": sha256(failures_dir / "labels.json"),
    }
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


def expected_dataset_episodes(name: str, train_count: int = TRAIN_SEED_COUNT) -> int:
    if name == "subset25":
        return SUBSET_COUNT
    if name in ("clean", "noise30", "mixed_fail"):
        return train_count
    raise ValueError(f"unknown dataset: {name}")


def load_student_dataset(
    folder: Path,
    can_task_module: Any,
    *,
    expected_episodes: int,
    train_seeds: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    folder = Path(folder)
    manifest = read_manifest(folder)
    arm_q, _, _ = can_task_module.indices(manifest)

    def obs_fn(arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> np.ndarray:
        if arrays["ctrl"].shape[0] != STEPS or arrays["qpos"].shape[0] != STEPS + 1:
            raise ValueError(
                f"{folder.name}: episode length must be {STEPS} control steps and "
                f"{STEPS + 1} states"
            )
        return can_task_module.observe(
            arrays, manifest, episode_time=True, arm_indices=arm_q
        )

    def act_fn(arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> np.ndarray:
        return can_task_module.actions(arrays, manifest, absolute=True)

    observations, actions, manifest = load_dataset(
        folder,
        obs_fn,
        act_fn,
        expected_episodes=expected_episodes,
        allowed_seeds=[int(seed) for seed in train_seeds],
    )
    expected_transitions = expected_episodes * STEPS
    if observations.shape != (expected_transitions, 17):
        raise ValueError(f"{folder.name}: unexpected observation shape {observations.shape}")
    if actions.shape != (expected_transitions, 7):
        raise ValueError(f"{folder.name}: unexpected action shape {actions.shape}")
    return observations, actions, manifest


def configure_torch_determinism() -> None:
    torch.set_num_threads(int(RECIPE_SETTINGS["cpu_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        message = str(exc).lower()
        if "interop threads" not in message and "parallel work" not in message:
            raise
    torch.use_deterministic_algorithms(True)


def train_students(
    output_dir: Path,
    can_task_module: Any,
    train_seeds: Sequence[int],
    *,
    datasets: Sequence[str] = DATASETS,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
    settings: Mapping[str, Any] = RECIPE_SETTINGS,
    dataset_folders: Mapping[str, Path] | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    configure_torch_determinism()
    begin = time.perf_counter()
    records = []
    load_seconds: dict[str, float] = {}
    for name in datasets:
        folder = Path(dataset_folders[name]) if dataset_folders is not None else output_dir / name
        load_start = time.perf_counter()
        observations, actions, manifest = load_student_dataset(
            folder,
            can_task_module,
            expected_episodes=expected_dataset_episodes(name, len(train_seeds)),
            train_seeds=train_seeds,
        )
        x, obs_mean, obs_std = normalize(observations, settings["obs_std_floor"])
        y, act_mean, act_std = normalize(actions)
        stats = {
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "act_mean": act_mean,
            "act_std": act_std,
        }
        load_seconds[name] = time.perf_counter() - load_start
        manifest_sha = sha256(folder / "manifest.json")
        for seed in training_seeds:
            start = time.perf_counter()
            model, metrics = train("bc", x, y, stats, settings, int(seed))
            student_folder = output_dir / "students" / name
            checkpoint_path = save_checkpoint(
                model,
                stats,
                settings,
                student_folder,
                int(seed),
                dataset=name,
                model_sha256=manifest["model_sha256"],
                dataset_manifest_sha256=manifest_sha,
            )
            wall_seconds = time.perf_counter() - start
            record = {
                "dataset": name,
                "training_seed": int(seed),
                "episodes": len(manifest["episodes"]),
                "transitions": int(len(x)),
                "settings": dict(settings),
                "model_sha256": manifest["model_sha256"],
                "dataset_manifest_sha256": manifest_sha,
                "weights": str(checkpoint_path.relative_to(output_dir)),
                "weights_sha256": sha256(checkpoint_path),
                "normalized_train_mse_by_action": metrics["normalized_train_mse_by_action"],
                "normalized_train_mse": metrics["normalized_train_mse"],
                "wall_seconds": wall_seconds,
            }
            write_json(student_folder / f"seed_{seed}.json", record)
            records.append(record)
            if progress:
                print(
                    f"trained {name} seed {seed}: "
                    f"mse={record['normalized_train_mse']:.6f} in {wall_seconds:.2f}s",
                    flush=True,
                )
    summary = {
        "settings": dict(settings),
        "training_seeds": [int(seed) for seed in training_seeds],
        "datasets": list(datasets),
        "models": records,
        "load_seconds": load_seconds,
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "wall_seconds": time.perf_counter() - begin,
    }
    write_json(output_dir / "student_training.json", summary)
    return summary


def load_locked_models(
    training_summary: Mapping[str, Any],
    output_dir: Path,
    *,
    datasets: Sequence[str] = DATASETS,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    records = list(training_summary["models"])
    expected = [(name, int(seed)) for name in datasets for seed in training_seeds]
    actual = [(record["dataset"], int(record["training_seed"])) for record in records]
    if actual != expected:
        raise ValueError("training summary does not contain the expected dataset/seed models")
    loaded = []
    for record in records:
        path = output_dir / record["weights"]
        if not path.is_file():
            raise FileNotFoundError(f"missing student weights: {path}")
        if sha256(path) != record["weights_sha256"]:
            raise ValueError(f"student weights hash mismatch: {path}")
        if sha256(output_dir / record["dataset"] / "manifest.json") != record[
            "dataset_manifest_sha256"
        ]:
            raise ValueError(f"dataset manifest changed after training: {record['dataset']}")
        if dict(record["settings"]) != RECIPE_SETTINGS:
            raise ValueError(f"unexpected recorded settings for {record['dataset']}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if dict(checkpoint.get("settings", {})) != RECIPE_SETTINGS:
            raise ValueError(f"unexpected checkpoint settings: {path}")
        if checkpoint.get("dataset") != record["dataset"]:
            raise ValueError(f"checkpoint dataset mismatch: {path}")
        if int(checkpoint.get("training_seed", -1)) != int(record["training_seed"]):
            raise ValueError(f"checkpoint training seed mismatch: {path}")
        if checkpoint.get("model_sha256") != record["model_sha256"]:
            raise ValueError(f"checkpoint model hash mismatch: {path}")
        if checkpoint.get("dataset_manifest_sha256") != record["dataset_manifest_sha256"]:
            raise ValueError(f"checkpoint manifest hash mismatch: {path}")
        obs_mean, act_mean = checkpoint["obs_mean"], checkpoint["act_mean"]
        if len(obs_mean) != 17 or len(act_mean) != 7:
            raise ValueError(
                f"unexpected student dimensions: obs={len(obs_mean)}, act={len(act_mean)}"
            )
        policy = Student(
            len(obs_mean),
            len(act_mean),
            hidden_sizes=tuple(RECIPE_SETTINGS["hidden_sizes"]),
            activation=RECIPE_SETTINGS["activation"],
        ).cpu().eval()
        policy.load_state_dict(checkpoint["state_dict"])
        loaded.append({"record": dict(record), "policy": policy, "checkpoint": checkpoint})
    return loaded


@torch.inference_mode()
def decode_student_action(
    policy_net: torch.nn.Module,
    checkpoint: Mapping[str, Any],
    obs: np.ndarray,
    *,
    arm_ctrl: Sequence[int],
    grip_ctrl: int,
    nu: int,
    ctrl_range: np.ndarray,
) -> np.ndarray:
    obs_array = np.asarray(obs, dtype=np.float32)
    if obs_array.shape != (len(checkpoint["obs_mean"]),):
        raise ValueError(f"unexpected observation shape: {obs_array.shape}")
    x = (torch.from_numpy(obs_array) - checkpoint["obs_mean"]) / checkpoint["obs_std"]
    prediction = (policy_net(x) * checkpoint["act_std"] + checkpoint["act_mean"]).numpy()
    if prediction.shape != (7,) or len(checkpoint["act_mean"]) != 7:
        raise ValueError(f"unexpected action shape: {prediction.shape}")
    ctrl = np.zeros(int(nu), dtype=np.float64)
    ctrl[np.asarray(arm_ctrl, dtype=int)] = prediction[:6]
    ctrl[int(grip_ctrl)] = prediction[6]
    return np.clip(ctrl, ctrl_range[:, 0], ctrl_range[:, 1])


def make_student_policy(
    policy_net: torch.nn.Module,
    checkpoint: Mapping[str, Any],
    can_task_module: Any,
    arm_q: np.ndarray,
    arm_ctrl: Sequence[int],
    grip_ctrl: int,
    nu: int,
    ctrl_range: np.ndarray,
) -> Callable[[int, Any, Any, Any, dict[str, Any], Mapping[str, Any]], np.ndarray]:
    settings = checkpoint.get("settings", {})
    if not settings.get("absolute_action", False):
        raise ValueError("student policy requires absolute_action=True")
    if not settings.get("episode_time", False):
        raise ValueError("student policy requires episode_time=True")

    def policy(step, model, data, robot, scene, last):
        obs = can_task_module.observation(
            last["qpos"],
            last["gripper_opening_m"],
            last["can_pose"],
            scene["target_xy_m"],
            arm_q,
            step=step,
        )
        return decode_student_action(
            policy_net,
            checkpoint,
            obs,
            arm_ctrl=arm_ctrl,
            grip_ctrl=grip_ctrl,
            nu=nu,
            ctrl_range=ctrl_range,
        )

    return policy


def evaluate_locked_models(
    task: Task,
    can_task_module: Any,
    build_result: tuple[Any, Any, dict[str, Any], str],
    clean_manifest: Mapping[str, Any],
    locked_models: Sequence[Mapping[str, Any]],
    held_out_seeds: Sequence[int],
    output_dir: Path,
    scorer: Callable[..., Mapping[str, Any]],
    *,
    steps: int = STEPS,
    progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_dir = Path(output_dir)
    model, robot, properties, digest = build_result
    geometry_names = [model.geom(i).name for i in range(model.ngeom)]
    if list(clean_manifest["geometry_names"]) != geometry_names:
        raise ValueError("clean manifest geometry_names do not match the built model")
    arm_q, arm_ctrl, grip_ctrl = can_task_module.indices(clean_manifest)
    ctrl_range = np.asarray(model.actuator_ctrlrange, dtype=np.float64)
    nu = int(model.nu)
    begin = time.perf_counter()
    records = []
    for item in locked_models:
        record = item["record"]
        policy_net = item["policy"]
        checkpoint = item["checkpoint"]
        if record["model_sha256"] != digest or checkpoint["model_sha256"] != digest:
            raise ValueError(
                f"student model hash mismatch: {record['dataset']} seed {record['training_seed']}"
            )
        policy = make_student_policy(
            policy_net,
            checkpoint,
            can_task_module,
            arm_q,
            arm_ctrl,
            grip_ctrl,
            nu,
            ctrl_range,
        )
        start = time.perf_counter()
        folder = output_dir / "evaluation" / record["dataset"] / f"train_{record['training_seed']}"
        folder.mkdir(parents=True, exist_ok=True)
        episodes = []
        for seed in held_out_seeds:
            arrays, scene = rollout(
                task, policy, int(seed), steps=steps, build_result=build_result
            )
            verdict = scorer(arrays, geometry_names, scene)
            episodes.append(
                {
                    "seed": int(seed),
                    "scene": scene,
                    "success": bool(verdict["success"]),
                    "conditions": dict(verdict["conditions"]),
                    "values": dict(verdict["values"]),
                }
            )
        successes = sum(1 for episode in episodes if episode["success"])
        result = {
            "dataset": record["dataset"],
            "training_seed": int(record["training_seed"]),
            "weights_sha256": record["weights_sha256"],
            "model_sha256": digest,
            "episodes": episodes,
            "successes": successes,
            "trials": len(episodes),
            "success_rate": successes / len(episodes) if episodes else None,
            "wall_seconds": time.perf_counter() - start,
        }
        write_json(folder / "results.json", result)
        records.append(result)
        if progress:
            print(
                f"held-out {record['dataset']} seed {record['training_seed']}: "
                f"{successes}/{len(episodes)} in {result['wall_seconds']:.2f}s",
                flush=True,
            )
    summary = {
        "model_sha256": digest,
        "held_out_seeds": [int(seed) for seed in held_out_seeds],
        "control_steps": int(steps),
        "control_dt_s": float(task.control_dt),
        "episode_duration_s": float(steps * task.control_dt),
        "physics_dt_s": float(model.opt.timestep),
        "mujoco_version": str(mujoco.__version__),
        "models": records,
        "wall_seconds": time.perf_counter() - begin,
    }
    return records, summary


def aggregate_evaluation(
    model_results: Sequence[Mapping[str, Any]],
    *,
    datasets: Sequence[str] = DATASETS,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
    trials_per_model: int = HELD_OUT_SEED_COUNT,
) -> dict[str, Any]:
    rows = []
    expected_seeds = [int(seed) for seed in training_seeds]
    for name in datasets:
        models = [record for record in model_results if record["dataset"] == name]
        if len(models) != len(expected_seeds):
            raise ValueError(f"{name}: expected {len(expected_seeds)} models, got {len(models)}")
        if [int(record["training_seed"]) for record in models] != expected_seeds:
            raise ValueError(f"{name}: training seeds/order do not match {expected_seeds}")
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
        episodes = [episode for episode_list in episode_lists for episode in episode_list]
        if not episodes:
            raise ValueError(f"{name}: no episodes")
        condition_names = list(episodes[0]["conditions"])
        for episode in episodes:
            if list(episode["conditions"]) != condition_names:
                raise ValueError(f"{name}: inconsistent condition keys")
        seed_successes = []
        for record, episode_list in zip(models, episode_lists):
            seed_success = sum(1 for episode in episode_list if bool(episode["success"]))
            if "successes" in record and int(record["successes"]) != seed_success:
                raise ValueError(f"{name}: recorded successes count mismatch")
            seed_successes.append(seed_success)
        trials = len(episodes)
        successes = sum(seed_successes)
        seed_rates = [success / trials_per_model for success in seed_successes]
        condition_counts = {
            condition: sum(
                1 for episode in episodes if not bool(episode["conditions"][condition])
            )
            for condition in condition_names
        }
        combinations = Counter(
            ", ".join(
                condition for condition, ok in episode["conditions"].items() if not bool(ok)
            )
            for episode in episodes
            if not bool(episode["success"])
        )
        rows.append(
            {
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
        )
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


def render_wilson_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    all_degraded_gap_at_least_20pp: bool,
    training_seeds: Sequence[int] = TRAINING_SEEDS,
) -> str:
    seeds = [int(seed) for seed in training_seeds]
    lines = [
        "# AIRBOT can held-out closed-loop results",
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
    for row in rows:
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
        lines.append(
            f"| `{row['dataset']}` | {row['trials']} | {row['successes']} | "
            f"{seed_cells} | {100.0 * row['success_rate_mean']:.2f}% | "
            f"[{100.0 * low:.2f}%, {100.0 * high:.2f}%] | {gap_cell} | {gap_flag} |"
        )
    lines += [
        "",
        f"All degraded groups reach >= 20 pp gap: "
        f"**{'yes' if all_degraded_gap_at_least_20pp else 'no'}**.",
        "",
        "## Failed condition counts per group (conditions are not mutually exclusive)",
        "",
    ]
    condition_names = list(rows[0]["failed_condition_counts"]) if rows else []
    lines.append("| dataset | " + " | ".join(f"`{name}`" for name in condition_names) + " |")
    lines.append("|---|" + "---:|" * len(condition_names))
    for row in rows:
        counts = row["failed_condition_counts"]
        lines.append(
            f"| `{row['dataset']}` | "
            + " | ".join(f"{counts[name]}/{row['trials']}" for name in condition_names)
            + " |"
        )
    lines += ["", "Most common failure combinations:", ""]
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
    return "\n".join(lines) + "\n"


def source_hashes() -> dict[str, str]:
    paths = [
        HERE / "run_closed_loop.py",
        HERE / "task.py",
        HERE / "judge" / "judge.py",
        SCRIPTS_DIR / "collect.py",
        SCRIPTS_DIR / "degrade.py",
        SCRIPTS_DIR / "dataset.py",
        SCRIPTS_DIR / "episode.py",
        SCRIPTS_DIR / "evaluate.py",
        SCRIPTS_DIR / "frozen_judge.py",
        SCRIPTS_DIR / "train_student.py",
        SCRIPTS_DIR / "task.py",
        SKILLS_DIR / "asset-intake" / "scripts" / "simready_assets.py",
        SKILLS_DIR / "asset-intake" / "scripts" / "physics_gate.py",
        SKILLS_DIR / "airbot-play-g2" / "scripts" / "airbot_robot.py",
        SKILLS_DIR / "airbot-play-g2" / "scripts" / "airbot_mjcf.py",
    ]
    hashes = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            key = str(path.resolve().relative_to(SKILLS_DIR.resolve()))
        except ValueError:
            key = str(path)
        hashes[key] = sha256(path)
    return hashes


def dataset_manifest_info(folder: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "episodes": len(manifest["episodes"]),
        "manifest_sha256": sha256(Path(folder) / "manifest.json"),
    }


def run_closed_loop(
    asset_dir: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    total_start = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, Any] = {}

    # Validate training seeds before work. The held-out seed file is not read
    # until all 12 final student checkpoints have been trained and verified.
    train_seeds_path = HERE / TRAIN_SEEDS_FILE
    train_seeds = load_train_seeds(train_seeds_path)

    resolved_asset_dir = resolve_asset_dir(asset_dir)
    can_task = load_can_task_module()
    if tuple(can_task.FAILURE_TYPES) != FAILURE_TYPES:
        raise ValueError("airbot_can failure types do not match runner constants")
    judge_dir = HERE / "judge"
    judge_hashes_before = verify_frozen(judge_dir)
    scorer, scorer_hashes = can_task.make_scorer(judge_dir)
    judge_hashes_after = verify_frozen(judge_dir)
    if judge_hashes_before != judge_hashes_after or scorer_hashes != judge_hashes_after:
        raise ValueError("frozen judge hashes changed while importing")
    judge_hashes = dict(judge_hashes_after)

    task = can_task.make_task(resolved_asset_dir, judge_dir)
    build_result = task.build()
    model, robot, properties, model_sha = build_result

    stage_start = time.perf_counter()
    clean_dir = output_dir / "clean"
    clean_manifest = collect_clean_dataset(
        task, train_seeds, clean_dir, build_result, progress=progress
    )
    timings["collect_clean"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    clean_replay = verify_replay(
        model, clean_dir, clean_manifest, task.control_dt, label="clean"
    )
    timings["replay_clean"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    assert_no_task_labels(clean_dir, clean_manifest)
    clean_labels = write_dataset_labels(clean_dir, clean_manifest, scorer, judge_hashes)
    timings["labels_clean"] = time.perf_counter() - stage_start

    degrade_timings: dict[str, Any] = {}
    stage_start = time.perf_counter()
    noise30_dir = output_dir / "noise30"
    noise_manifest = write_noise_dataset(
        clean_dir, noise30_dir, fraction=NOISE_FRACTION, rng_tag=NOISE_RNG_TAG
    )
    degrade_timings["noise30"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    subset25_dir = output_dir / "subset25"
    subset_manifest = write_subset_dataset(
        clean_dir,
        subset25_dir,
        count=SUBSET_COUNT,
        selection_seed=SUBSET_SELECTION_SEED,
        variant="subset25",
    )
    degrade_timings["subset25"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    failure_plan = failure_seed_plan(train_seeds)
    failures_dir = output_dir / "failures"
    failures_manifest, failure_labels, failure_replay = build_failures_dataset(
        task,
        can_task,
        train_seeds,
        clean_dir,
        clean_manifest,
        failures_dir,
        output_dir,
        build_result,
        scorer,
        judge_hashes,
        plan=failure_plan,
    )
    degrade_timings["failures"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    assert_no_task_labels(failures_dir, failures_manifest)
    mixed_dir = output_dir / "mixed_fail"
    mixed_manifest, mixed_labels = build_mixed_dataset(
        clean_dir, failures_dir, mixed_dir, scorer, judge_hashes
    )
    degrade_timings["mixed_fail"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    for name, folder, manifest in (
        ("noise30", noise30_dir, noise_manifest),
        ("subset25", subset25_dir, subset_manifest),
        ("mixed_fail", mixed_dir, mixed_manifest),
    ):
        assert_no_task_labels(folder, manifest)
    degrade_timings["label_separation_scan"] = time.perf_counter() - stage_start

    episode_counts = {
        "clean": len(clean_manifest["episodes"]),
        "noise30": len(noise_manifest["episodes"]),
        "subset25": len(subset_manifest["episodes"]),
        "failures": len(failures_manifest["episodes"]),
        "mixed_fail": len(mixed_manifest["episodes"]),
    }
    if episode_counts != {
        "clean": len(train_seeds),
        "noise30": len(train_seeds),
        "subset25": SUBSET_COUNT,
        "failures": FAILURE_COUNT,
        "mixed_fail": len(train_seeds),
    }:
        raise ValueError(f"unexpected dataset episode counts: {episode_counts}")
    mixed_reference_check = {
        "expected_from_d1_reference": {"successes": 140, "failures": 60},
        "actual": {
            "successes": mixed_labels["successes"],
            "failures": mixed_labels["failures"],
        },
        "matches": mixed_labels["successes"] == 140 and mixed_labels["failures"] == 60,
    }

    student_data = {
        "judge_sha256": judge_hashes,
        "mix_seed": MIX_SEED,
        "train_seeds_sha256": sha256(train_seeds_path),
        "failure_plan": [
            {"seed": int(seed), "failure_type": kind} for seed, kind in failure_plan
        ],
        "failure_type_counts": dict(Counter(kind for _, kind in failure_plan)),
        "replay": {"clean": clean_replay, "failures": failure_replay},
        "clean_labels": clean_labels,
        "failure_labels": failure_labels,
        "mixed_fail_labels": mixed_labels,
        "mixed_reference_check": mixed_reference_check,
        "datasets": {
            "clean": dataset_manifest_info(clean_dir, clean_manifest),
            "noise30": dataset_manifest_info(noise30_dir, noise_manifest),
            "subset25": dataset_manifest_info(subset25_dir, subset_manifest),
            "failures": dataset_manifest_info(failures_dir, failures_manifest),
            "mixed_fail": dataset_manifest_info(mixed_dir, mixed_manifest),
        },
    }
    write_json(output_dir / "student_data.json", student_data)

    stage_start = time.perf_counter()
    training_summary = train_students(
        output_dir,
        can_task,
        train_seeds,
        datasets=DATASETS,
        training_seeds=TRAINING_SEEDS,
        settings=RECIPE_SETTINGS,
        dataset_folders={name: output_dir / name for name in DATASETS},
        progress=progress,
    )
    timings["training"] = time.perf_counter() - stage_start
    training_summary_path = output_dir / "student_training.json"

    # Lock and verify all 12 final checkpoints before reading held-out seeds.
    locked_models = load_locked_models(training_summary, output_dir)
    for item in locked_models:
        if item["record"]["model_sha256"] != model_sha or item["checkpoint"]["model_sha256"] != model_sha:
            raise ValueError("student checkpoint model hash does not match the built scene")

    held_out_seeds_path = HERE / HELD_OUT_SEEDS_FILE
    held_out_seeds = load_held_out_seeds(held_out_seeds_path, train_seeds=train_seeds)
    held_out_seeds_sha = sha256(held_out_seeds_path)

    stage_start = time.perf_counter()
    evaluation_records, evaluation_summary = evaluate_locked_models(
        task,
        can_task,
        build_result,
        clean_manifest,
        locked_models,
        held_out_seeds,
        output_dir,
        scorer,
        progress=progress,
    )
    timings["evaluation"] = time.perf_counter() - stage_start

    aggregation = aggregate_evaluation(evaluation_records)
    rows = aggregation["rows"]
    all_met = aggregation["all_degraded_gap_at_least_20pp"]
    evaluation_summary["judge_sha256"] = judge_hashes
    evaluation_summary["held_out_seeds_sha256"] = held_out_seeds_sha
    evaluation_summary["training_summary_sha256"] = sha256(training_summary_path)
    evaluation_summary["held_out_rows"] = rows
    evaluation_summary["all_degraded_gap_at_least_20pp"] = all_met
    evaluation_path = output_dir / "student_evaluation.json"
    write_json(evaluation_path, evaluation_summary)

    table_path = output_dir / "wilson_table.md"
    table_markdown = render_wilson_table(
        rows, all_degraded_gap_at_least_20pp=all_met
    )
    table_path.write_text(table_markdown, encoding="utf-8")

    dataset_info = {
        "clean": {
            **dataset_manifest_info(clean_dir, clean_manifest),
            "labels": clean_labels,
            "replay": clean_replay,
        },
        "noise30": dataset_manifest_info(noise30_dir, noise_manifest),
        "subset25": {
            **dataset_manifest_info(subset25_dir, subset_manifest),
            "selection_seed": SUBSET_SELECTION_SEED,
        },
        "failures": {
            **dataset_manifest_info(failures_dir, failures_manifest),
            "labels": failure_labels,
            "replay": failure_replay,
            "failure_type_counts": failures_manifest["failure_type_counts"],
        },
        "mixed_fail": {
            **dataset_manifest_info(mixed_dir, mixed_manifest),
            "labels": mixed_labels,
            "failure_fraction": mixed_manifest["failure_fraction"],
            "mixed_reference_check": mixed_reference_check,
        },
    }
    student_rates = {row["dataset"]: row["success_rate_mean"] for row in rows}
    total_seconds = time.perf_counter() - total_start
    provenance = {
        "judge_sha256": judge_hashes,
        "judge_frozen_sha256": sha256(judge_dir / "FROZEN.sha256"),
        "model_sha256": model_sha,
        "train_seeds_sha256": sha256(train_seeds_path),
        "held_out_seeds_sha256": held_out_seeds_sha,
        "asset_dir": str(resolved_asset_dir),
        "asset_properties_sha256": sha256(resolved_asset_dir / "properties.json"),
        "dataset_manifest_sha256": {
            "clean": dataset_info["clean"]["manifest_sha256"],
            "noise30": dataset_info["noise30"]["manifest_sha256"],
            "subset25": dataset_info["subset25"]["manifest_sha256"],
            "failures": dataset_info["failures"]["manifest_sha256"],
            "mixed_fail": dataset_info["mixed_fail"]["manifest_sha256"],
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
            "degradation": degrade_timings,
            "total": total_seconds,
        },
    }
    results = {
        "schema": "foundry.airbot_can.closed_loop.v1",
        "task": task.name,
        "expert_success_rate": clean_labels["success_rate"],
        "expert_successes": clean_labels["successes"],
        "demonstration_count": len(clean_manifest["episodes"]),
        "replay_pass_rate": clean_replay["pass_rate"],
        "student_held_out_success_rate": student_rates,
        "all_degraded_gap_at_least_20pp": all_met,
        "held_out_rows": rows,
        "datasets": dataset_info,
        "training": {
            "settings": dict(RECIPE_SETTINGS),
            "training_seeds": list(TRAINING_SEEDS),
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
                        "model_sha256",
                        "dataset_manifest_sha256",
                        "normalized_train_mse",
                        "wall_seconds",
                    )
                }
                for record in training_summary["models"]
            ],
        },
        "evaluation": {
            "summary_path": str(evaluation_path),
            "summary_sha256": sha256(evaluation_path),
            "held_out_trials_per_model": HELD_OUT_SEED_COUNT,
            "model_count": len(evaluation_records),
            "held_out_seeds_sha256": held_out_seeds_sha,
            "wall_seconds": evaluation_summary["wall_seconds"],
        },
        "wilson_table_path": str(table_path),
        "student_data_path": str(output_dir / "student_data.json"),
        "student_data_sha256": sha256(output_dir / "student_data.json"),
        "provenance": provenance,
    }
    write_json(output_dir / "results.json", results)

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
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=None,
        help=(
            "SimReady can MJCF folder (properties.json + can.xml/model.xml); "
            "default resolves or prepares the asset-intake cache"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output folder (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_closed_loop(asset_dir=args.asset_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
