"""Student dataset loading, fixed BC training, checkpoint locking and evaluation."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np
import torch

import closed_loop_common as common
from dataset import read_meta, write_json
from evaluate import rollout
from frozen_judge import sha256
from train_student import Student, load_dataset, normalize, save_checkpoint, train
from task import Task

BuildResult = tuple[Any, Any, dict[str, Any]]


def dataset_source(name: str) -> dict[str, Any]:
    """Map a student dataset name to its HDF5 file + filter key / action label."""
    sources = {
        "clean": {"file": "clean.hdf5"},
        "noise30": {"file": "clean.hdf5", "action_label": "noise30"},
        "subset25": {"file": "clean.hdf5", "filter_key": "subset25"},
        "mixed_fail": {"file": "mixed_fail.hdf5"},
    }
    if name not in sources:
        raise ValueError(f"unknown dataset: {name}")
    return {"filter_key": None, "action_label": None, **sources[name]}


def load_student_dataset(
    path: Path,
    can_task_module: Any,
    *,
    task: Task,
    build_result: BuildResult,
    expected_episodes: int,
    train_seeds: Sequence[int],
    filter_key: str | None = None,
    action_label: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = Path(path)
    arm_q, _, _ = can_task_module.indices(read_meta(path))
    label = path.name if filter_key is None and action_label is None else f"{path.name}[{filter_key or action_label}]"

    def obs_fn(arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> np.ndarray:
        if arrays["ctrl"].shape[0] != common.STEPS or arrays["qpos"].shape[0] != common.STEPS + 1:
            raise ValueError(
                f"{label}: episode length must be {common.STEPS} control steps and "
                f"{common.STEPS + 1} states"
            )
        return can_task_module.observe(
            arrays, manifest, episode_time=True, arm_indices=arm_q
        )

    def act_fn(arrays: Mapping[str, np.ndarray], manifest: Mapping[str, Any]) -> np.ndarray:
        return can_task_module.actions(arrays, manifest, absolute=True)

    observations, actions, meta = load_dataset(
        path,
        obs_fn,
        act_fn,
        task=task,
        build_result=build_result,
        filter_key=filter_key,
        action_label=action_label,
        expected_episodes=expected_episodes,
        allowed_seeds=[int(seed) for seed in train_seeds],
    )
    expected_transitions = expected_episodes * common.STEPS
    if observations.shape != (expected_transitions, 17):
        raise ValueError(f"{label}: unexpected observation shape {observations.shape}")
    if actions.shape != (expected_transitions, 7):
        raise ValueError(f"{label}: unexpected action shape {actions.shape}")
    return observations, actions, meta


def configure_torch_determinism() -> None:
    torch.set_num_threads(int(common.RECIPE_SETTINGS["cpu_threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as exc:
        message = str(exc).lower()
        if "interop threads" not in message and "parallel work" not in message:
            raise
    torch.use_deterministic_algorithms(True)


def _load_normalized_training_data(
    output_dir: Path,
    can_task_module: Any,
    name: str,
    train_seeds: Sequence[int],
    settings: Mapping[str, Any],
    *,
    task: Task,
    build_result: BuildResult,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    dict[str, Any],
    float,
]:
    load_start = time.perf_counter()
    source = dataset_source(name)
    observations, actions, meta = load_student_dataset(
        Path(output_dir) / source["file"],
        can_task_module,
        task=task,
        build_result=build_result,
        expected_episodes=common.expected_dataset_episodes(name, len(train_seeds)),
        train_seeds=train_seeds,
        filter_key=source["filter_key"],
        action_label=source["action_label"],
    )
    x, obs_mean, obs_std = normalize(observations, settings["obs_std_floor"])
    y, act_mean, act_std = normalize(actions)
    stats = {
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
    }
    return x, y, stats, meta, time.perf_counter() - load_start


def _train_one_model(
    output_dir: Path,
    name: str,
    seed: int,
    x: torch.Tensor,
    y: torch.Tensor,
    stats: Mapping[str, torch.Tensor],
    settings: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    start = time.perf_counter()
    model, metrics = train("bc", x, y, stats, settings, int(seed))
    student_folder = output_dir / "students" / name
    source = dataset_source(name)
    checkpoint_path = save_checkpoint(
        model,
        stats,
        settings,
        student_folder,
        int(seed),
        dataset=name,
        asset_revisions=dict(meta["asset_revisions"]),
        dataset_source=source,
        dataset_demos=list(meta["selected_demos"]),
    )
    wall_seconds = time.perf_counter() - start
    record = {
        "dataset": name,
        "training_seed": int(seed),
        "episodes": len(meta["selected_demos"]),
        "transitions": int(len(x)),
        "settings": dict(settings),
        "asset_revisions": dict(meta["asset_revisions"]),
        "dataset_source": source,
        "dataset_demos": list(meta["selected_demos"]),
        "weights": str(checkpoint_path.relative_to(output_dir)),
        "weights_sha256": sha256(checkpoint_path),
        "normalized_train_mse_by_action": metrics["normalized_train_mse_by_action"],
        "normalized_train_mse": metrics["normalized_train_mse"],
        "wall_seconds": wall_seconds,
    }
    write_json(student_folder / f"seed_{seed}.json", record)
    return record


def _training_summary(
    datasets: Sequence[str],
    training_seeds: Sequence[int],
    records: Sequence[Mapping[str, Any]],
    load_seconds: Mapping[str, float],
    settings: Mapping[str, Any],
    begin: float,
) -> dict[str, Any]:
    return {
        "settings": dict(settings),
        "training_seeds": [int(seed) for seed in training_seeds],
        "datasets": list(datasets),
        "models": list(records),
        "load_seconds": dict(load_seconds),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "wall_seconds": time.perf_counter() - begin,
    }


def train_students(
    output_dir: Path,
    can_task_module: Any,
    train_seeds: Sequence[int],
    *,
    task: Task,
    build_result: BuildResult,
    datasets: Sequence[str] = common.DATASETS,
    training_seeds: Sequence[int] = common.TRAINING_SEEDS,
    settings: Mapping[str, Any] = common.RECIPE_SETTINGS,
    progress: bool = True,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    configure_torch_determinism()
    begin = time.perf_counter()
    records = []
    load_seconds: dict[str, float] = {}
    for name in datasets:
        x, y, stats, meta, elapsed = _load_normalized_training_data(
            output_dir, can_task_module, name, train_seeds, settings,
            task=task, build_result=build_result,
        )
        load_seconds[name] = elapsed
        for seed in training_seeds:
            record = _train_one_model(
                output_dir, name, seed, x, y, stats, settings, meta
            )
            records.append(record)
            if progress:
                print(
                    f"trained {name} seed {seed}: "
                    f"mse={record['normalized_train_mse']:.6f} in "
                    f"{record['wall_seconds']:.2f}s",
                    flush=True,
                )
    summary = _training_summary(
        datasets, training_seeds, records, load_seconds, settings, begin
    )
    write_json(output_dir / "student_training.json", summary)
    return summary


def _verify_locked_order(
    records: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
    training_seeds: Sequence[int],
) -> None:
    expected = [(name, int(seed)) for name in datasets for seed in training_seeds]
    actual = [(record["dataset"], int(record["training_seed"])) for record in records]
    if actual != expected:
        raise ValueError("training summary does not contain the expected dataset/seed models")


def _verify_checkpoint_file(
    path: Path, record: Mapping[str, Any], output_dir: Path
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing student weights: {path}")
    if sha256(path) != record["weights_sha256"]:
        raise ValueError(f"student weights hash mismatch: {path}")
    if record["dataset_source"] != dataset_source(record["dataset"]):
        raise ValueError(f"unexpected dataset source for {record['dataset']}")
    if dict(record["settings"]) != common.RECIPE_SETTINGS:
        raise ValueError(f"unexpected recorded settings for {record['dataset']}")


def _load_verified_checkpoint(path: Path, record: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if dict(checkpoint.get("settings", {})) != common.RECIPE_SETTINGS:
        raise ValueError(f"unexpected checkpoint settings: {path}")
    if checkpoint.get("dataset") != record["dataset"]:
        raise ValueError(f"checkpoint dataset mismatch: {path}")
    if int(checkpoint.get("training_seed", -1)) != int(record["training_seed"]):
        raise ValueError(f"checkpoint training seed mismatch: {path}")
    if checkpoint.get("asset_revisions") != record["asset_revisions"]:
        raise ValueError(f"checkpoint asset revisions mismatch: {path}")
    if checkpoint.get("dataset_demos") != record["dataset_demos"]:
        raise ValueError(f"checkpoint dataset demos mismatch: {path}")
    obs_mean, act_mean = checkpoint["obs_mean"], checkpoint["act_mean"]
    if len(obs_mean) != 17 or len(act_mean) != 7:
        raise ValueError(
            f"unexpected student dimensions: obs={len(obs_mean)}, act={len(act_mean)}"
        )
    return checkpoint


def _build_student_net(checkpoint: Mapping[str, Any]) -> Student:
    policy = Student(
        len(checkpoint["obs_mean"]),
        len(checkpoint["act_mean"]),
        hidden_sizes=tuple(common.RECIPE_SETTINGS["hidden_sizes"]),
        activation=common.RECIPE_SETTINGS["activation"],
    ).cpu().eval()
    policy.load_state_dict(checkpoint["state_dict"])
    return policy


def load_locked_models(
    training_summary: Mapping[str, Any],
    output_dir: Path,
    *,
    datasets: Sequence[str] = common.DATASETS,
    training_seeds: Sequence[int] = common.TRAINING_SEEDS,
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    records = list(training_summary["models"])
    _verify_locked_order(records, datasets, training_seeds)
    loaded = []
    for record in records:
        path = output_dir / record["weights"]
        _verify_checkpoint_file(path, record, output_dir)
        checkpoint = _load_verified_checkpoint(path, record)
        policy = _build_student_net(checkpoint)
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


def _evaluation_setup(
    task: Task,
    can_task_module: Any,
    build_result: BuildResult,
    clean_meta: Mapping[str, Any],
    held_out_seeds: Sequence[int],
    scorer: Callable[..., Mapping[str, Any]],
    steps: int,
) -> dict[str, Any]:
    model = build_result[0]
    geometry_names = [model.geom(i).name for i in range(model.ngeom)]
    if list(clean_meta["geometry_names"]) != geometry_names:
        raise ValueError("clean dataset geometry_names do not match the built model")
    arm_q, arm_ctrl, grip_ctrl = can_task_module.indices(clean_meta)
    return {
        "task": task,
        "can_task_module": can_task_module,
        "build_result": build_result,
        "geometry_names": geometry_names,
        "arm_q": arm_q,
        "arm_ctrl": arm_ctrl,
        "grip_ctrl": grip_ctrl,
        "ctrl_range": np.asarray(model.actuator_ctrlrange, dtype=np.float64),
        "nu": int(model.nu),
        "asset_revisions": dict(task.asset_revisions),
        "steps": steps,
        "scorer": scorer,
        "held_out_seeds": [int(seed) for seed in held_out_seeds],
        "model": model,
    }


def _rollout_verdict(
    setup: Mapping[str, Any], policy: Callable[..., np.ndarray], seed: int
) -> dict[str, Any]:
    arrays, scene = rollout(
        setup["task"],
        policy,
        int(seed),
        steps=setup["steps"],
        build_result=setup["build_result"],
    )
    verdict = setup["scorer"](arrays, setup["geometry_names"], scene)
    return {
        "seed": int(seed),
        "scene": scene,
        "success": bool(verdict["success"]),
        "conditions": dict(verdict["conditions"]),
        "values": dict(verdict["values"]),
    }


def _evaluate_one_model(
    setup: Mapping[str, Any],
    item: Mapping[str, Any],
    output_dir: Path,
    progress: bool,
) -> dict[str, Any]:
    record = item["record"]
    policy_net = item["policy"]
    checkpoint = item["checkpoint"]
    if record["asset_revisions"] != setup["asset_revisions"] or (
        checkpoint["asset_revisions"] != setup["asset_revisions"]
    ):
        raise ValueError(
            f"student asset revisions mismatch: {record['dataset']} seed {record['training_seed']}"
        )
    policy = make_student_policy(
        policy_net,
        checkpoint,
        setup["can_task_module"],
        setup["arm_q"],
        setup["arm_ctrl"],
        setup["grip_ctrl"],
        setup["nu"],
        setup["ctrl_range"],
    )
    start = time.perf_counter()
    folder = output_dir / "evaluation" / record["dataset"] / f"train_{record['training_seed']}"
    folder.mkdir(parents=True, exist_ok=True)
    episodes = [_rollout_verdict(setup, policy, seed) for seed in setup["held_out_seeds"]]
    successes = sum(1 for episode in episodes if episode["success"])
    result = {
        "dataset": record["dataset"],
        "training_seed": int(record["training_seed"]),
        "weights_sha256": record["weights_sha256"],
        "asset_revisions": setup["asset_revisions"],
        "episodes": episodes,
        "successes": successes,
        "trials": len(episodes),
        "success_rate": successes / len(episodes) if episodes else None,
        "wall_seconds": time.perf_counter() - start,
    }
    write_json(folder / "results.json", result)
    if progress:
        print(
            f"held-out {record['dataset']} seed {record['training_seed']}: "
            f"{successes}/{len(episodes)} in {result['wall_seconds']:.2f}s",
            flush=True,
        )
    return result


def _evaluation_summary(
    setup: Mapping[str, Any], records: Sequence[Mapping[str, Any]], begin: float
) -> dict[str, Any]:
    task = setup["task"]
    model = setup["model"]
    return {
        "asset_revisions": setup["asset_revisions"],
        "held_out_seeds": list(setup["held_out_seeds"]),
        "control_steps": int(setup["steps"]),
        "control_dt_s": float(task.control_dt),
        "episode_duration_s": float(setup["steps"] * task.control_dt),
        "physics_dt_s": float(model.opt.timestep),
        "mujoco_version": str(mujoco.__version__),
        "models": list(records),
        "wall_seconds": time.perf_counter() - begin,
    }


def evaluate_locked_models(
    task: Task,
    can_task_module: Any,
    build_result: BuildResult,
    clean_meta: Mapping[str, Any],
    locked_models: Sequence[Mapping[str, Any]],
    held_out_seeds: Sequence[int],
    output_dir: Path,
    scorer: Callable[..., Mapping[str, Any]],
    *,
    steps: int = common.STEPS,
    progress: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output_dir = Path(output_dir)
    setup = _evaluation_setup(
        task, can_task_module, build_result, clean_meta, held_out_seeds, scorer, steps
    )
    begin = time.perf_counter()
    records = [
        _evaluate_one_model(setup, item, output_dir, progress) for item in locked_models
    ]
    summary = _evaluation_summary(setup, records, begin)
    return records, summary
