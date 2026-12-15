"""Task-agnostic demonstration collection with replay-verifiable episodes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np

from dataset import episode_stem, sha256, write_json
from episode import integration_state, model_hash
from task import ExpertStep, Task, default_pack


def collect_episode(
    task: Task,
    seed: int,
    folder: Path,
    *,
    build_result: tuple[Any, Any, dict[str, Any], str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Roll out the task expert for one seed and write an episode to ``folder``."""
    model, robot, properties, model_hash = build_result or task.build()
    begin = time.perf_counter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data, scene = task.initialize(model, robot, properties, seed)

    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    initial_state = integration_state(model, data)
    states: list[dict[str, Any]] = [dict(task.state(model, data, robot))]
    controls: list[np.ndarray] = []
    phase_names: list[str] = []
    phase_ids: list[int] = []
    extras: dict[str, list[Any]] = {}
    phase_id = 0
    previous_phase: str | None = None
    for step in task.expert(model, data, robot, properties, scene):
        if not isinstance(step, ExpertStep):
            step = ExpertStep(*step)
        ctrl = np.asarray(step.ctrl, dtype=np.float64)
        if ctrl.shape != data.ctrl.shape:
            raise ValueError(f"ctrl shape mismatch: {ctrl.shape} != {data.ctrl.shape}")
        data.ctrl[:] = ctrl
        controls.append(data.ctrl.copy())
        if step.name != previous_phase:
            if previous_phase is not None:
                phase_id += 1
            previous_phase = step.name
        phase_names.append(step.name)
        phase_ids.append(phase_id)
        if step.extra:
            for key, value in step.extra.items():
                extras.setdefault(key, []).append(np.asarray(value, dtype=np.float64))
        for _ in range(round(task.control_dt / model.opt.timestep)):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        states.append(dict(task.state(model, data, robot)))
    if not controls:
        raise ValueError("expert produced no control steps")

    arrays = dict(task.pack(states) if task.pack else default_pack(states))
    arrays["ctrl"] = np.asarray(controls, dtype=np.float64)
    arrays["phase_id"] = np.asarray(phase_ids, dtype=np.int64)
    arrays["phase_name"] = np.asarray(phase_names)
    arrays["initial_qpos"] = initial_qpos
    arrays["initial_qvel"] = initial_qvel
    arrays["initial_integration_state"] = initial_state
    arrays["seed"] = np.asarray(seed)
    arrays["model_sha256"] = np.asarray(model_hash)
    for key, values in extras.items():
        if key in arrays:
            raise ValueError(f"expert extra field collides with state field: {key}")
        arrays[key] = np.asarray(values)
    if task.initial_arrays is not None:
        for key, value in task.initial_arrays(data, scene).items():
            arrays[key] = np.asarray(value)
    for key, value in arrays.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"{seed}: non-finite value in {key}")

    path = folder / f"{episode_stem(seed)}.npz"
    np.savez_compressed(path, **arrays)
    facts = dict(task.facts(arrays, scene)) if task.facts is not None else {}
    write_json(folder / f"{episode_stem(seed)}.facts.json", facts)

    phase_order: list[str] = []
    for name in phase_names:
        if not phase_order or phase_order[-1] != name:
            phase_order.append(name)
    meta: dict[str, Any] = {
        "seed": int(seed),
        "npz": path.name,
        "npz_sha256": sha256(path),
        "facts": f"{episode_stem(seed)}.facts.json",
        "model_sha256": model_hash,
        "scene": scene,
        "control_dt_s": task.control_dt,
        "physics_dt_s": float(model.opt.timestep),
        "steps": len(controls),
        "wall_seconds": time.perf_counter() - begin,
        "phase_names": phase_order,
        "integration_state_type": int(mujoco.mjtState.mjSTATE_INTEGRATION),
    }
    if "ik_residual" in arrays:
        meta["max_ik_residual"] = float(np.max(arrays["ik_residual"]))
    write_json(folder / f"{episode_stem(seed)}.json", meta)
    return meta, facts


def collect_dataset(
    task: Task,
    seeds: Iterable[int],
    folder: Path,
    *,
    build_result: tuple[Any, Any, dict[str, Any], str] | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Collect one dataset folder over ``seeds`` and write its manifest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    build_result = build_result or task.build()
    model, robot, _, digest = build_result
    records = []
    begin = time.perf_counter()
    for seed in seeds:
        meta, _ = collect_episode(task, int(seed), folder, build_result=build_result)
        records.append(meta)
        if progress:
            print(seed, "seconds", round(meta["wall_seconds"], 2), flush=True)
    extras = dict(task.manifest_extras(model, robot)) if task.manifest_extras is not None else {}
    manifest: dict[str, Any] = {
        "schema": task.schema,
        "task": task.name,
        "model_sha256": digest,
        "episodes": records,
        "total_seconds": time.perf_counter() - begin,
        "actuator_names": [model.actuator(i).name for i in range(model.nu)],
        "geometry_names": [model.geom(i).name for i in range(model.ngeom)],
        "qpos_joints": [
            {
                "name": model.joint(i).name,
                "qpos_address": int(model.jnt_qposadr[i]),
                "dof_address": int(model.jnt_dofadr[i]),
            }
            for i in range(model.njnt)
        ],
        "ctrl_range": model.actuator_ctrlrange.tolist(),
        **extras,
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def replay_dataset_episode(
    model: Any,
    folder: Path,
    entry: dict[str, Any],
    control_dt: float,
    threshold: float = 1e-12,
) -> dict[str, Any]:
    """Replay an episode from its initial integration state using only ``ctrl``."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite positive number")
    folder = Path(folder)
    path = folder / entry["npz"]
    if sha256(path) != entry["npz_sha256"]:
        raise ValueError(f"episode hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    if model_hash(model) != entry["model_sha256"]:
        return {"accepted": False, "reason": "model_hash_mismatch", "max_error": None}
    if str(arrays["model_sha256"].item()) != entry["model_sha256"]:
        return {"accepted": False, "reason": "model_hash_mismatch", "max_error": None}
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, arrays["initial_integration_state"], state_spec)
    mujoco.mj_forward(model, data)
    max_error = 0.0
    ratio = round(control_dt / model.opt.timestep)
    for index, ctrl in enumerate(arrays["ctrl"]):
        data.ctrl[:] = ctrl
        for _ in range(ratio):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        error = max(
            float(np.max(np.abs(data.qpos - arrays["qpos"][index + 1]))),
            float(np.max(np.abs(data.qvel - arrays["qvel"][index + 1]))),
        )
        max_error = max(max_error, error)
        if error >= threshold:
            return {
                "accepted": False,
                "reason": "state_error_exceeds_threshold",
                "first_error_step": index + 1,
                "max_error": max_error,
            }
    return {"accepted": max_error < threshold, "reason": "ok", "max_error": max_error}
