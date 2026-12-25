"""Task-agnostic demonstration collection into robomimic-style HDF5 files."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import mujoco
import numpy as np

from dataset import ENV_TYPE, STATE_SPEC, create_file, demo_name, state_layout, write_demo
from replay import assemble_arrays, control_ratio, integration_state
from task import ExpertStep, Task

BuildResult = tuple[Any, Any, dict[str, Any]]


def require_instruction(task: Task) -> str:
    instruction = getattr(task, "instruction", None)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f"task {task.name!r} must define a non-empty instruction")
    return instruction


MODEL_XML_KEY = "model_xml"


def model_xml(properties: Mapping[str, Any]) -> str:
    """MJCF description of the scene (D1: descriptive only, never used to rebuild).

    Tasks put ``MjSpec.to_xml()`` under ``properties["model_xml"]`` in ``build()``.
    """
    return str(properties.get(MODEL_XML_KEY, ""))


def dataset_meta(task: Task, build_result: BuildResult) -> dict[str, Any]:
    """``data.attrs["foundry_meta"]`` content for ``task`` and its built model."""
    model, robot, _ = build_result
    control_ratio(task, model)
    extras = dict(task.manifest_extras(model, robot)) if task.manifest_extras is not None else {}
    return {
        "task": task.name,
        "instruction": require_instruction(task),
        "cameras": list(task.cameras),
        "asset_revisions": dict(task.asset_revisions),
        "mujoco_version": mujoco.__version__,
        "state_spec": int(STATE_SPEC),
        "state_layout": state_layout(model),
        "dimensions": [model.nq, model.nv, model.nu],
        "control_dt_s": float(task.control_dt),
        "physics_dt_s": float(model.opt.timestep),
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
        "manifest_extras": extras,
    }


def env_args(task: Task, build_result: BuildResult) -> dict[str, Any]:
    _, _, properties = build_result
    return {
        "env_name": task.name,
        "type": ENV_TYPE,
        "env_type": ENV_TYPE,
        "env_kwargs": {
            "instruction": require_instruction(task),
            "control_dt_s": float(task.control_dt),
            "build_properties": {k: v for k, v in properties.items() if k != MODEL_XML_KEY},
            "asset_revisions": dict(task.asset_revisions),
        },
    }


def _run_expert(task: Task, model: Any, data: Any, robot: Any, properties: Any, scene: Any):
    records = [dict(task.state(model, data, robot))]
    states, controls, phase_ids, phase_runs = [], [], [], []
    extras: dict[str, list[Any]] = {}
    ratio = control_ratio(task, model)
    for step in task.expert(model, data, robot, properties, scene):
        if not isinstance(step, ExpertStep):
            step = ExpertStep(*step)
        ctrl = np.asarray(step.ctrl, dtype=np.float64)
        if ctrl.shape != data.ctrl.shape:
            raise ValueError(f"ctrl shape mismatch: {ctrl.shape} != {data.ctrl.shape}")
        states.append(integration_state(model, data))
        data.ctrl[:] = ctrl
        controls.append(data.ctrl.copy())
        if not phase_runs or phase_runs[-1] != step.name:
            phase_runs.append(step.name)
        phase_ids.append(len(phase_runs) - 1)
        for key, value in (step.extra or {}).items():
            extras.setdefault(key, []).append(np.asarray(value, dtype=np.float64))
        for _ in range(ratio):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        records.append(dict(task.state(model, data, robot)))
    if not controls:
        raise ValueError("expert produced no control steps")
    expert = {"phase_id": np.asarray(phase_ids, dtype=np.int64)}
    for key, values in extras.items():
        if key == "phase_id":
            raise ValueError("expert extra field 'phase_id' is reserved")
        expert[key] = np.asarray(values)
    return records, np.asarray(states), np.asarray(controls), phase_runs, expert


def collect_episode(
    task: Task,
    seed: int,
    file: Any,
    name: str,
    *,
    build_result: BuildResult,
    ep_extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Roll out the expert for ``seed`` and write demo ``name`` into open ``file``."""
    model, robot, properties = build_result
    begin = time.perf_counter()
    data, scene = task.initialize(model, robot, properties, seed)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    records, states, controls, phase_runs, expert = _run_expert(
        task, model, data, robot, properties, scene
    )
    final_state = integration_state(model, data)
    arrays = assemble_arrays(
        task, records, actions=controls, phase_ids=expert["phase_id"], phase_names=phase_runs,
        expert=expert, initial_qpos=initial_qpos, initial_qvel=initial_qvel,
        initial_state=states[0], seed=seed, data=data, scene=scene,
    )
    facts = dict(task.facts(arrays, scene)) if task.facts is not None else {}
    ep_meta: dict[str, Any] = {
        "seed": int(seed),
        "scene": scene,
        "phase_names": phase_runs,
        "wall_seconds": time.perf_counter() - begin,
        "facts": facts,
        **dict(ep_extra or {}),
    }
    if "ik_residual" in expert:
        ep_meta["max_ik_residual"] = float(np.max(expert["ik_residual"]))
    write_demo(
        file, name, states=states, final_state=final_state, actions=controls,
        ep_meta=ep_meta, model_file=model_xml(properties), expert=expert,
    )
    return {"demo": name, **ep_meta, "num_samples": len(controls)}, arrays


def collect_dataset(
    task: Task,
    seeds: Iterable[int],
    path: Path,
    *,
    build_result: BuildResult | None = None,
    progress: bool = False,
    ep_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect one HDF5 dataset over ``seeds`` (``demo_i`` in seed order)."""
    require_instruction(task)
    build_result = build_result or task.build()
    begin = time.perf_counter()
    meta = dataset_meta(task, build_result)
    episodes = []
    with create_file(Path(path), env_args=env_args(task, build_result), meta=meta) as file:
        for index, seed in enumerate(seeds):
            entry, _ = collect_episode(
                task, int(seed), file, demo_name(index), build_result=build_result, ep_extra=ep_extra
            )
            episodes.append(entry)
            if progress:
                print(seed, "seconds", round(entry["wall_seconds"], 2), flush=True)
    return {**meta, "path": str(path), "episodes": episodes, "total_seconds": time.perf_counter() - begin}
