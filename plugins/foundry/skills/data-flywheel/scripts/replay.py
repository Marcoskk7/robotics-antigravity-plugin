"""Shared dynamics replay for robomimic-HDF5 demos (single implementation).

The judge wrapper, the student data loader, the exporters and the replay
admission check all go through :func:`replay_demo`. It restores
``states[0]``, executes only the stored ``actions`` and compares the full
``mjSTATE_INTEGRATION`` vector after every control step against
``states[t + 1]`` (and ``final_state`` after the last step). Any asset or
build change therefore shows up as a state mismatch within a few steps;
there is no model hash.

The returned ``arrays`` dict has the same keys and values as the former
per-episode npz files (minus the dropped ``model_sha256`` scalar), so task
``observe``/``actions``/``facts`` hooks and frozen judges are unchanged.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

from dataset import STATE_SPEC, list_demos, read_demo, read_meta, state_layout
from task import Task, default_pack

DEFAULT_THRESHOLD = 1e-12
CONTROL_RATIO_REL_TOL = 1e-9
SIMULATION_TIME_REL_TOL = 1e-7
SIMULATION_TIME_ABS_TOL = 1e-9
RenderFn = Callable[[Any, Any, int], None]


def compose_renders(*callbacks: RenderFn | None) -> RenderFn | None:
    """Combine multiple replay ``render(model, data, step)`` callbacks in order.

    ``begin_episode(ep_meta)`` (renderer appearance hook) is forwarded to every
    callback that defines it.
    """
    active = tuple(cb for cb in callbacks if cb is not None)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def _combined(model: Any, data: Any, step: int) -> None:
        for cb in active:
            cb(model, data, step)

    def _begin_episode(ep_meta: Mapping[str, Any]) -> None:
        for cb in active:
            hook = getattr(cb, "begin_episode", None)
            if callable(hook):
                hook(ep_meta)

    _combined.begin_episode = _begin_episode  # type: ignore[attr-defined]
    return _combined


class ReplayError(ValueError):
    """A demo cannot be replayed exactly with the current task build."""

    def __init__(self, reason: str, *, step: int | None = None, error: float | None = None):
        detail = reason if step is None else f"{reason} at step {step} (error={error})"
        super().__init__(detail)
        self.reason, self.step, self.error = reason, step, error


def integration_state(model: Any, data: Any) -> np.ndarray:
    state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC), dtype=np.float64)
    mujoco.mj_getState(model, data, state, STATE_SPEC)
    return state


def control_substeps(
    control_dt: float,
    physics_dt: float,
    *,
    rel_tol: float = CONTROL_RATIO_REL_TOL,
) -> int:
    """Return exact integer physics substeps per control step, or raise ValueError.

    Prevents silent rounding when ``control_dt`` is not a positive integer
    multiple of ``physics_dt`` (which would otherwise pass collect/replay
    comparison while advancing simulation time at a different rate than declared).
    """
    if (
        isinstance(control_dt, (bool, np.bool_))
        or isinstance(physics_dt, (bool, np.bool_))
        or not isinstance(control_dt, (int, float, np.floating, np.integer))
        or not isinstance(physics_dt, (int, float, np.floating, np.integer))
    ):
        raise ValueError(
            f"control_dt ({control_dt!r}) and physics_dt ({physics_dt!r}) must be positive finite numbers"
        )
    try:
        cdt, pdt = float(control_dt), float(physics_dt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"control_dt ({control_dt!r}) and physics_dt ({physics_dt!r}) must be positive finite numbers"
        ) from exc
    if not (math.isfinite(cdt) and cdt > 0.0 and math.isfinite(pdt) and pdt > 0.0):
        raise ValueError(
            f"control_dt ({control_dt!r}) and physics_dt ({physics_dt!r}) must be positive finite numbers"
        )
    raw = cdt / pdt
    if not math.isfinite(raw):
        raise ValueError(
            f"control_dt ({cdt}) / physics_dt ({pdt}) overflows finite ratio"
        )
    ratio = round(raw)
    if ratio < 1 or not math.isclose(ratio * pdt, cdt, rel_tol=rel_tol, abs_tol=0.0):
        raise ValueError(
            f"control_dt ({cdt}) must be a positive integer multiple of physics_dt ({pdt}); "
            f"got ratio={raw}"
        )
    return int(ratio)


def control_ratio(task: Task, model: Any) -> int:
    return control_substeps(task.control_dt, float(model.opt.timestep))


def assemble_arrays(
    task: Task,
    records: Sequence[Mapping[str, Any]],
    *,
    actions: np.ndarray,
    phase_ids: np.ndarray,
    phase_names: Sequence[str],
    expert: Mapping[str, np.ndarray],
    initial_qpos: np.ndarray,
    initial_qvel: np.ndarray,
    initial_state: np.ndarray,
    seed: int,
    data: Any,
    scene: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Build the per-episode task array dict (shared by collect and replay)."""
    arrays = dict(task.pack(list(records)) if task.pack else default_pack(list(records)))
    arrays["ctrl"] = np.asarray(actions, dtype=np.float64)
    arrays["phase_id"] = np.asarray(phase_ids, dtype=np.int64)
    arrays["phase_name"] = np.asarray([phase_names[int(i)] for i in phase_ids])
    arrays["initial_qpos"] = initial_qpos
    arrays["initial_qvel"] = initial_qvel
    arrays["initial_integration_state"] = initial_state
    arrays["seed"] = np.asarray(seed)
    for key, value in expert.items():
        if key == "phase_id":
            continue
        if key in arrays:
            raise ValueError(f"expert extra field collides with state field: {key}")
        arrays[key] = np.asarray(value)
    if task.initial_arrays is not None:
        for key, value in task.initial_arrays(data, scene).items():
            arrays[key] = np.asarray(value)
    for key, value in arrays.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"{seed}: non-finite value in {key}")
    return arrays


def check_compatible(task: Task, model: Any, meta: Mapping[str, Any], width: int) -> None:
    """Structural checks before replay (no hashes)."""
    if meta.get("mujoco_version") != mujoco.__version__:
        raise ReplayError(
            f"mujoco_version_mismatch: dataset {meta.get('mujoco_version')} vs {mujoco.__version__}"
        )
    if meta.get("task") != task.name:
        raise ReplayError(f"task_mismatch: dataset {meta.get('task')!r} vs {task.name!r}")
    if dict(meta.get("asset_revisions", {})) != dict(task.asset_revisions):
        raise ReplayError("asset_revisions_mismatch")
    if int(meta.get("state_spec", -1)) != int(STATE_SPEC):
        raise ReplayError("state_spec_mismatch")
    if meta.get("state_layout") != state_layout(model):
        raise ReplayError("state_layout_mismatch")
    if meta.get("dimensions") != [model.nq, model.nv, model.nu]:
        raise ReplayError("dimension_mismatch")
    if width != mujoco.mj_stateSize(model, STATE_SPEC):
        raise ReplayError("state_width_mismatch")
    try:
        control_ratio(task, model)
    except ValueError as exc:
        raise ReplayError(f"non_integer_control_ratio: {exc}") from exc
    meta_pdt, meta_cdt = meta.get("physics_dt_s"), meta.get("control_dt_s")
    if (
        isinstance(meta_pdt, (bool, np.bool_))
        or isinstance(meta_cdt, (bool, np.bool_))
        or not isinstance(meta_pdt, (int, float, np.floating, np.integer))
        or not isinstance(meta_cdt, (int, float, np.floating, np.integer))
    ):
        raise ReplayError("timestep_mismatch")
    try:
        meta_pdt_f, meta_cdt_f = float(meta_pdt), float(meta_cdt)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReplayError("timestep_mismatch") from exc
    if meta_pdt_f != float(model.opt.timestep) or meta_cdt_f != float(task.control_dt):
        raise ReplayError("timestep_mismatch")


def _check_step(state: np.ndarray, expected: np.ndarray, step: int, threshold: float) -> float:
    if not np.isfinite(state).all():
        raise ReplayError("nonfinite_replay", step=step)
    error = float(np.max(np.abs(state - expected))) if state.size else 0.0
    if not error < threshold:
        raise ReplayError("state_error_exceeds_threshold", step=step, error=error)
    return error


def replay_demo(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    demo: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    render: RenderFn | None = None,
    actions: np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Replay one demo; return ``(arrays, report)`` or raise :class:`ReplayError`.

    ``render(model, data, t)`` is called once per control step before
    ``actions[t]`` is applied. ``actions`` overrides the stored actions (e.g.
    float32 values read back from an export); the stepwise state comparison
    is then skipped and ``report["max_qpos_error_vs_states"]`` is returned.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite positive number")
    model, robot, _ = build_result
    states = np.asarray(demo["states"], dtype=np.float64)
    check_compatible(task, model, meta, states.shape[1])
    strict = actions is None
    executed = np.asarray(demo["actions"] if strict else actions, dtype=np.float64)
    if executed.shape != (len(states), model.nu):
        raise ReplayError(f"action_shape_mismatch: {executed.shape}")
    ep_meta = demo["ep_meta"]
    if render is not None:
        hook = getattr(render, "begin_episode", None)
        if callable(hook):
            hook(ep_meta)
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, states[0], STATE_SPEC)
    mujoco.mj_forward(model, data)
    initial_time = float(data.time)
    if not math.isfinite(initial_time):
        raise ReplayError("simulation_time_drift", step=0)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    records = [dict(task.state(model, data, robot))]
    ratio = control_ratio(task, model)
    max_error = 0.0
    qpos_layout = next(item for item in meta["state_layout"] if item[0] == "QPOS")
    qpos_slice = slice(qpos_layout[1], qpos_layout[1] + qpos_layout[2])
    for index, ctrl in enumerate(executed):
        if render is not None:
            render(model, data, index)
        data.ctrl[:] = ctrl
        for _ in range(ratio):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        expected_elapsed = (index + 1) * float(task.control_dt)
        elapsed = float(data.time) - initial_time
        time_error = abs(elapsed - expected_elapsed)
        time_tol = max(
            SIMULATION_TIME_ABS_TOL,
            SIMULATION_TIME_REL_TOL * expected_elapsed,
        )
        if not (math.isfinite(data.time) and math.isfinite(time_error) and time_error <= time_tol):
            raise ReplayError(
                "simulation_time_drift",
                step=index + 1,
                error=time_error if math.isfinite(time_error) else None,
            )
        expected = states[index + 1] if index + 1 < len(states) else demo["final_state"]
        if strict:
            max_error = max(
                max_error, _check_step(integration_state(model, data), expected, index + 1, threshold)
            )
        else:
            max_error = max(max_error, float(np.max(np.abs(data.qpos - expected[qpos_slice]))))
        records.append(dict(task.state(model, data, robot)))
    arrays = assemble_arrays(
        task,
        records,
        actions=executed,
        phase_ids=demo["expert"]["phase_id"],
        phase_names=ep_meta["phase_names"],
        expert=demo["expert"],
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        initial_state=states[0],
        seed=int(ep_meta["seed"]),
        data=data,
        scene=ep_meta["scene"],
    )
    key = "max_error" if strict else "max_qpos_error_vs_states"
    return arrays, {"accepted": True, "reason": "ok", "steps_compared": len(executed), key: max_error}


def replay_file(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    path: Path,
    name: str,
    meta: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Read + replay one demo by name; returns ``(arrays, report, demo)``."""
    meta = meta if meta is not None else read_meta(path)
    demo = read_demo(path, name)
    arrays, report = replay_demo(task, build_result, demo, meta, **kwargs)
    return arrays, report, demo


def verify_dataset_replay(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    path: Path,
    *,
    filter_key: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Replay every demo; summarise accepted/rejected counts (does not raise)."""
    meta = read_meta(path)
    names = list_demos(path, filter_key)
    if not names:
        raise ValueError(f"{path}: no demos to replay")
    max_error, rejections = 0.0, []
    for name in names:
        try:
            _, report, _ = replay_file(task, build_result, path, name, meta, threshold=threshold)
        except ReplayError as exc:
            rejections.append({"demo": name, "reason": exc.reason, "step": exc.step, "error": exc.error})
            continue
        max_error = max(max_error, report["max_error"])
    accepted = len(names) - len(rejections)
    return {
        "episodes": len(names),
        "accepted": accepted,
        "rejected": len(rejections),
        "pass_rate": accepted / len(names),
        "max_error": max_error,
        "rejections": rejections,
    }


def generic_state_obs(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> np.ndarray:
    """Task-agnostic observation: full ``qpos`` and ``qvel`` before each action."""
    return np.concatenate([arrays["qpos"][:-1], arrays["qvel"][:-1]], axis=1)


def raw_actions(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> np.ndarray:
    """Task-agnostic action: the raw executed ``ctrl`` (no normalization)."""
    return arrays["ctrl"]


class CameraRecorder:
    """Render callback for :func:`replay_demo` collecting ``uint8 (N, H, W, 3)`` frames.

    Frames come from :func:`renderers.make_renderer` (``renderer="auto"``:
    mjrf, then blender, then mujoco) or from a caller-supplied duck-typed
    renderer object.  ``begin_episode(ep_meta)`` forwards the demo's metadata so
    renderers can apply the episode's appearance.  Raises instead of skipping
    when a camera is missing or rendering fails (headless servers need
    ``MUJOCO_GL=egl`` or ``osmesa`` for the ``mujoco`` backend).
    """

    def __init__(
        self,
        model: Any,
        cameras: Sequence[str],
        height: int = 224,
        width: int = 224,
        *,
        renderer: Any = "auto",
        appearance: Any = "default",
        **options: Any,
    ):
        if not cameras:
            raise ValueError("at least one camera is required")
        for name in cameras:
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
                raise ValueError(f"camera {name!r} not found in the model")
        self.cameras, self.height, self.width = tuple(cameras), int(height), int(width)
        if isinstance(renderer, str):
            from renderers import make_renderer

            self.renderer = make_renderer(
                model, self.cameras, self.height, self.width,
                renderer=renderer, appearance=appearance, **options,
            )
            self.renderer_name = getattr(self.renderer, "name", renderer)
        else:
            self.renderer = renderer
            self.renderer_name = getattr(renderer, "name", type(renderer).__name__)
        self.frames: dict[str, list[np.ndarray]] = {name: [] for name in self.cameras}

    def begin_episode(self, ep_meta: Mapping[str, Any]) -> None:
        hook = getattr(self.renderer, "begin_episode", None)
        if callable(hook):
            hook(ep_meta)

    def __call__(self, model: Any, data: Any, step: int) -> None:
        for name in self.cameras:
            self.renderer.update_scene(data, camera=name)
            self.frames[name].append(np.asarray(self.renderer.render(), dtype=np.uint8).copy())

    def take(self) -> dict[str, np.ndarray]:
        """Return stacked frames and reset the buffers for the next demo."""
        frames = {name: np.stack(values).astype(np.uint8) for name, values in self.frames.items()}
        self.frames = {name: [] for name in self.cameras}
        return frames

    def close(self) -> None:
        close = getattr(self.renderer, "close", None)
        if callable(close):
            close()


def camera_info(model: Any, cameras: Sequence[str], height: int, width: int) -> dict[str, Any]:
    """Pinhole intrinsics (from ``cam_fovy``) and fixed-frame extrinsics per camera."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    info = {}
    for name in cameras:
        cam = model.camera(name)
        fovy = float(model.cam_fovy[cam.id])
        focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
        info[name] = {
            "height": int(height),
            "width": int(width),
            "fovy_deg": fovy,
            "intrinsics": [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            "parent_body": model.body(int(model.cam_bodyid[cam.id])).name,
            "pos_in_parent": model.cam_pos[cam.id].tolist(),
            "quat_in_parent_wxyz": model.cam_quat[cam.id].tolist(),
            "initial_world_pos": data.cam_xpos[cam.id].tolist(),
            "initial_world_rotation": data.cam_xmat[cam.id].reshape(3, 3).tolist(),
            "convention": "MuJoCo camera frame: -z forward, +y up",
        }
    return info
