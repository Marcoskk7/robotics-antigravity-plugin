"""Full-observation robomimic export (pure-MuJoCo analogue of ``dataset_states_to_obs.py``).

Reads a ``foundry.robomimic_hdf5.v1`` base file, re-simulates every demo with
``replay.replay_demo`` (dynamics replay with stepwise state checks, stricter
than robomimic's per-frame ``reset_to(states[t])``) and writes a new HDF5:

* same demo names, ``states``/``actions``/``final_state``/``action_labels``/
  ``expert`` and all attrs copied, ``mask/`` copied;
* ``obs/state`` (``obs_fn``, default full qpos+qvel) and
  ``obs/<camera>_image`` ``uint8 (N, H, W, 3)`` for each task camera;
* optional ``next_obs/`` (the observation after each action);
* ``demo.attrs["camera_info"]`` (intrinsics/extrinsics JSON) and
  ``data.attrs["foundry_export"]``.

No ``rewards``/``dones`` and no action normalization (D2): robomimic training
can normalize actions via ``train.action_config[...]["normalization"]``.
robomimic itself is never imported (D5).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from dataset import list_demos, read_meta
from replay import CameraRecorder, camera_info, generic_state_obs, replay_file
from task import Task

ArrayFn = Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray]
DEFAULT_IMAGE_SIZE = (224, 224)
_IMAGE_COMPRESSION: dict[str, Any] = {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _next_state(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    """Full qpos+qvel after each action (``next_obs/state`` for the generic obs)."""
    return np.concatenate([arrays["qpos"][1:], arrays["qvel"][1:]], axis=1)


def _write_demo(
    out: h5py.File,
    src: h5py.Group,
    name: str,
    obs: Mapping[str, np.ndarray],
    next_obs: Mapping[str, np.ndarray] | None,
    cam_info: Mapping[str, Any],
) -> None:
    group = out["data"].create_group(name, track_order=True)
    for attr, value in src.attrs.items():
        group.attrs[attr] = value
    for child in src.keys():
        src.file.copy(src[child], group, name=child)
    if cam_info:
        group.attrs["camera_info"] = json.dumps(cam_info)
    for section, values in (("obs", obs), ("next_obs", next_obs)):
        if values is None:
            continue
        target = group.create_group(section, track_order=True)
        for key, value in values.items():
            kwargs = _IMAGE_COMPRESSION if value.dtype == np.uint8 else {"compression": "gzip"}
            target.create_dataset(key, data=value, **kwargs)


def export_robomimic_obs(
    path: Path,
    task: Task,
    output: Path,
    *,
    obs_fn: ArrayFn = generic_state_obs,
    build_result: tuple[Any, Any, dict[str, Any]] | None = None,
    filter_key: str | None = None,
    cameras: Sequence[str] | None = None,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    include_next_obs: bool = False,
    renderer: str = "auto",
) -> dict[str, Any]:
    """Write a robomimic observation dataset for ``path`` to ``output`` (new file).

    ``include_next_obs`` is only supported with the default ``obs_fn``.
    ``renderer`` selects the image backend (``"auto"``: mjrf, then blender,
    then mujoco; see ``renderers.py``).
    """
    path, output = Path(path), Path(output)
    if include_next_obs and obs_fn is not generic_state_obs:
        raise ValueError("include_next_obs requires the default generic_state_obs")
    if output.exists():
        raise FileExistsError(f"output file already exists: {output}")
    meta = read_meta(path)
    if not isinstance(meta.get("instruction"), str) or not meta["instruction"].strip():
        raise ValueError("source dataset has no foundry_meta.instruction; refusing to export")
    names = list_demos(path, filter_key)
    build_result = build_result or task.build()
    cameras = tuple(task.cameras if cameras is None else cameras)
    model = build_result[0]
    recorder = CameraRecorder(model, cameras, *image_size, renderer=renderer) if cameras else None
    cam_info = camera_info(model, cameras, *image_size) if cameras else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with h5py.File(path, "r") as src, h5py.File(output, "w-", track_order=True) as out:
            data = out.create_group("data", track_order=True)
            for attr, value in src["data"].attrs.items():
                data.attrs[attr] = value
            total = 0
            for name in names:
                arrays, _, _ = replay_file(task, build_result, path, name, meta, render=recorder)
                obs = {"state": np.asarray(obs_fn(arrays, meta))}
                images = recorder.take() if recorder is not None else {}
                for camera, frames in images.items():
                    obs[f"{camera}_image"] = frames
                next_obs = None
                if include_next_obs:
                    next_obs = {"state": _next_state(arrays)}
                    for camera, frames in images.items():
                        next_obs[f"{camera}_image"] = np.concatenate([frames[1:], frames[-1:]])
                _write_demo(out, src["data"][name], name, obs, next_obs, cam_info)
                total += int(src["data"][name].attrs["num_samples"])
            data.attrs["total"] = total
            if "mask" in src:
                src.copy("mask", out)
                if filter_key is not None:
                    _restrict_masks(out, set(names))
            provenance = {
                "source_file": path.name,
                "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "exporter": Path(__file__).name,
                "filter_key": filter_key,
                "obs_keys": sorted(obs),
                "image_size": list(image_size),
                "renderer": recorder.renderer_name if recorder else None,
                "replay": "dynamics replay with per-step integration-state check",
            }
            data.attrs["foundry_export"] = json.dumps(provenance)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    finally:
        if recorder is not None:
            recorder.close()
    return provenance


def _restrict_masks(out: h5py.File, kept: set[str]) -> None:
    for key in list(out["mask"].keys()):
        values = [item for item in out[f"mask/{key}"][()] if item.decode() in kept]
        del out[f"mask/{key}"]
        out["mask"].create_dataset(key, data=np.array(values, dtype="S"))
