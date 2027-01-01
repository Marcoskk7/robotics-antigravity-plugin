"""Export a ``foundry.robomimic_hdf5.v1`` dataset to a local LeRobot v3.0 dataset.

Every demo is re-simulated with ``replay.replay_demo`` (exact, stepwise
checked) and the task cameras are rendered during that same replay. The
LeRobot dataset gets:

* ``observation.state`` / ``action`` (float32) from ``obs_fn`` / ``act_fn``;
* ``observation.images.<camera>`` video features (default: the task's
  declared cameras, 224x224);
* the natural-language ``instruction`` as each frame's ``task``;
* side files under ``meta/`` that LeRobot does not read:
  ``foundry_manifest.json`` (provenance + per-episode demo/seed list) and,
  when a labels sidecar is given, ``foundry_labels.json``.

The source HDF5 is never modified. No rewards/dones, no action normalization.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from dataset import ACTION_LABELS, list_demos, read_meta, write_json
from replay import CameraRecorder, camera_info, generic_state_obs, raw_actions, replay_file
from task import Task

PROVENANCE_SCHEMA = "foundry.lerobot_export.v2"
DEFAULT_REPO_ID = "foundry/dataset"
DEFAULT_IMAGE_SIZE = (224, 224)
ArrayFn = Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray]


def _as_float32_matrix(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{label} must be a 2D (frames, dim) array, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{label} must be non-empty, got shape {array.shape}")
    if not (np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer)):
        raise ValueError(f"{label} must be numeric, got dtype {array.dtype}")
    values = array.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite values")
    return values


def _fps(meta: Mapping[str, Any]) -> tuple[float, int]:
    control_dt_s = meta.get("control_dt_s")
    if not isinstance(control_dt_s, (int, float)) or isinstance(control_dt_s, bool) or not (
        math.isfinite(control_dt_s) and control_dt_s > 0
    ):
        raise ValueError(f"invalid control_dt_s: {control_dt_s!r}")
    raw_fps = 1.0 / control_dt_s
    fps = round(raw_fps)
    if fps <= 0 or not math.isclose(raw_fps, fps, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"control_dt_s={control_dt_s} gives non-integer fps={raw_fps}; "
            "LeRobot requires a positive integer fps"
        )
    return float(control_dt_s), int(fps)


def _instruction(meta: Mapping[str, Any]) -> str:
    value = meta.get("instruction")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source dataset has no foundry_meta.instruction; refusing to export")
    return value


def _load_labels(path: Path | None, names: Sequence[str]) -> dict[str, dict[str, Any]] | None:
    if path is None:
        return None
    entries = json.loads(Path(path).read_text())["episodes"]
    by_demo = {entry["demo"]: entry for entry in entries}
    missing = [name for name in names if name not in by_demo]
    if missing:
        raise ValueError(f"labels sidecar has no entry for demos {missing[:5]}")
    return by_demo


def _episode_record(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    path: Path,
    name: str,
    meta: Mapping[str, Any],
    obs_fn: ArrayFn,
    act_fn: ArrayFn,
    action_label: str | None,
    recorder: CameraRecorder | None,
) -> dict[str, Any]:
    arrays, _, demo = replay_file(task, build_result, path, name, meta, render=recorder)
    seed = int(demo["ep_meta"]["seed"])
    obs = _as_float32_matrix(obs_fn(arrays, meta), f"episode {seed} observation")
    if action_label is not None:
        arrays = dict(arrays, ctrl=demo[ACTION_LABELS][action_label])
    act = _as_float32_matrix(act_fn(arrays, meta), f"episode {seed} action")
    if len(obs) != len(act):
        raise ValueError(
            f"episode {seed}: observation length {len(obs)} does not match action length {len(act)}"
        )
    images = recorder.take() if recorder is not None else {}
    for camera, frames in images.items():
        if len(frames) != len(obs):
            raise ValueError(f"episode {seed}: {camera} has {len(frames)} frames for {len(obs)} steps")
    return {"demo": name, "seed": seed, "obs": obs, "act": act, "images": images}


def _features(obs_dim: int, act_dim: int, cameras: Sequence[str], size: tuple[int, int]) -> dict[str, Any]:
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [obs_dim], "names": None},
        "action": {"dtype": "float32", "shape": [act_dim], "names": None},
    }
    for camera in cameras:
        features[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": [size[0], size[1], 3],
            "names": ["height", "width", "channels"],
        }
    return features


def _check_dims(record: Mapping[str, Any], obs_dim: int, act_dim: int) -> None:
    if record["obs"].shape[1] != obs_dim:
        raise ValueError(
            f"episode {record['seed']}: observation dimension {record['obs'].shape[1]} "
            f"does not match episode 0 dimension {obs_dim}"
        )
    if record["act"].shape[1] != act_dim:
        raise ValueError(
            f"episode {record['seed']}: action dimension {record['act'].shape[1]} "
            f"does not match episode 0 dimension {act_dim}"
        )


def _add_episode(dataset: LeRobotDataset, record: Mapping[str, Any], instruction: str) -> None:
    for frame in range(len(record["obs"])):
        item = {
            "observation.state": record["obs"][frame],
            "action": record["act"][frame],
            "task": instruction,
        }
        for camera, frames in record["images"].items():
            item[f"observation.images.{camera}"] = frames[frame]
        dataset.add_frame(item)
    dataset.save_episode()


def _discard(dataset: LeRobotDataset | None, output: Path) -> None:
    """Close LeRobot's open writers (they flush on close) and remove ``output``."""
    if dataset is not None:
        try:
            dataset.finalize()
        except Exception:  # noqa: BLE001 - best effort; the directory is removed next
            pass
    shutil.rmtree(output, ignore_errors=True)


def export_lerobot(
    path: Path,
    task: Task,
    output: Path,
    *,
    obs_fn: ArrayFn = generic_state_obs,
    act_fn: ArrayFn = raw_actions,
    build_result: tuple[Any, Any, dict[str, Any]] | None = None,
    filter_key: str | None = None,
    action_label: str | None = None,
    labels_path: Path | None = None,
    cameras: Sequence[str] | None = None,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    repo_id: str = DEFAULT_REPO_ID,
    robot_type: str | None = None,
    renderer: str = "auto",
) -> dict[str, Any]:
    """Export ``path`` (one HDF5 dataset) to a LeRobot v3.0 folder at ``output``.

    ``cameras=None`` uses ``task.cameras``; ``cameras=()`` exports state/action
    only. ``renderer`` selects the image backend: ``"auto"`` (default: mjrf,
    then blender, then mujoco), ``"mjrf"``, ``"blender"`` or ``"mujoco"``; see
    ``renderers.py``. Returns the provenance dict written to
    ``meta/foundry_manifest.json``.
    """
    path, output = Path(path), Path(output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not callable(obs_fn) or not callable(act_fn):
        raise TypeError("obs_fn and act_fn must be callable")
    meta = read_meta(path)
    instruction = _instruction(meta)
    control_dt_s, fps = _fps(meta)
    names = list_demos(path, filter_key)
    if not names:
        raise ValueError(f"{path}: no demos to export")
    labels = _load_labels(labels_path, names)
    build_result = build_result or task.build()
    cameras = tuple(task.cameras if cameras is None else cameras)
    model = build_result[0]
    recorder = CameraRecorder(model, cameras, *image_size, renderer=renderer) if cameras else None
    dataset = None
    episodes: list[dict[str, Any]] = []
    try:
        for index, name in enumerate(names):
            record = _episode_record(
                task, build_result, path, name, meta, obs_fn, act_fn, action_label, recorder
            )
            if dataset is None:
                obs_dim, act_dim = record["obs"].shape[1], record["act"].shape[1]
                features = _features(obs_dim, act_dim, cameras, image_size)
                dataset = LeRobotDataset.create(
                    repo_id=repo_id,
                    fps=fps,
                    features={k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()},
                    root=output,
                    robot_type=robot_type,
                    use_videos=bool(cameras),
                )
            _check_dims(record, obs_dim, act_dim)
            _add_episode(dataset, record, instruction)
            episodes.append(
                {
                    "episode_index": index,
                    "demo": name,
                    "seed": record["seed"],
                    "frames": int(len(record["obs"])),
                    "instruction": instruction,
                }
            )
        dataset.finalize()
    except BaseException:
        _discard(dataset, output)
        raise
    finally:
        if recorder is not None:
            recorder.close()

    provenance: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": meta["task"],
        "instruction": instruction,
        "source_file": path.name,
        "source_schema": meta["schema"],
        "filter_key": filter_key,
        "action_label": action_label,
        "asset_revisions": meta["asset_revisions"],
        "mujoco_version": meta["mujoco_version"],
        "fps": fps,
        "control_dt_s": control_dt_s,
        "robot_type": robot_type,
        "features": features,
        "cameras": camera_info(model, cameras, *image_size) if cameras else {},
        "renderer": recorder.renderer_name if recorder else None,
        "total_episodes": len(episodes),
        "total_frames": sum(item["frames"] for item in episodes),
        "episodes": episodes,
        "exporter": {
            "script": Path(__file__).name,
            "lerobot_version": importlib.metadata.version("lerobot"),
            "lerobot_codebase_version": CODEBASE_VERSION,
            "mujoco_version": mujoco.__version__,
            "numpy_version": np.__version__,
        },
    }
    write_json(output / "meta" / "foundry_manifest.json", provenance)
    if labels is not None:
        write_json(output / "meta" / "foundry_labels.json", _labels_payload(path, labels, episodes))
    return provenance


def _labels_payload(
    path: Path, labels: Mapping[str, Mapping[str, Any]], episodes: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    rows = []
    for item in episodes:
        label = labels[item["demo"]]
        if int(label["seed"]) != int(item["seed"]):
            raise ValueError(f"labels sidecar seed mismatch for {item['demo']}")
        row = {
            "episode_index": item["episode_index"],
            "demo": item["demo"],
            "seed": item["seed"],
            "success": bool(label["success"]),
            "conditions": dict(label["conditions"]),
        }
        if label.get("failure_type") is not None:
            row["failure_type"] = label["failure_type"]
        rows.append(row)
    return {
        "note": "judge labels; not LeRobot features and not used for training by default",
        "source_file": path.name,
        "episodes": rows,
    }
