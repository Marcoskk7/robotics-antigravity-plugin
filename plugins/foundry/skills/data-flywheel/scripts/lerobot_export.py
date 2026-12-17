"""Export a ``foundry.dataset.v1`` folder to a local LeRobot v3.0 dataset."""

from __future__ import annotations

import importlib.metadata
import math
import shutil
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from dataset import read_episode, read_manifest, sha256, write_json

PROVENANCE_SCHEMA = "foundry.lerobot_export.v1"
SOURCE_SCHEMA = "foundry.dataset.v1"
DEFAULT_REPO_ID = "foundry/dataset"
_SCRIPT_PATH = Path(__file__).resolve()


def _load_manifest(folder: Path) -> tuple[dict[str, Any], str]:
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing foundry manifest: {manifest_path}")
    digest = sha256(manifest_path)
    manifest = read_manifest(folder)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    if manifest.get("schema") != SOURCE_SCHEMA:
        raise ValueError(
            f"unsupported dataset schema: {manifest.get('schema')!r} "
            f"(expected {SOURCE_SCHEMA!r})"
        )
    for key in ("task", "model_sha256"):
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"manifest missing non-empty {key!r}")
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest must contain a non-empty 'episodes' list")
    return manifest, digest


def _validate_manifest(manifest: Mapping[str, Any]) -> tuple[float, int]:
    episodes = manifest["episodes"]
    seen_seeds: set[int] = set()
    timing: list[float] = []
    for index, entry in enumerate(episodes):
        if not isinstance(entry, dict):
            raise ValueError(f"episode {index} metadata must be an object")
        seed = entry.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"episode {index} has invalid seed: {seed!r}")
        if seed in seen_seeds:
            raise ValueError(f"duplicate episode seed: {seed}")
        seen_seeds.add(seed)
        for key in ("npz", "npz_sha256", "model_sha256"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f"episode {seed} missing non-empty {key!r}")
        if entry["model_sha256"] != manifest["model_sha256"]:
            raise ValueError(
                f"episode {seed} model_sha256 does not match manifest model_sha256"
            )
        dt = entry.get("control_dt_s")
        if (
            not isinstance(dt, (int, float))
            or isinstance(dt, bool)
            or not math.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError(f"episode {seed} has invalid control_dt_s: {dt!r}")
        timing.append(float(dt))
    control_dt_s = timing[0]
    for index, dt in enumerate(timing[1:], 1):
        if not math.isclose(dt, control_dt_s, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"inconsistent control_dt_s/fps: episode 0 has {control_dt_s}, "
                f"episode {index} has {dt}"
            )
    raw_fps = 1.0 / control_dt_s
    fps = round(raw_fps)
    if fps <= 0 or not math.isclose(raw_fps, fps, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"control_dt_s={control_dt_s} gives non-integer fps={raw_fps}; "
            "LeRobot requires a positive integer fps"
        )
    return control_dt_s, int(fps)


def _as_float32_matrix(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(
            f"{label} must be a 2D (frames, dim) array, got shape {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{label} must be non-empty, got shape {array.shape}")
    if not (
        np.issubdtype(array.dtype, np.floating)
        or np.issubdtype(array.dtype, np.integer)
    ):
        raise ValueError(f"{label} must be numeric, got dtype {array.dtype}")
    values = array.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite values")
    return values


def _load_episode_arrays(
    folder: Path,
    manifest: Mapping[str, Any],
    obs_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
    act_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
) -> tuple[list[dict[str, Any]], int, int]:
    records: list[dict[str, Any]] = []
    obs_dim: int | None = None
    act_dim: int | None = None
    for entry in manifest["episodes"]:
        seed = int(entry["seed"])
        arrays = read_episode(folder, entry)
        obs = _as_float32_matrix(
            obs_fn(arrays, manifest), f"episode {seed} observation"
        )
        act = _as_float32_matrix(
            act_fn(arrays, manifest), f"episode {seed} action"
        )
        if len(obs) != len(act):
            raise ValueError(
                f"episode {seed}: observation length {len(obs)} does not match "
                f"action length {len(act)}"
            )
        if obs_dim is None:
            obs_dim, act_dim = obs.shape[1], act.shape[1]
        if obs.shape[1] != obs_dim:
            raise ValueError(
                f"episode {seed}: observation dimension {obs.shape[1]} does not "
                f"match episode 0 dimension {obs_dim}"
            )
        if act.shape[1] != act_dim:
            raise ValueError(
                f"episode {seed}: action dimension {act.shape[1]} does not "
                f"match episode 0 dimension {act_dim}"
            )
        records.append({"entry": entry, "obs": obs, "act": act})
    assert obs_dim is not None and act_dim is not None
    return records, obs_dim, act_dim


def _resolve_judge_hashes(
    judge_hashes: Mapping[str, str] | None, manifest: Mapping[str, Any]
) -> dict[str, str] | None:
    if judge_hashes is None:
        value = manifest.get("judge_hashes")
        if value is None:
            return None
        if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in value.items()
        ):
            raise ValueError("manifest judge_hashes must map names to sha256 strings")
        return dict(value)
    if not isinstance(judge_hashes, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in judge_hashes.items()
    ):
        raise ValueError("judge_hashes must map file names to sha256 strings")
    return dict(judge_hashes)


def export_lerobot(
    folder: Path,
    obs_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
    act_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
    output: Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    judge_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export a ``foundry.dataset.v1`` folder to a local LeRobot v3.0 dataset.

    Writes ``observation.state`` and ``action`` float32 features plus
    ``meta/foundry_manifest.json`` provenance. Returns the provenance dict.
    """
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    if not callable(obs_fn) or not callable(act_fn):
        raise TypeError("obs_fn and act_fn must be callable")
    manifest, manifest_digest = _load_manifest(folder)
    control_dt_s, fps = _validate_manifest(manifest)
    resolved_judge_hashes = _resolve_judge_hashes(judge_hashes, manifest)
    episodes, obs_dim, act_dim = _load_episode_arrays(folder, manifest, obs_fn, act_fn)

    features = {
        "observation.state": {"dtype": "float32", "shape": [obs_dim], "names": None},
        "action": {"dtype": "float32", "shape": [act_dim], "names": None},
    }
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features={
            key: {**spec, "shape": tuple(spec["shape"])}
            for key, spec in features.items()
        },
        root=output,
        use_videos=False,
    )
    try:
        for record in episodes:
            obs, act = record["obs"], record["act"]
            for frame in range(len(obs)):
                dataset.add_frame(
                    {
                        "observation.state": obs[frame],
                        "action": act[frame],
                        "task": manifest["task"],
                    }
                )
            dataset.save_episode()
        dataset.finalize()
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise

    provenance: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": manifest["task"],
        "source_dataset_schema": manifest["schema"],
        "source_manifest_sha256": manifest_digest,
        "model_sha256": manifest["model_sha256"],
        "judge_hashes": resolved_judge_hashes,
        "fps": fps,
        "control_dt_s": control_dt_s,
        "features": features,
        "total_episodes": len(episodes),
        "total_frames": sum(len(record["obs"]) for record in episodes),
        "episodes": [
            {
                "episode_index": index,
                "seed": int(record["entry"]["seed"]),
                "source_npz": record["entry"]["npz"],
                "source_npz_sha256": record["entry"]["npz_sha256"],
                "frames": int(len(record["obs"])),
            }
            for index, record in enumerate(episodes)
        ],
        "exporter": {
            "script": _SCRIPT_PATH.name,
            "script_sha256": sha256(_SCRIPT_PATH),
            "lerobot_version": importlib.metadata.version("lerobot"),
            "lerobot_codebase_version": CODEBASE_VERSION,
            "numpy_version": np.__version__,
        },
    }
    write_json(output / "meta" / "foundry_manifest.json", provenance)
    return provenance
