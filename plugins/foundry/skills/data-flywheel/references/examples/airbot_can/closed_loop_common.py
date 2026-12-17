"""Shared paths, constants, recipe settings, asset resolution and seeds."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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


def _fetch_and_convert_asset(path: Path) -> None:
    from simready_assets import convert_simready_to_mjcf, fetch_simready_asset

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


def resolve_asset_dir(asset_dir: Path | None = None) -> Path:
    """Return the SimReady can MJCF folder, fetching/converting if needed."""
    if asset_dir is not None:
        path = Path(asset_dir).expanduser().resolve()
        if not _asset_ready(path):
            raise FileNotFoundError(
                f"asset directory needs properties.json and can.xml/model.xml: {path}"
            )
        return path
    from simready_assets import cache_root

    path = cache_root() / "simready" / CAN_MJCF_CACHE_NAME
    if _asset_ready(path):
        return path
    _fetch_and_convert_asset(path)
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


def _ensure_disjoint(train: Sequence[int], held_out: Sequence[int]) -> None:
    overlap = sorted(set(train) & set(held_out))
    if overlap:
        raise ValueError(f"held-out seeds overlap train seeds: {overlap[:10]}")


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
    _ensure_disjoint(train, held_out)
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
    _ensure_disjoint([int(seed) for seed in train_seeds], held_out)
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


def expected_dataset_episodes(name: str, train_count: int = TRAIN_SEED_COUNT) -> int:
    if name == "subset25":
        return SUBSET_COUNT
    if name in ("clean", "noise30", "mixed_fail"):
        return train_count
    raise ValueError(f"unknown dataset: {name}")
