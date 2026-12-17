"""Shared paths, constants, recipe settings, asset resolution and seeds."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure foundry pipeline modules resolve first (``task`` must be
# data-flywheel/scripts/task.py, not the sibling airbot_door/task.py).
HERE = Path(__file__).resolve().parent
SKILLS_DIR = HERE.parents[3]
SCRIPTS_DIR = HERE.parents[2] / "scripts"
for _relative in ("asset-intake/scripts", "airbot-play-g2/scripts", "data-flywheel/scripts"):
    _path = str(SKILLS_DIR / _relative)
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from robosuite_assets import ROBOSUITE_REVISION, fetch_robosuite_asset  # noqa: E402

DATASETS = ("clean", "noise30", "subset25", "mixed_fail")
TRAIN_SEEDS_FILE = "train_seeds.json"
HELD_OUT_SEEDS_FILE = "held_out_seeds.json"
TRAIN_SEED_COUNT = 200
HELD_OUT_SEED_COUNT = 50
TRAINING_SEEDS = (17, 29, 43)
STEPS = 560
MIX_SEED = 20261215
FAILURE_COUNT = 60
FAILURE_SEEDS_PER_TYPE = 20
FAILURE_TYPES = ("miss_handle", "never_close", "partial_open")
SUBSET_COUNT = 25
SUBSET_SELECTION_SEED = 20261214
NOISE_FRACTION = 0.30
NOISE_RNG_TAG = 30
DOOR_RELATIVE_PATH = "objects/door.xml"
EXPECTED_OBS_DIM = 12
ACTION_DIM = 7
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
        "door_anchor_pose_xyz(3)",
        "door_yaw_rad(1)",
        "initial_arm_qpos(6)",
        "pull_target_rad(1)",
        "episode_step / 560 (1)",
    ],
    "action": "ctrl[t,arm] absolute; ctrl[t,gripper] absolute",
    "normalization": "per-dataset training-only mean/std; minimum std 1e-6",
    "device": "cpu",
    "episode_time": True,
    "absolute_action": True,
    "obs_noise_std": [0.002] * 4 + [0.01] * 6 + [0.002, 0.0],
    "obs_std_floor": [1e-6] * EXPECTED_OBS_DIM,
}


def load_door_task_module(path: Path | None = None) -> Any:
    """Load ``airbot_door/task.py`` under a distinct module name."""
    target = (Path(path) if path is not None else HERE / "task.py").resolve()
    name = "airbot_door_reference_task"
    existing = sys.modules.get(name)
    if existing is not None and Path(getattr(existing, "__file__", "")).resolve() == target:
        return existing
    spec = importlib.util.spec_from_file_location(name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load airbot_door task module from {target}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_asset_xml(asset_xml: Path | None = None) -> Path:
    """Return the pinned Robosuite door XML, fetching it into cache if needed."""
    if asset_xml is not None:
        path = Path(asset_xml).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"door XML not found: {path}")
        return path
    path = fetch_robosuite_asset(DOOR_RELATIVE_PATH)
    if not path.is_file():
        raise RuntimeError(f"Robosuite door asset fetch did not produce a file: {path}")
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
    """Fixed rule: permute training seeds, take 60, assign 20 per failure type."""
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
