"""Constants and configuration helpers for the AIRBOT can diversity ablation."""

from __future__ import annotations

import copy
import importlib
import json
import numbers
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_SKILLS_DIR = _HERE.parents[3]
for _relative in (
    "data-flywheel/scripts",
    "airbot-play-g2/scripts",
    "asset-intake/scripts",
):
    _path = str(_SKILLS_DIR / _relative)
    if _path not in sys.path:
        sys.path.insert(0, _path)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import closed_loop_common as common  # noqa: E402

_DIVERSITY_SCRIPTS = str(common.SKILLS_DIR / "diversity" / "scripts")
if _DIVERSITY_SCRIPTS not in sys.path:
    sys.path.insert(0, _DIVERSITY_SCRIPTS)

ARMS = ("baseline", "adatempo", "mimicgen", "both", "graspgenx", "all")
ARM_MODALITIES: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "adatempo": ("adatempo",),
    "mimicgen": ("mimicgen",),
    "both": ("adatempo", "mimicgen"),
    "graspgenx": ("graspgenx",),
    "all": ("adatempo", "mimicgen", "graspgenx"),
}
MAX_ATTEMPTS = 5
SMOKE_TRAIN_SEED_COUNT = 6
SMOKE_HELD_OUT_SEED_COUNT = 3
SMOKE_TRAINING_SEEDS = (17,)
SMOKE_UPDATES = 50
DEFAULT_ABLATION_OUTPUT_DIR = _HERE / "generated_diversity_ablation"
BOOTSTRAP_RNG_SEED = 20261227
BOOTSTRAP_RESAMPLES = 10000
SCHEMA_RESULTS = "foundry.airbot_can.diversity_ablation.v1"
SCHEMA_METRICS = "foundry.airbot_can.diversity_metrics.v1"
SCHEMA_COLLECTION = "foundry.airbot_can.diversity_collection_stats.v1"
SCHEMA_TRAINING = "foundry.airbot_can.diversity_student_training.v1"
SCHEMA_EVALUATION = "foundry.airbot_can.diversity_evaluation.v1"

FREE_PHASES = ("approach", "lift", "transfer", "retreat", "settle")
CONTACT_PHASES = ("descend", "close", "lower", "release")
ADATEMPO_FREE_RANGE = (0.70, 1.40)
ADATEMPO_CONTACT_RANGE = (0.85, 1.15)
ADATEMPO_MIN_STEPS = 20
ADATEMPO_DWELL = {"after": "close", "name": "grasp_hold", "max_steps": 25}
MIMICGEN_CONFIG: dict[str, Any] = {
    "pregrasp_height_m": [0.06, 0.18],
    "approach_offset_xy_m": {"radius": [0.0, 0.03]},
    "lift_height_m": [0.06, 0.18],
    "transfer_height_m": [0.06, 0.18],
    "transfer_detour_xy_m": {"radius": [0.0, 0.08]},
    "waypoint_noise_sigma_m": 0.002,
    "noise_clip_m": 0.006,
}


def validate_arms(arms: Sequence[str]) -> list[str]:
    names = [str(arm).strip() for arm in arms if str(arm).strip()]
    if not names:
        raise ValueError("at least one arm is required")
    unknown = sorted(set(names) - set(ARMS))
    if unknown:
        raise ValueError(f"unknown arms: {unknown}; choose from {list(ARMS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate arms: {names}")
    return [arm for arm in ARMS if arm in set(names)]


def parse_arms(text: str) -> list[str]:
    if not isinstance(text, str):
        raise ValueError("arms must be a comma-separated string")
    return validate_arms(text.split(","))


def nominal_phase_steps(can_task_module: Any) -> dict[str, int]:
    """Derive nominal per-phase step counts from ``airbot_can/task.py:plan``.

    ``plan`` durations do not depend on geometry; neutral scene coordinates are
    passed only to obtain the phase names and durations.
    """
    can_xy = np.mean(np.asarray(can_task_module.CAN_XY, dtype=np.float64), axis=1)
    target_xy = np.mean(np.asarray(can_task_module.TARGET_XY, dtype=np.float64), axis=1)
    schedule = can_task_module.plan(
        np.zeros(3, dtype=np.float64),
        can_xy,
        target_xy,
        0.0,
        float(can_task_module.TABLE_Z),
        0.0,
        1.0,
    )
    control_dt = float(can_task_module.CONTROL_DT)
    steps: dict[str, int] = {}
    for name, duration, *_ in schedule:
        count = int(round(float(duration) / control_dt))
        if count <= 0:
            raise ValueError(f"non-positive nominal step count for phase {name!r}")
        if name in steps:
            raise ValueError(f"duplicate nominal phase name {name!r}")
        steps[str(name)] = count
    total = sum(steps.values())
    expected = int(can_task_module.STEPS)
    if total != expected:
        raise ValueError(f"nominal plan steps {total} != task STEPS {expected}")
    return steps


def adatempo_config(can_task_module: Any) -> dict[str, Any]:
    phase_steps = nominal_phase_steps(can_task_module)
    free, contact = list(FREE_PHASES), list(CONTACT_PHASES)
    if set(free) & set(contact):
        raise ValueError("free and contact phases must be disjoint")
    if set(free) | set(contact) != set(phase_steps):
        raise ValueError(
            f"free/contact phases do not cover nominal phases: "
            f"{sorted(set(free) | set(contact))} vs {sorted(phase_steps)}"
        )
    return {
        "phase_steps": phase_steps,
        "free_phases": free,
        "contact_phases": contact,
        "free_multiplier_range": list(ADATEMPO_FREE_RANGE),
        "contact_multiplier_range": list(ADATEMPO_CONTACT_RANGE),
        "min_steps": ADATEMPO_MIN_STEPS,
        "dwell": dict(ADATEMPO_DWELL),
    }


def mimicgen_config() -> dict[str, Any]:
    config = json.loads(json.dumps(MIMICGEN_CONFIG))
    return config


def load_graspgenx_task_module() -> Any:
    """Import ``airbot_can/graspgenx_task.py`` lazily (graspgenx arms only)."""
    try:
        return importlib.import_module("graspgenx_task")
    except ModuleNotFoundError as exc:
        if exc.name == "graspgenx_task":
            raise RuntimeError(
                "graspgenx task module is missing: expected "
                f"{_HERE / 'graspgenx_task.py'} (needed for the graspgenx/all arms)"
            ) from exc
        raise
    except ImportError as exc:
        raise RuntimeError(
            f"graspgenx task module failed to import: {exc}"
        ) from exc


def graspgenx_config() -> dict[str, Any]:
    module = load_graspgenx_task_module()
    default_config = getattr(module, "DEFAULT_CONFIG", None)
    if not isinstance(default_config, Mapping):
        raise RuntimeError("graspgenx_task.DEFAULT_CONFIG is missing or not a mapping")
    return copy.deepcopy(dict(default_config))


def build_external_samplers(
    asset_dir: Path, specs: Mapping[str, Mapping[str, Any] | None]
) -> dict[str, Any] | None:
    """Build the shared external sampler mapping when an arm needs graspgenx."""
    requires = any(
        isinstance(spec, Mapping) and "graspgenx" in spec for spec in specs.values()
    )
    if not requires:
        return None
    module = load_graspgenx_task_module()
    make_sampler = getattr(module, "make_sampler", None)
    if not callable(make_sampler):
        raise RuntimeError("graspgenx_task.make_sampler is missing or not callable")
    return {"graspgenx": make_sampler(Path(asset_dir))}


def build_arm_specs(
    can_task_module: Any, arms: Sequence[str] = ARMS
) -> dict[str, dict[str, Any] | None]:
    selected = validate_arms(arms)
    graspgenx: dict[str, Any] | None = None
    if any("graspgenx" in ARM_MODALITIES[arm] for arm in selected):
        graspgenx = graspgenx_config()
    specs: dict[str, dict[str, Any] | None] = {}
    for arm in selected:
        modalities = ARM_MODALITIES[arm]
        if not modalities:
            specs[arm] = None
            continue
        spec: dict[str, Any] = {}
        for modality in modalities:
            if modality == "adatempo":
                spec["adatempo"] = adatempo_config(can_task_module)
            elif modality == "mimicgen":
                spec["mimicgen"] = mimicgen_config()
            elif modality == "graspgenx":
                spec["graspgenx"] = copy.deepcopy(graspgenx)
            else:  # pragma: no cover - ARM_MODALITIES is closed above
                raise ValueError(f"unknown diversity modality: {modality}")
        specs[arm] = spec
    return specs


def validate_seed_list(seeds: Sequence[int], *, label: str) -> list[int]:
    if not isinstance(seeds, Sequence) or isinstance(seeds, (str, bytes)):
        raise ValueError(f"{label}: seeds must be a list")
    values: list[int] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise ValueError(f"{label}: every seed must be an integer")
        values.append(int(seed))
    if not values:
        raise ValueError(f"{label}: seeds must not be empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{label}: seeds must be unique")
    return values


def select_train_seeds(train_seeds: Sequence[int], smoke: bool) -> list[int]:
    seeds = validate_seed_list(list(train_seeds), label="train_seeds")
    if smoke:
        if len(seeds) < SMOKE_TRAIN_SEED_COUNT:
            raise ValueError(
                f"train_seeds: smoke needs at least {SMOKE_TRAIN_SEED_COUNT} seeds, got {len(seeds)}"
            )
        return seeds[:SMOKE_TRAIN_SEED_COUNT]
    if len(seeds) != common.TRAIN_SEED_COUNT:
        raise ValueError(
            f"train_seeds: expected {common.TRAIN_SEED_COUNT} seeds, got {len(seeds)}"
        )
    return seeds


def select_held_out_seeds(held_out_seeds: Sequence[int], smoke: bool) -> list[int]:
    seeds = validate_seed_list(list(held_out_seeds), label="held_out_seeds")
    if smoke:
        if len(seeds) < SMOKE_HELD_OUT_SEED_COUNT:
            raise ValueError(
                f"held_out_seeds: smoke needs at least {SMOKE_HELD_OUT_SEED_COUNT} seeds, "
                f"got {len(seeds)}"
            )
        return seeds[:SMOKE_HELD_OUT_SEED_COUNT]
    if len(seeds) != common.HELD_OUT_SEED_COUNT:
        raise ValueError(
            f"held_out_seeds: expected {common.HELD_OUT_SEED_COUNT} seeds, got {len(seeds)}"
        )
    return seeds


def validate_dataset_seeds(
    actual_seeds: Sequence[int], expected_seeds: Sequence[int], *, label: str = "dataset"
) -> list[int]:
    actual = [int(seed) for seed in actual_seeds]
    expected = [int(seed) for seed in expected_seeds]
    if len(set(actual)) != len(actual):
        raise ValueError(f"{label}: duplicate seeds")
    if actual != expected:
        raise ValueError(f"{label}: episode seeds do not match expected seed order")
    return actual


def recipe_settings(smoke: bool) -> dict[str, Any]:
    settings = dict(common.RECIPE_SETTINGS)
    if smoke:
        settings["updates"] = SMOKE_UPDATES
    return settings


def expected_scale(smoke: bool) -> dict[str, Any]:
    return {
        "train_seed_count": SMOKE_TRAIN_SEED_COUNT if smoke else common.TRAIN_SEED_COUNT,
        "held_out_seed_count": (
            SMOKE_HELD_OUT_SEED_COUNT if smoke else common.HELD_OUT_SEED_COUNT
        ),
        "training_seeds": list(SMOKE_TRAINING_SEEDS if smoke else common.TRAINING_SEEDS),
        "updates": SMOKE_UPDATES if smoke else int(common.RECIPE_SETTINGS["updates"]),
        "max_attempts": MAX_ATTEMPTS,
    }
