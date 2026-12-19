"""Task-agnostic dataset degradation: action-label noise, subsets, failure mixing.

All variants derive from one base HDF5 file:

* ``noise30`` -> ``action_labels/noise30`` (+ ``noise30_unclipped_noise``)
  inside every demo of the clean file; the executed ``actions`` and states
  stay clean (offline action-label noise, not a noisy rollout);
* ``subset25`` -> ``mask/subset25`` filter key in the clean file;
* ``mixed_fail`` -> a separate file whose demos are copied from the clean and
  failures files (same seed order as clean).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dataset import (
    copy_demos,
    list_demos,
    read_demo,
    read_meta,
    update_variants,
    write_action_label,
    write_filter_key,
)


def noisy_actions(
    ctrl: np.ndarray,
    limits: np.ndarray,
    seed: int,
    *,
    fraction: float = 0.30,
    rng_tag: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Add Gaussian noise proportional to each actuator's full ctrl range."""
    rng = np.random.default_rng(np.random.SeedSequence([rng_tag, seed]))
    noise = rng.normal(size=ctrl.shape) * (fraction * np.ptp(limits, axis=1))
    return np.clip(ctrl + noise, limits[:, 0], limits[:, 1]), noise


def write_noise_labels(
    path: Path,
    *,
    fraction: float = 0.30,
    rng_tag: int = 30,
    variant: str | None = None,
) -> dict[str, Any]:
    """Add ``action_labels/<variant>`` noisy action labels to every demo of ``path``."""
    path = Path(path)
    variant = variant or f"noise{round(fraction * 100)}"
    meta = read_meta(path)
    limits = np.asarray(meta["ctrl_range"])
    if np.any(np.ptp(limits, axis=1) <= 0):
        raise ValueError("ctrl_range must have nonzero width on every actuator")
    clipping_counts, samples = np.zeros(len(limits), dtype=int), 0
    sum_noise, sum_noise_squared = np.zeros(len(limits)), np.zeros(len(limits))
    for entry in meta["episodes"]:
        ctrl = read_demo(path, entry["demo"])["actions"]
        actions, noise = noisy_actions(ctrl, limits, entry["seed"], fraction=fraction, rng_tag=rng_tag)
        write_action_label(path, entry["demo"], variant, actions)
        write_action_label(path, entry["demo"], f"{variant}_unclipped_noise", noise)
        clipping_counts += (actions != ctrl + noise).sum(0)
        samples += len(actions)
        normalized = noise / np.ptp(limits, axis=1)
        sum_noise += normalized.sum(0)
        sum_noise_squared += (normalized ** 2).sum(0)
    mean = sum_noise / samples
    std = np.sqrt(np.maximum(sum_noise_squared / samples - mean ** 2, 0.0))
    description = {
        "kind": "action_label",
        "action_label": variant,
        "episodes": len(meta["episodes"]),
        "definition": f"ctrl_noisy = clip(ctrl_clean + Normal(0, ({fraction} * full_ctrl_range)^2), ctrl_limits)",
        "scope": "all actuators; per control step and dimension; only the student action label is perturbed",
        "state_semantics": "states and actions remain the clean executed trajectory; not a noisy rollout",
        "rng": f"numpy.default_rng(SeedSequence([{rng_tag}, episode_seed]))",
        "clipping_fraction_by_actuator": (clipping_counts / samples).tolist(),
        "unclipped_noise_normalized_mean_by_actuator": mean.tolist(),
        "unclipped_noise_normalized_std_by_actuator": std.tolist(),
    }
    update_variants(path, variant, description)
    return description


def write_subset_mask(
    path: Path,
    *,
    count: int,
    selection_seed: int,
    variant: str = "subset25",
) -> dict[str, Any]:
    """Write ``mask/<variant>``: a deterministic random subset of demos."""
    path = Path(path)
    names = list_demos(path)
    if not 0 < count <= len(names):
        raise ValueError("count must be between 1 and the number of demos")
    indices = sorted(np.random.default_rng(selection_seed).choice(len(names), count, replace=False))
    selected = [names[i] for i in indices]
    write_filter_key(path, variant, selected)
    seeds = {entry["demo"]: entry["seed"] for entry in read_meta(path)["episodes"]}
    description = {
        "kind": "filter_key",
        "filter_key": variant,
        "episodes": len(selected),
        "selection_seed": selection_seed,
        "seeds": [int(seeds[name]) for name in selected],
        "definition": f"deterministic subset of {count} demos (numpy default_rng(selection_seed).choice)",
    }
    update_variants(path, variant, description)
    return description


def mix_failed_dataset(clean: Path, failures: Path, dest: Path) -> dict[str, Any]:
    """Write ``dest``: clean demos with same-seed failures substituted (D4)."""
    clean, failures, dest = Path(clean), Path(failures), Path(dest)
    clean_meta, failure_meta = read_meta(clean), read_meta(failures)
    replacements = {entry["seed"]: entry["demo"] for entry in failure_meta["episodes"]}
    if not set(replacements) <= {entry["seed"] for entry in clean_meta["episodes"]}:
        raise ValueError("failure seeds must exist in the clean dataset")
    sources = [
        (failures, replacements[entry["seed"]]) if entry["seed"] in replacements else (clean, entry["demo"])
        for entry in clean_meta["episodes"]
    ]
    description = {
        "kind": "mixed_file",
        "source_files": {"clean": clean.name, "failures": failures.name},
        "replaced_seeds": [int(e["seed"]) for e in clean_meta["episodes"] if e["seed"] in replacements],
        "failure_fraction": len(replacements) / len(sources),
        "definition": "same seeds and order as clean; failure seeds use their matching failed demo",
    }
    copy_demos(dest, sources, template=clean, variants={"mixed_fail": description})
    return description
