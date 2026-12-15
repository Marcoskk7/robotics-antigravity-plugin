"""Task-agnostic dataset degradation: action-label noise, subsets, failure mixing."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from dataset import copy_episode, sha256, write_json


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


def write_noise_dataset(
    source: Path,
    dest: Path,
    *,
    fraction: float = 0.30,
    rng_tag: int = 30,
    variant: str | None = None,
    seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Write a copy of ``source`` with noise added to the action labels only."""
    source, dest = Path(source), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    variant = variant or f"noise{round(fraction * 100)}"
    clean = _manifest(source)
    allowed = set(seeds) if seeds is not None else None
    episodes = [e for e in clean["episodes"] if allowed is None or e["seed"] in allowed]
    limits = np.asarray(clean["ctrl_range"])
    if np.any(np.ptp(limits, axis=1) <= 0):
        raise ValueError("ctrl_range must have nonzero width on every actuator")
    records, clipping_counts, samples = [], np.zeros(len(limits), dtype=int), 0
    sum_noise, sum_noise_squared = np.zeros(len(limits)), np.zeros(len(limits))
    for episode in episodes:
        seed = episode["seed"]
        path = source / episode["npz"]
        if sha256(path) != episode["npz_sha256"]:
            raise ValueError(f"clean episode hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as file:
            arrays = {key: file[key] for key in file.files}
        actions, noise = noisy_actions(arrays["ctrl"], limits, seed, fraction=fraction, rng_tag=rng_tag)
        clipping_counts += (actions != arrays["ctrl"] + noise).sum(0)
        samples += len(actions)
        normalized = noise / np.ptp(limits, axis=1)
        sum_noise += normalized.sum(0)
        sum_noise_squared += (normalized ** 2).sum(0)
        noisy = dict(arrays, ctrl_clean=arrays["ctrl"], ctrl=actions, action_noise_unclipped=noise)
        np.savez_compressed(dest / path.name, **noisy)
        shutil.copyfile(source / episode["facts"], dest / episode["facts"])
        metadata = dict(
            episode,
            npz_sha256=sha256(dest / path.name),
            variant=f"offline_action_label_{variant}",
            source_npz=f"../{source.name}/{path.name}",
            source_npz_sha256=episode["npz_sha256"],
            states_and_facts="from the clean trajectory; not a dynamics replay of the noisy ctrl",
        )
        write_json(dest / f"episode_{seed:06d}.json", metadata)
        records.append(metadata)
    mean = sum_noise / samples
    std = np.sqrt(np.maximum(sum_noise_squared / samples - mean ** 2, 0.0))
    common = {k: v for k, v in clean.items() if k not in ("episodes", "total_seconds")}
    manifest = dict(
        common,
        episodes=records,
        source_manifest_sha256=sha256(source / "manifest.json"),
        definition=f"ctrl_noisy = clip(ctrl_clean + Normal(0, ({fraction} * full_ctrl_range)^2), ctrl_limits)",
        scope="all actuators; per control step and dimension; only the student action label is perturbed",
        state_semantics="obs and facts remain the clean trajectory; not a noisy rollout",
        rng=f"numpy.default_rng(SeedSequence([{rng_tag}, episode_seed]))",
        clipping_fraction_by_actuator=(clipping_counts / samples).tolist(),
        unclipped_noise_normalized_mean_by_actuator=mean.tolist(),
        unclipped_noise_normalized_std_by_actuator=std.tolist(),
    )
    write_json(dest / "manifest.json", manifest)
    return manifest


def write_subset_dataset(
    source: Path,
    dest: Path,
    *,
    count: int,
    selection_seed: int,
    variant: str = "subset25",
) -> dict[str, Any]:
    """Copy a deterministic random subset of episodes byte-for-byte."""
    source, dest = Path(source), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    clean = _manifest(source)
    episodes = clean["episodes"]
    if not 0 < count <= len(episodes):
        raise ValueError("count must be between 1 and the number of episodes")
    indices = sorted(np.random.default_rng(selection_seed).choice(len(episodes), count, replace=False))
    selected = [episodes[i] for i in indices]
    for entry in selected:
        copy_episode(source, dest, entry)
    common = {k: v for k, v in clean.items() if k not in ("episodes", "total_seconds")}
    manifest = dict(
        common,
        episodes=selected,
        source_manifest_sha256=sha256(source / "manifest.json"),
        selection_seed=selection_seed,
        seeds=[entry["seed"] for entry in selected],
        definition=f"deterministic subset of {count} episodes copied byte-for-byte",
        variant=variant,
    )
    write_json(dest / "manifest.json", manifest)
    return manifest


def mix_failed_dataset(clean: Path, failures: Path, dest: Path) -> dict[str, Any]:
    """Replace clean episodes with same-seed failed episodes from ``failures``."""
    clean, failures, dest = Path(clean), Path(failures), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    clean_manifest, failure_manifest = _manifest(clean), _manifest(failures)
    replacements = {entry["seed"]: entry for entry in failure_manifest["episodes"]}
    if not set(replacements) <= {entry["seed"] for entry in clean_manifest["episodes"]}:
        raise ValueError("failure seeds must exist in the clean manifest")
    entries = []
    for entry in clean_manifest["episodes"]:
        replacement = replacements.get(entry["seed"])
        source = failures if replacement is not None else clean
        selected = replacement if replacement is not None else entry
        copy_episode(source, dest, selected)
        entries.append(selected)
    common = {k: v for k, v in clean_manifest.items() if k not in ("episodes", "total_seconds")}
    manifest = dict(
        common,
        episodes=entries,
        source_manifest_sha256=sha256(clean / "manifest.json"),
        failure_manifest_sha256=sha256(failures / "manifest.json"),
        failure_fraction=len(replacements) / len(entries),
        definition="same seeds as clean; replaced failure seeds keep their matching failed episode",
    )
    write_json(dest / "manifest.json", manifest)
    return manifest


def _manifest(folder: Path) -> dict[str, Any]:
    import json

    return json.loads((Path(folder) / "manifest.json").read_text())
