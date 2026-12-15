"""Shared helpers for dataset folders written by the data-flywheel pipeline.

Dataset layout (one folder per variant, e.g. ``clean``, ``noise30``)::

    manifest.json            # schema, model hash, episode entries, model metadata
    episode_%06d.npz         # arrays for one episode
    episode_%06d.json        # per-episode metadata (seed, hashes, scene, ...)
    episode_%06d.facts.json  # raw numerical facts (never task labels)
    labels.json              # optional, written by the task's judge wrapper
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(folder: Path) -> dict[str, Any]:
    return json.loads((Path(folder) / "manifest.json").read_text())


def episode_stem(seed: int) -> str:
    return f"episode_{int(seed):06d}"


def read_episode(folder: Path, entry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Load one episode after checking its recorded hashes."""
    path = Path(folder) / entry["npz"]
    if sha256(path) != entry["npz_sha256"]:
        raise ValueError(f"episode hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    if "seed" in arrays and int(arrays["seed"].item()) != int(entry["seed"]):
        raise ValueError(f"episode seed mismatch: {path}")
    if "model_sha256" in arrays and str(arrays["model_sha256"].item()) != entry["model_sha256"]:
        raise ValueError(f"episode model hash mismatch: {path}")
    return arrays


def copy_episode(source: Path, dest: Path, entry: Mapping[str, Any]) -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name in (entry["npz"], entry["facts"], f"{episode_stem(entry['seed'])}.json"):
        shutil.copyfile(Path(source) / name, dest / name)
