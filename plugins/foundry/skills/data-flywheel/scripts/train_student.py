"""Task-agnostic student training: loading, normalization, pluggable methods."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from dataset import ACTION_LABELS, list_demos, read_meta
from replay import replay_file
from task import Task

BASE_SETTINGS: dict[str, Any] = {
    "hidden_sizes": [128, 128, 128],
    "activation": "SiLU",
    "updates": 12000,
    "batch_size": 512,
    "optimizer": "Adam",
    "learning_rate_start": 0.001,
    "learning_rate_end": 0.0001,
    "lr_schedule": "cosine",
    "weight_decay": 0.0,
    "loss": "MSE on standardized actions",
    "cpu_threads": 1,
    "checkpoint": "fixed final update; no model selection",
    "normalization": "per-dataset training-only mean/std; minimum std 1e-6",
    "device": "cpu",
}

TRAINING_METHODS: dict[str, Callable[..., tuple[nn.Module, dict[str, Any]]]] = {}


def register_training_method(name: str):
    """Register a training method with signature ``(x, y, stats, settings, seed)``."""

    def decorator(
        function: Callable[..., tuple[nn.Module, dict[str, Any]]]
    ) -> Callable[..., tuple[nn.Module, dict[str, Any]]]:
        if name in TRAINING_METHODS:
            raise ValueError(f"training method already registered: {name}")
        TRAINING_METHODS[name] = function
        return function

    return decorator


class Student(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Sequence[int] = (128, 128, 128),
        activation: str = "SiLU",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        activation_type = getattr(nn, activation)
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), activation_type()])
            width = hidden
        layers.append(nn.Linear(width, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def build_student(obs_dim: int, act_dim: int, settings: Mapping[str, Any]) -> Student:
    return Student(
        obs_dim,
        act_dim,
        hidden_sizes=tuple(settings.get("hidden_sizes", BASE_SETTINGS["hidden_sizes"])),
        activation=settings.get("activation", BASE_SETTINGS["activation"]),
    )


def load_dataset(
    path: Path,
    obs_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
    act_fn: Callable[[dict[str, np.ndarray], Mapping[str, Any]], np.ndarray],
    *,
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    filter_key: str | None = None,
    action_label: str | None = None,
    expected_episodes: int | None = None,
    allowed_seeds: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Replay each demo of an HDF5 dataset and concatenate ``obs_fn``/``act_fn``.

    ``filter_key`` restricts to ``mask/<filter_key>``; ``action_label`` swaps
    ``arrays["ctrl"]`` for ``action_labels/<action_label>`` before ``act_fn``
    (the replay itself always executes the stored actions).
    """
    path = Path(path)
    meta = read_meta(path)
    names = list_demos(path, filter_key)
    by_name = {entry["demo"]: entry for entry in meta["episodes"]}
    seeds = [int(by_name[name]["seed"]) for name in names]
    if expected_episodes is not None and (
        len(seeds) != expected_episodes or len(set(seeds)) != expected_episodes
    ):
        raise ValueError("dataset does not have the expected number of unique episodes")
    if allowed_seeds is not None and not set(seeds) <= set(allowed_seeds):
        raise ValueError("dataset contains seeds outside the allowed training seeds")
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for name in names:
        arrays, _, demo = replay_file(task, build_result, path, name, meta)
        observations.append(np.asarray(obs_fn(arrays, meta)))
        if action_label is not None:
            arrays = dict(arrays, ctrl=demo[ACTION_LABELS][action_label])
        actions.append(np.asarray(act_fn(arrays, meta)))
    meta = dict(meta, filter_key=filter_key, action_label=action_label, selected_demos=names)
    return np.concatenate(observations), np.concatenate(actions), meta


def normalize(
    values: np.ndarray, min_std: float | Sequence[float] = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = values.mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(values.std(0, dtype=np.float64), min_std).astype(np.float32)
    return torch.from_numpy(((values - mean) / std).astype(np.float32)), torch.from_numpy(mean), torch.from_numpy(std)


@register_training_method("bc")
def train_bc(
    x: torch.Tensor,
    y: torch.Tensor,
    stats: Mapping[str, torch.Tensor],
    settings: Mapping[str, Any],
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Behaviour cloning: MSE on standardized actions."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    model = build_student(x.shape[1], y.shape[1], settings).cpu()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate_start"],
        weight_decay=settings.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=settings["updates"],
        eta_min=settings["learning_rate_end"],
    )
    losses: list[float] = []
    obs_noise_std = settings.get("obs_noise_std")
    has_noise = bool(obs_noise_std) and any(obs_noise_std)
    noise = (
        torch.tensor(obs_noise_std, dtype=torch.float32) / stats["obs_std"]
        if has_noise
        else None
    )
    for _ in range(settings["updates"]):
        sample = torch.randint(len(x), (settings["batch_size"],))
        inputs = x[sample]
        if has_noise and noise is not None:
            inputs = inputs + torch.randn_like(inputs) * noise
        loss = nn.functional.mse_loss(model(inputs), y[sample])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
    model.eval()
    squared_error = torch.zeros(y.shape[1])
    with torch.inference_mode():
        for offset in range(0, len(x), 4096):
            squared_error += (
                (model(x[offset : offset + 4096]) - y[offset : offset + 4096]) ** 2
            ).sum(0)
    mse = squared_error / len(x)
    return model, {
        "normalized_train_mse_by_action": mse.tolist(),
        "normalized_train_mse": float(mse.mean()),
        "wall_seconds": time.perf_counter() - start,
    }


def train(
    method: str,
    x: torch.Tensor,
    y: torch.Tensor,
    stats: Mapping[str, torch.Tensor],
    settings: Mapping[str, Any],
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    if method not in TRAINING_METHODS:
        raise ValueError(
            f"unknown training method {method!r}; registered: {sorted(TRAINING_METHODS)}"
        )
    return TRAINING_METHODS[method](x, y, stats, settings, seed)


def save_checkpoint(
    model: nn.Module,
    stats: Mapping[str, torch.Tensor],
    settings: Mapping[str, Any],
    folder: Path,
    seed: int,
    **metadata: Any,
) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"seed_{seed}.pt"
    checkpoint = {
        "state_dict": model.state_dict(),
        **stats,
        "settings": dict(settings),
        "training_seed": int(seed),
        **metadata,
    }
    torch.save(checkpoint, path)
    return path
