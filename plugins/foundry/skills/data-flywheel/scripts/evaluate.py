"""Task-agnostic closed-loop policy evaluation helpers."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

from episode import integration_state
from task import Task, default_pack

Policy = Callable[[int, Any, Any, Any, dict[str, Any], Mapping[str, Any]], np.ndarray]


def rollout(
    task: Task,
    policy: Policy,
    seed: int,
    steps: int,
    *,
    build_result: tuple[Any, Any, dict[str, Any], str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run ``policy`` closed-loop for ``steps`` control steps.

    ``policy(step, model, data, robot, scene, last_state_record)`` returns the
    ctrl array applied at that step.
    """
    model, robot, properties, digest = build_result or task.build()
    data, scene = task.initialize(model, robot, properties, seed)
    initial_qpos, initial_qvel = data.qpos.copy(), data.qvel.copy()
    initial_state = integration_state(model, data)
    states: list[dict[str, Any]] = [dict(task.state(model, data, robot))]
    controls: list[np.ndarray] = []
    for step in range(steps):
        data.ctrl[:] = policy(step, model, data, robot, scene, states[-1])
        controls.append(data.ctrl.copy())
        for _ in range(round(task.control_dt / model.opt.timestep)):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        states.append(dict(task.state(model, data, robot)))
    arrays = dict(task.pack(states) if task.pack else default_pack(states))
    arrays.update(
        ctrl=np.asarray(controls, dtype=np.float64),
        initial_integration_state=initial_state,
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        seed=np.asarray(seed),
        model_sha256=np.asarray(digest),
    )
    if task.initial_arrays is not None:
        for key, value in task.initial_arrays(data, scene).items():
            arrays[key] = np.asarray(value)
    for key, value in arrays.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"non-finite evaluation value: seed={seed}, field={key}")
    return arrays, scene


def wilson(successes: int, trials: int) -> list[float]:
    """Wilson 95% interval for a binomial proportion."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("invalid success/trial counts")
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def summarise(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate verdict records that expose ``success`` and ``conditions``."""
    trials = len(episodes)
    successes = sum(bool(episode["success"]) for episode in episodes)
    condition_names = list(episodes[0]["conditions"]) if trials else []
    return {
        "trials": trials,
        "successes": successes,
        "success_rate": successes / trials if trials else None,
        "wilson95": wilson(successes, trials) if trials else None,
        "failed_condition_counts": {
            name: sum(not episode["conditions"][name] for episode in episodes)
            for name in condition_names
        }
        if trials
        else {},
        "failure_combinations": dict(
            Counter(
                ", ".join(name for name, ok in episode["conditions"].items() if not ok)
                for episode in episodes
                if not episode["success"]
            )
        )
        if trials
        else {},
    }
