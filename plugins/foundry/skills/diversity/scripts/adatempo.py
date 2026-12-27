"""Stage-paced rhythm diversity (AdaTempo-style) over phase schedules.

An expert schedule is a list of ``(name, duration_s, start_xyz, end_xyz,
grip0, grip1)`` tuples.  Sampling keeps the total control steps fixed and only
redistributes them across phases with relative tempo multipliers plus an
optional short dwell inserted after one phase.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

TAG = 0xADA7E0
ScheduleItem = tuple[str, float, np.ndarray, np.ndarray, float, float]

_REQUIRED_KEYS = ("phase_steps", "free_phases", "contact_phases")
_DEFAULT_KEYS = {
    "free_multiplier_range": (0.70, 1.40),
    "contact_multiplier_range": (0.85, 1.15),
    "min_steps": 20,
    "dwell": None,
}


def _positive_dt(control_dt: float) -> float:
    try:
        dt = float(control_dt)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"control_dt must be a positive number, got {control_dt!r}") from exc
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"control_dt must be a positive number, got {control_dt!r}")
    return dt


def _int_steps(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    steps = int(value)
    if steps < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {steps}")
    return steps


def _range_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [low, high] pair, got {value!r}")
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numbers, got {value!r}") from exc
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low <= high):
        raise ValueError(f"{name} must satisfy 0 < low <= high, got {value!r}")
    return low, high


def _normalise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise TypeError(f"adatempo config must be a mapping, got {type(config).__name__}")
    allowed = set(_REQUIRED_KEYS) | set(_DEFAULT_KEYS)
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown adatempo config keys: {sorted(unknown)}")
    missing = [key for key in _REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"missing adatempo config keys: {missing}")

    raw_steps = config["phase_steps"]
    if not isinstance(raw_steps, Mapping) or not raw_steps:
        raise ValueError("phase_steps must be a non-empty mapping of phase -> steps")
    phase_steps: dict[str, int] = {}
    for name, value in raw_steps.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"phase names must be non-empty strings, got {name!r}")
        phase_steps[name] = _int_steps(value, f"phase_steps[{name!r}]", minimum=1)

    free = [str(name) for name in config["free_phases"]]
    contact = [str(name) for name in config["contact_phases"]]
    free_set, contact_set = set(free), set(contact)
    if len(free_set) != len(free) or len(contact_set) != len(contact):
        raise ValueError("free_phases/contact_phases must not contain duplicates")
    if free_set & contact_set:
        raise ValueError(f"phases listed as both free and contact: {sorted(free_set & contact_set)}")
    if free_set | contact_set != set(phase_steps):
        raise ValueError(
            "free_phases + contact_phases must cover exactly the phases in phase_steps"
        )

    free_range = _range_pair(
        config.get("free_multiplier_range", _DEFAULT_KEYS["free_multiplier_range"]),
        "free_multiplier_range",
    )
    contact_range = _range_pair(
        config.get("contact_multiplier_range", _DEFAULT_KEYS["contact_multiplier_range"]),
        "contact_multiplier_range",
    )
    min_steps = _int_steps(
        config.get("min_steps", _DEFAULT_KEYS["min_steps"]), "min_steps", minimum=0
    )

    raw_dwell = config.get("dwell", _DEFAULT_KEYS["dwell"])
    dwell: dict[str, Any] | None
    if raw_dwell is None:
        dwell = None
    else:
        if not isinstance(raw_dwell, Mapping):
            raise ValueError("dwell must be a mapping or None")
        unknown_dwell = set(raw_dwell) - {"after", "name", "max_steps"}
        if unknown_dwell:
            raise ValueError(f"unknown dwell keys: {sorted(unknown_dwell)}")
        after = str(raw_dwell.get("after", ""))
        name = str(raw_dwell.get("name", ""))
        if after not in phase_steps:
            raise ValueError(f"dwell after phase {after!r} is not in phase_steps")
        if not name:
            raise ValueError("dwell name must be a non-empty string")
        if name in phase_steps:
            raise ValueError(f"dwell name {name!r} collides with an existing phase")
        max_steps = _int_steps(raw_dwell.get("max_steps", 0), "dwell.max_steps", minimum=0)
        dwell = {"after": after, "name": name, "max_steps": max_steps}

    total = sum(phase_steps.values())
    max_dwell = 0 if dwell is None else dwell["max_steps"]
    if total - max_dwell < min_steps * len(phase_steps):
        raise ValueError(
            "phase_steps total is too small for min_steps and dwell.max_steps"
        )

    return {
        "phase_steps": phase_steps,
        "free_phases": free,
        "contact_phases": contact,
        "free_multiplier_range": free_range,
        "contact_multiplier_range": contact_range,
        "min_steps": min_steps,
        "dwell": dwell,
    }


def _allocate_steps(
    targets: Sequence[float], budget: int, minimum: int
) -> list[int]:
    """Largest-remainder allocation summing to ``budget`` with lower bound ``minimum``."""
    count = len(targets)
    if count == 0:
        raise ValueError("cannot allocate zero phases")
    if budget < count * minimum:
        raise ValueError(f"budget {budget} is below {count} phases * min_steps {minimum}")
    allocation: list[int | None] = [None] * count
    remaining = list(range(count))
    rem_budget = budget
    while remaining:
        total_target = sum(max(float(targets[i]), 0.0) for i in remaining)
        if total_target > 0.0:
            scaled = {
                i: max(float(targets[i]), 0.0) * rem_budget / total_target
                for i in remaining
            }
        else:
            scaled = {i: rem_budget / len(remaining) for i in remaining}
        below = [i for i in remaining if scaled[i] < minimum]
        if below:
            for i in below:
                allocation[i] = minimum
            rem_budget -= minimum * len(below)
            remaining = [i for i in remaining if i not in set(below)]
            if not remaining:
                if rem_budget != 0:
                    ranked = sorted(
                        below, key=lambda i: (-(scaled[i] - minimum), i)
                    )
                    for offset in range(rem_budget):
                        allocation[ranked[offset % len(ranked)]] += 1
                    rem_budget = 0
                continue
            continue
        floors = {i: int(math.floor(scaled[i])) for i in remaining}
        leftover = rem_budget - sum(floors.values())
        ranked = sorted(
            remaining, key=lambda i: (-(scaled[i] - floors[i]), i)
        )
        for offset in range(leftover):
            floors[ranked[offset % len(ranked)]] += 1
        for i in remaining:
            allocation[i] = floors[i]
        remaining = []
    result = [int(value) for value in allocation]
    if sum(result) != budget:
        raise RuntimeError(f"allocation sum {sum(result)} != budget {budget}")
    return result


def sample(seed: int, attempt: int, config: Mapping[str, Any]) -> dict[str, Any]:
    """Sample one deterministic rhythm variant for ``(seed, attempt, config)``."""
    cfg = _normalise_config(config)
    phase_steps: dict[str, int] = cfg["phase_steps"]
    phase_order = list(phase_steps)
    free_set = set(cfg["free_phases"])
    rng = np.random.default_rng([int(seed), int(attempt), TAG])

    multipliers: dict[str, float] = {}
    for name in phase_order:
        low, high = (
            cfg["free_multiplier_range"]
            if name in free_set
            else cfg["contact_multiplier_range"]
        )
        multipliers[name] = float(rng.uniform(low, high))

    dwell = cfg["dwell"]
    if dwell is None or dwell["max_steps"] == 0:
        dwell_steps = 0
    else:
        dwell_steps = int(rng.integers(0, dwell["max_steps"] + 1))

    total = sum(phase_steps.values())
    targets = [phase_steps[name] * multipliers[name] for name in phase_order]
    allocation = _allocate_steps(targets, total - dwell_steps, cfg["min_steps"])
    steps = {
        name: int(count) for name, count in zip(phase_order, allocation)
    }
    speed = {
        name: float(steps[name] / phase_steps[name]) for name in phase_order
    }
    return {
        "kind": "adatempo",
        "phase_steps": steps,
        "phase_speed": speed,
        "phase_order": list(phase_order),
        "dwell_steps": int(dwell_steps),
        "dwell": None if dwell is None else dict(dwell),
    }


def retime(
    schedule: Sequence[Sequence[Any]],
    variant: Mapping[str, Any],
    *,
    control_dt: float,
) -> list[ScheduleItem]:
    """Retime ``schedule`` using ``variant`` while preserving total control steps.

    Consecutive items sharing a phase name are treated as one logical phase
    (e.g. a split ``transfer``) and split the phase's steps in proportion to
    their original durations.
    """
    if not isinstance(variant, Mapping) or variant.get("kind") != "adatempo":
        raise ValueError("variant must be an adatempo variant")
    dt = _positive_dt(control_dt)
    phase_order = [str(name) for name in variant["phase_order"]]
    raw_steps = variant["phase_steps"]
    if set(raw_steps) != set(phase_order) or len(raw_steps) != len(phase_order):
        raise ValueError("variant phase_steps and phase_order do not match")
    phase_steps = {
        str(name): _int_steps(value, f"phase_steps[{name!r}]", minimum=1)
        for name, value in raw_steps.items()
    }
    dwell_steps = _int_steps(variant.get("dwell_steps", 0), "dwell_steps", minimum=0)
    raw_dwell = variant.get("dwell")
    dwell: dict[str, Any] | None
    if raw_dwell is None:
        dwell = None
    else:
        if not isinstance(raw_dwell, Mapping):
            raise ValueError("dwell must be a mapping or None")
        dwell = {key: raw_dwell.get(key) for key in ("after", "name", "max_steps")}
        if dwell["after"] is None or dwell["name"] is None:
            raise ValueError("dwell must specify after and name")
    if dwell_steps > 0 and dwell is None:
        raise ValueError("variant has dwell_steps > 0 but no dwell config")

    grouped: list[tuple[str, list[tuple[str, float, np.ndarray, np.ndarray, float, float]]]] = []
    seen: set[str] = set()
    for item in schedule:
        if len(item) != 6:
            raise ValueError("schedule items must have 6 fields")
        name, duration, start, end, g0, g1 = item
        name = str(name)
        start_arr = np.asarray(start, dtype=float)
        end_arr = np.asarray(end, dtype=float)
        if start_arr.shape != (3,) or end_arr.shape != (3,):
            raise ValueError("schedule positions must be 3-vectors")
        entry = (name, float(duration), start_arr.copy(), end_arr.copy(), float(g0), float(g1))
        if grouped and grouped[-1][0] == name:
            grouped[-1][1].append(entry)
        else:
            if name in seen:
                raise ValueError(f"phase {name!r} appears in more than one group")
            seen.add(name)
            grouped.append((name, [entry]))

    names = [name for name, _ in grouped]
    if set(names) != set(phase_order):
        raise ValueError(
            f"schedule phases {sorted(names)} do not match variant phases {sorted(phase_order)}"
        )
    if names != phase_order:
        raise ValueError(f"schedule phase order {names} != variant phase_order {phase_order}")

    input_steps = sum(
        int(round(entry[1] / dt)) for _, items in grouped for entry in items
    )
    output: list[ScheduleItem] = []
    output_steps = 0
    inserted = False
    for name, items in grouped:
        target_steps = phase_steps[name]
        if len(items) == 1:
            item_steps = [target_steps]
        else:
            weights = [max(entry[1], 0.0) for entry in items]
            if sum(weights) <= 0.0:
                raise ValueError(f"phase {name!r} has no positive duration to split")
            minimum = 1 if target_steps >= len(items) else 0
            item_steps = _allocate_steps(weights, target_steps, minimum)
        for (item_name, _duration, start, end, g0, g1), steps in zip(items, item_steps):
            output.append(
                (item_name, float(steps * dt), start.copy(), end.copy(), g0, g1)
            )
            output_steps += steps
        if dwell_steps > 0 and name == dwell["after"]:
            last = output[-1]
            end, grip = last[3], last[5]
            output.append(
                (
                    str(dwell["name"]),
                    float(dwell_steps * dt),
                    end.copy(),
                    end.copy(),
                    grip,
                    grip,
                )
            )
            output_steps += dwell_steps
            inserted = True

    if dwell_steps > 0 and not inserted:
        raise ValueError(f"dwell after phase {dwell['after']!r} was not found in schedule")
    if output_steps != input_steps:
        raise ValueError(
            f"retimed step total {output_steps} does not match input total {input_steps}"
        )
    return output


def relative_tempo(phase_steps: Mapping[str, int]) -> dict[str, float]:
    """Return each phase's share of the total steps."""
    if not isinstance(phase_steps, Mapping) or not phase_steps:
        raise ValueError("phase_steps must be a non-empty mapping")
    values = {}
    for name, value in phase_steps.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"phase_steps[{name!r}] must be an integer")
        if int(value) < 0:
            raise ValueError(f"phase_steps[{name!r}] must be non-negative")
        values[str(name)] = int(value)
    total = sum(values.values())
    if total <= 0:
        raise ValueError("phase_steps total must be positive")
    return {name: steps / total for name, steps in values.items()}


def consensus(profiles: Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Per-phase mean and population variance across tempo profiles."""
    if not profiles:
        raise ValueError("profiles must be non-empty")
    phases = list(profiles[0])
    for profile in profiles[1:]:
        if set(profile) != set(phases):
            raise ValueError("all profiles must cover the same phases")
    result: dict[str, dict[str, float]] = {}
    for phase in phases:
        values = np.asarray([float(profile[phase]) for profile in profiles], dtype=float)
        result[str(phase)] = {
            "mean": float(values.mean()),
            "variance": float(values.var()),
        }
    return result
