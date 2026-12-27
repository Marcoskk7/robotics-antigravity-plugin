"""Motion-pattern diversity (MimicGen-style) for pick-and-place schedules.

The nominal schedule is a list of ``(name, duration_s, start_xyz, end_xyz,
grip0, grip1)`` tuples for the canonical phases ``approach``, ``descend``,
``close``, ``lift``, ``transfer``, ``lower``, ``release``, ``retreat``,
``settle``.  ``sample`` draws two parent pattern sets from one RNG and the
child uses the grasp segment of parent A plus the transport/retreat segment of
parent B (anchor-relative offsets), with small Gaussian noise on non-contact
waypoints.  Durations never change; a non-zero transfer detour splits
``transfer`` into two consecutive same-named items.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

import numpy as np

TAG = 0xB16C3E
NOISE_TAG = 0x9015E
REQUIRED_PHASES = (
    "approach",
    "descend",
    "close",
    "lift",
    "transfer",
    "lower",
    "release",
    "retreat",
    "settle",
)
ScheduleItem = tuple[str, float, np.ndarray, np.ndarray, float, float]

DEFAULT_CONFIG: dict[str, Any] = {
    "pregrasp_height_m": [0.06, 0.18],
    "approach_offset_xy_m": {"radius": [0.0, 0.03]},
    "lift_height_m": [0.06, 0.18],
    "transfer_height_m": [0.06, 0.18],
    "transfer_detour_xy_m": {"radius": [0.0, 0.08]},
    "waypoint_noise_sigma_m": 0.002,
    "noise_clip_m": 0.006,
}


def _range_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [low, high] pair, got {value!r}")
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numbers, got {value!r}") from exc
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"{name} must satisfy low <= high, got {value!r}")
    return low, high


def _non_negative(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}") from exc
    if not (math.isfinite(number) and number >= 0.0):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return number


def _normalise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise TypeError(f"mimicgen config must be a mapping, got {type(config).__name__}")
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown mimicgen config keys: {sorted(unknown)}")
    merged = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in config.items():
        merged[key] = copy.deepcopy(value)

    for key in ("pregrasp_height_m", "lift_height_m", "transfer_height_m"):
        low, _high = _range_pair(merged[key], key)
        if low < 0.0:
            raise ValueError(f"{key} must be non-negative, got {merged[key]!r}")
    for key in ("approach_offset_xy_m", "transfer_detour_xy_m"):
        entry = merged[key]
        if not isinstance(entry, Mapping) or "radius" not in entry:
            raise ValueError(f"{key} must be a mapping with a 'radius' pair")
        low, _high = _range_pair(entry["radius"], f"{key}.radius")
        if low < 0.0:
            raise ValueError(f"{key}.radius must be non-negative")
    merged["waypoint_noise_sigma_m"] = _non_negative(
        merged["waypoint_noise_sigma_m"], "waypoint_noise_sigma_m"
    )
    merged["noise_clip_m"] = _non_negative(merged["noise_clip_m"], "noise_clip_m")
    return merged


def _sample_offset(rng: np.random.Generator, radius_range: tuple[float, float]) -> list[float]:
    radius = float(rng.uniform(radius_range[0], radius_range[1]))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    return [radius * math.cos(angle), radius * math.sin(angle)]


def _sample_parent(rng: np.random.Generator, config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "grasp": {
            "pregrasp_height_m": float(rng.uniform(*config["pregrasp_height_m"])),
            "approach_offset_xy_m": _sample_offset(
                rng, config["approach_offset_xy_m"]["radius"]
            ),
        },
        "transport": {
            "lift_height_m": float(rng.uniform(*config["lift_height_m"])),
            "transfer_height_m": float(rng.uniform(*config["transfer_height_m"])),
            "transfer_detour_xy_m": _sample_offset(
                rng, config["transfer_detour_xy_m"]["radius"]
            ),
        },
    }


def sample(seed: int, attempt: int, config: Mapping[str, Any]) -> dict[str, Any]:
    """Sample one deterministic motion variant for ``(seed, attempt, config)``.

    Two parent pattern sets A and B are drawn from the same RNG; the returned
    variant keeps A's grasp segment and B's transport segment.
    """
    cfg = _normalise_config(config)
    rng = np.random.default_rng([int(seed), int(attempt), TAG])
    parent_a = _sample_parent(rng, cfg)
    parent_b = _sample_parent(rng, cfg)
    noise_seed = int(rng.integers(0, 2**31 - 1))
    return {
        "kind": "mimicgen",
        "segments": {
            "grasp": dict(parent_a["grasp"]),
            "transport": dict(parent_b["transport"]),
        },
        "noise": {
            "seed": noise_seed,
            "sigma_m": float(cfg["waypoint_noise_sigma_m"]),
            "clip_m": float(cfg["noise_clip_m"]),
        },
    }


def _validate_nominal(schedule: Sequence[Sequence[Any]]) -> list[tuple[str, float, np.ndarray, np.ndarray, float, float]]:
    items = []
    for entry in schedule:
        if len(entry) != 6:
            raise ValueError("schedule items must have 6 fields")
        name, duration, start, end, g0, g1 = entry
        start_arr = np.asarray(start, dtype=float)
        end_arr = np.asarray(end, dtype=float)
        if start_arr.shape != (3,) or end_arr.shape != (3,):
            raise ValueError("schedule positions must be 3-vectors")
        items.append(
            (str(name), float(duration), start_arr.copy(), end_arr.copy(), float(g0), float(g1))
        )
    names = tuple(item[0] for item in items)
    if names != REQUIRED_PHASES:
        raise ValueError(
            f"mimicgen.transform expects nominal phases {REQUIRED_PHASES}, got {names}"
        )
    for index in range(len(items) - 1):
        if not np.allclose(items[index][3], items[index + 1][2], atol=1e-9, rtol=0.0):
            raise ValueError(
                f"nominal schedule is not continuous between {items[index][0]!r} "
                f"and {items[index + 1][0]!r}"
            )
    by_name = {item[0]: item for item in items}
    for name in ("close", "release", "settle"):
        if not np.allclose(by_name[name][2], by_name[name][3], atol=1e-9, rtol=0.0):
            raise ValueError(f"nominal phase {name!r} must hold its pose")
    return items


def _noise_offsets(noise: Mapping[str, Any], count: int) -> list[np.ndarray]:
    sigma = _non_negative(noise.get("sigma_m", 0.0), "noise.sigma_m")
    clip = float(noise.get("clip_m", 3.0 * sigma))
    if not (math.isfinite(clip) and clip >= 0.0):
        raise ValueError(f"noise clip must be a non-negative finite number, got {clip!r}")
    if sigma == 0.0 or clip == 0.0:
        return [np.zeros(3) for _ in range(count)]
    seed = noise.get("seed", 0)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"noise.seed must be an integer, got {seed!r}")
    rng = np.random.default_rng([int(seed), NOISE_TAG])
    return [
        np.clip(rng.normal(0.0, sigma, 3), -clip, clip) for _ in range(count)
    ]


def _xy_offset(segment: Mapping[str, Any], key: str) -> np.ndarray:
    value = np.asarray(segment[key], dtype=float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError(f"{key} must be a finite 2-vector, got {segment[key]!r}")
    return value


def transform(
    schedule: Sequence[Sequence[Any]],
    variant: Mapping[str, Any],
    *,
    control_dt: float,
) -> list[ScheduleItem]:
    """Rebuild a nominal pick-and-place schedule from ``variant``.

    Contact anchors (grasp and place) are never moved; non-contact waypoints
    are anchor-relative offsets plus clipped Gaussian noise.  Total duration is
    unchanged; a non-zero transfer detour splits ``transfer`` into two items.
    """
    if not isinstance(variant, Mapping) or variant.get("kind") != "mimicgen":
        raise ValueError("variant must be a mimicgen variant")
    try:
        dt = float(control_dt)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"control_dt must be a positive number, got {control_dt!r}") from exc
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"control_dt must be a positive number, got {control_dt!r}")

    items = _validate_nominal(schedule)
    by_name = {item[0]: item for item in items}
    duration = {item[0]: item[1] for item in items}
    grips = {item[0]: (item[4], item[5]) for item in items}

    segments = variant.get("segments")
    if not isinstance(segments, Mapping) or "grasp" not in segments or "transport" not in segments:
        raise ValueError("variant.segments must contain 'grasp' and 'transport'")
    grasp_seg, transport_seg = segments["grasp"], segments["transport"]
    if not isinstance(grasp_seg, Mapping) or not isinstance(transport_seg, Mapping):
        raise ValueError("variant segments must be mappings")
    for key in ("pregrasp_height_m", "approach_offset_xy_m"):
        if key not in grasp_seg:
            raise ValueError(f"variant.segments.grasp missing {key!r}")
    for key in ("lift_height_m", "transfer_height_m", "transfer_detour_xy_m"):
        if key not in transport_seg:
            raise ValueError(f"variant.segments.transport missing {key!r}")
    noise = variant.get("noise", {})
    if not isinstance(noise, Mapping):
        raise ValueError("variant.noise must be a mapping")

    initial_tcp = items[0][2].copy()
    grasp = by_name["descend"][3].copy()
    place = by_name["lower"][3].copy()
    can_xy = grasp[:2].copy()
    grasp_z = float(grasp[2])
    target_xy = place[:2].copy()

    pregrasp_height = float(grasp_seg["pregrasp_height_m"])
    lift_height = float(transport_seg["lift_height_m"])
    transfer_height = float(transport_seg["transfer_height_m"])
    if not all(math.isfinite(v) for v in (pregrasp_height, lift_height, transfer_height)):
        raise ValueError("sampled segment heights must be finite")
    approach_offset = _xy_offset(grasp_seg, "approach_offset_xy_m")
    detour = _xy_offset(transport_seg, "transfer_detour_xy_m")

    pregrasp = np.r_[can_xy + approach_offset, grasp_z + pregrasp_height]
    lift_end = np.r_[can_xy, grasp_z + lift_height]
    transfer_end = np.r_[target_xy, grasp_z + transfer_height]

    offsets = _noise_offsets(noise, 4)
    pregrasp = pregrasp + offsets[0]
    transfer_start = lift_end + offsets[1]
    transfer_end = transfer_end + offsets[3]
    split = float(np.hypot(detour[0], detour[1])) > 0.0

    transfer_items: list[ScheduleItem]
    if split:
        total = int(round(duration["transfer"] / dt))
        if total < 2:
            raise ValueError("transfer phase is too short to split")
        first = total // 2
        second = total - first
        if first == second:
            first_duration = second_duration = duration["transfer"] / 2.0
        else:
            first_duration = float(first * dt)
            second_duration = float(second * dt)
        midpoint = 0.5 * (transfer_start + transfer_end) + np.r_[detour, 0.0] + offsets[2]
        transfer_items = [
            ("transfer", first_duration, transfer_start.copy(), midpoint.copy(), *grips["transfer"]),
            ("transfer", second_duration, midpoint.copy(), transfer_end.copy(), *grips["transfer"]),
        ]
    else:
        transfer_items = [
            (
                "transfer",
                duration["transfer"],
                transfer_start.copy(),
                transfer_end.copy(),
                *grips["transfer"],
            )
        ]

    return [
        ("approach", duration["approach"], initial_tcp, pregrasp.copy(), *grips["approach"]),
        ("descend", duration["descend"], pregrasp.copy(), grasp.copy(), *grips["descend"]),
        ("close", duration["close"], grasp.copy(), grasp.copy(), *grips["close"]),
        ("lift", duration["lift"], grasp.copy(), transfer_start.copy(), *grips["lift"]),
        *transfer_items,
        ("lower", duration["lower"], transfer_end.copy(), place.copy(), *grips["lower"]),
        ("release", duration["release"], place.copy(), place.copy(), *grips["release"]),
        ("retreat", duration["retreat"], place.copy(), transfer_end.copy(), *grips["retreat"]),
        ("settle", duration["settle"], transfer_end.copy(), transfer_end.copy(), *grips["settle"]),
    ]
