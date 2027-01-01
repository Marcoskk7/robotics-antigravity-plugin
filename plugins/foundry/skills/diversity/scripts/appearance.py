"""Appearance diversity: sample an HDRI environment per episode.

Variant fields (stored under ``scene["diversity"]["appearance"]``)::

    {"kind": "appearance",
     "hdri": "kiara_interior_1k.hdr",   # file in <repo>/assets/hdri
     "strength": 1.25,                  # environment light multiplier
     "exposure": 0.35,                  # tone-mapping exposure, EV
     "rotation_deg": 0.0}               # environment rotation about +Z

The renderers in ``data-flywheel/scripts/renderers.py`` read these fields from
``ep_meta["scene"]["diversity"]["appearance"]`` and apply the environment as
HDRI lighting plus a visible backdrop, so every episode is lit by a different
part of the HDRI pool.  Appearance never changes the dynamics or controls.

The HDRI catalog lists the files shipped in the repository-level
``assets/hdri`` directory (Poly Haven CC0, see ``assets/hdri/provenance.json``
for sources and SHA-256); each entry's ``strength``/``exposure`` are its
calibrated base look (see ``references/hdri.md``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

APPEARANCE_KEY = "appearance"
TAG = 0xA990EA

# HDRI file -> base look (strength multiplier, exposure in stops).  The
# renderers normalise the image light by the cube's mean luminance, so strength
# scales relative to that normalised brightness.
CATALOG: dict[str, dict[str, float]] = {
    "kiara_interior_1k.hdr": {"strength": 1.25, "exposure": 0.35},
    "aerodynamics_workshop_1k.hdr": {"strength": 1.10, "exposure": 0.05},
    "christmas_photo_studio_07_1k.hdr": {"strength": 0.90, "exposure": 0.00},
    "empty_warehouse_01_1k.hdr": {"strength": 1.05, "exposure": 0.05},
    "poly_haven_studio_1k.hdr": {"strength": 0.90, "exposure": 0.00},
    "small_workshop_1k.hdr": {"strength": 0.95, "exposure": 0.00},
    "university_workshop_1k.hdr": {"strength": 0.85, "exposure": 0.00},
    "vintage_measuring_lab_1k.hdr": {"strength": 1.30, "exposure": 0.15},
}
HDRI_NAMES = tuple(CATALOG)

_DEFAULTS: dict[str, Any] = {
    "hdris": HDRI_NAMES,
    "strength_scale_range": (0.85, 1.15),
    "exposure_offset_range": (-0.08, 0.08),
    "rotation_range_deg": (0.0, 360.0),
}


def _range_pair(value: Any, name: str, *, positive: bool = False) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [low, high] pair, got {value!r}")
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numbers, got {value!r}") from exc
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and low <= 0.0:
        raise ValueError(f"{name} must satisfy 0 < low <= high, got {value!r}")
    if not low <= high:
        raise ValueError(f"{name} must satisfy low <= high, got {value!r}")
    return low, high


def _normalise_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise TypeError(f"appearance config must be a mapping, got {type(config).__name__}")
    unknown = set(config) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown appearance config keys: {sorted(unknown)}")

    raw_hdris = config.get("hdris", _DEFAULTS["hdris"])
    if isinstance(raw_hdris, (str, bytes)) or not isinstance(raw_hdris, Sequence) or not raw_hdris:
        raise ValueError("hdris must be a non-empty list of HDRI file names")
    hdris = tuple(str(name) for name in raw_hdris)
    unknown_hdris = sorted(set(hdris) - set(CATALOG))
    if unknown_hdris:
        raise ValueError(f"unknown HDRI names {unknown_hdris}; known: {sorted(CATALOG)}")

    return {
        "hdris": hdris,
        "strength_scale_range": _range_pair(
            config.get("strength_scale_range", _DEFAULTS["strength_scale_range"]),
            "strength_scale_range",
            positive=True,
        ),
        "exposure_offset_range": _range_pair(
            config.get("exposure_offset_range", _DEFAULTS["exposure_offset_range"]),
            "exposure_offset_range",
        ),
        "rotation_range_deg": _range_pair(
            config.get("rotation_range_deg", _DEFAULTS["rotation_range_deg"]),
            "rotation_range_deg",
        ),
    }


def sample(seed: int, attempt: int, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Sample one deterministic appearance variant for ``(seed, attempt, config)``."""
    cfg = _normalise_config(config)
    rng = np.random.default_rng([int(seed), int(attempt), TAG])
    names = cfg["hdris"]
    hdri = names[int(rng.integers(0, len(names)))]
    base = CATALOG[hdri]
    scale_low, scale_high = cfg["strength_scale_range"]
    strength = float(base["strength"]) * float(rng.uniform(scale_low, scale_high))
    offset_low, offset_high = cfg["exposure_offset_range"]
    exposure = float(base["exposure"]) + float(rng.uniform(offset_low, offset_high))
    rotation_low, rotation_high = cfg["rotation_range_deg"]
    rotation = float(rng.uniform(rotation_low, rotation_high))
    return {
        "kind": APPEARANCE_KEY,
        "hdri": hdri,
        "strength": round(strength, 4),
        "exposure": round(exposure, 4),
        "rotation_deg": round(rotation, 2),
    }
