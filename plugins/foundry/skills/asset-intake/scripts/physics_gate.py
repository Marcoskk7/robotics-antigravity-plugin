"""Asset / gripper physical-usability gate (independent of task success)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def check(
    properties: dict[str, Any],
    max_opening_m: float,
    *,
    mass_range: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Check mass, inertia, and jaw clearance before an asset enters a scene.

    ``properties`` carries ``mass_kg``, ``inertia_kg_m2``, ``bbox_size_m``,
    ``radius_about_com_m``, and optionally ``watertight``,
    ``volume_represents_material``, ``mesh_volume_m3``, ``density_kg_m3``.
    """
    p = properties
    mass = p["mass_kg"]
    inertia = np.asarray(p["inertia_kg_m2"])
    diameter = max(p["bbox_size_m"][:2])
    bound = mass * p["radius_about_com_m"] ** 2
    checks = {
        "finite_positive": bool(
            np.all(np.isfinite([mass, *inertia, bound, diameter, max_opening_m]))
            and mass > 0
            and np.all(inertia > 0)
        ),
        "inertia_triangle": bool(np.all(2 * inertia <= inertia.sum() + 1e-12)),
        "inertia_upper_bound": bool(np.all(inertia <= bound + 1e-12)),
        "jaw_clearance": bool(max_opening_m > diameter),
    }
    if mass_range is not None:
        checks["mass_range"] = bool(mass_range[0] <= mass <= mass_range[1])
    watertight = bool(p.get("watertight", False))
    reason = (
        "source mesh is not watertight; volume x density check skipped"
        if not watertight
        else "shell asset: outer mesh volume is not material volume; not estimated from solid density"
    )
    density_check: dict[str, Any] = {"status": "skipped", "reason": reason}
    if watertight and p.get("volume_represents_material", False):
        expected_mass = p["mesh_volume_m3"] * p["density_kg_m3"]
        density_check = {
            "status": "checked",
            "mass_from_volume_density_kg": expected_mass,
            "relative_difference": float(abs(mass - expected_mass) / mass),
        }
        checks["volume_density"] = abs(mass - expected_mass) / mass <= 0.2
    return {
        "mass_kg": mass,
        "mass_range_kg": list(mass_range) if mass_range is not None else None,
        "inertia_kg_m2": inertia.tolist(),
        "inertia_triangle_slack_kg_m2": (inertia.sum() - 2 * inertia).tolist(),
        "inertia_upper_bound_kg_m2": bound,
        "inertia_max_to_bound_ratio": float(inertia.max() / bound),
        "diameter_m": diameter,
        "max_opening_m": max_opening_m,
        "jaw_clearance_m": max_opening_m - diameter,
        "volume_density": density_check,
        "checks": checks,
        "admitted": all(checks.values()),
    }
