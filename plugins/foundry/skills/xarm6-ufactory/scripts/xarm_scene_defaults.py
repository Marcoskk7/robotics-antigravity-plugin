"""Apply standard xArm6 + UFACTORY Gripper tabletop layout, camera and lighting defaults."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

DEFAULT_LAYOUT_PATH = Path(__file__).resolve().parent.parent / "references" / "scene-defaults.json"


def _vector3(value: Sequence[float], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{field} must be three finite numbers")
    return array


def look_at_xyaxes(pos: Sequence[float], lookat: Sequence[float]) -> list[float]:
    """Return MuJoCo camera XY axes looking from ``pos`` at ``lookat`` with +Z up."""
    position = _vector3(pos, "camera pos")
    target = _vector3(lookat, "camera lookat")
    forward = target - position
    distance = float(np.linalg.norm(forward))
    if distance < 1e-9:
        raise ValueError("camera pos and lookat must be different")
    forward /= distance
    right = np.cross(forward, [0.0, 0.0, 1.0])
    norm = float(np.linalg.norm(right))
    if norm < 1e-9:
        raise ValueError("camera look direction must not be vertical")
    right /= norm
    up = np.cross(right, forward)
    return [*right.tolist(), *up.tolist()]


def load_scene_defaults(variant: str = "single", path: str | Path | None = None) -> dict[str, Any]:
    """Load one variant's scene layout from the skill reference JSON."""
    layout_path = DEFAULT_LAYOUT_PATH if path is None else Path(path)
    data = json.loads(layout_path.read_text())
    if data.get("schema") != 1:
        raise ValueError(f"unsupported scene defaults schema: {data.get('schema')!r}")
    variants = data.get("variants", {})
    if variant not in variants:
        raise ValueError(f"unknown {data.get('robot', 'robot')} variant {variant!r}; expected one of {sorted(variants)}")
    return variants[variant]


def _table_bounds(table: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    bounds = table["bounds"]
    lo = np.array([bounds[axis][0] for axis in "xyz"], dtype=float)
    hi = np.array([bounds[axis][1] for axis in "xyz"], dtype=float)
    if lo.shape != (3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(hi <= lo):
        raise ValueError("table bounds must be [x, y, z] ranges with upper > lower")
    return lo, hi


def apply_scene_defaults(
    spec: Any,
    variant: str = "single",
    *,
    layout: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Add missing default table, scene camera and lights to an ``MjSpec`` worldbody.

    Existing geometry/camera/lights with the same names are left untouched, so
    task scenes can compose these defaults without duplication.
    """
    scene = dict(load_scene_defaults(variant) if layout is None else layout)
    world = spec.worldbody

    table = scene["table"]
    mode = table["mode"]
    if mode not in ("add", "model"):
        raise ValueError(f"unknown table mode {mode!r}")
    if mode == "add" and spec.geom(table["name"]) is None:
        lo, hi = _table_bounds(table)
        world.add_geom(
            name=table["name"],
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=((lo + hi) / 2).tolist(),
            size=((hi - lo) / 2).tolist(),
            rgba=list(table["rgba"]),
            friction=list(table["friction"]),
        )

    camera = scene["camera"]
    xyaxes = look_at_xyaxes(camera["pos"], camera["lookat"])
    fovy = float(camera["fovy"])
    if not 0.0 < fovy < 180.0:
        raise ValueError(f"camera fovy must be in (0, 180) degrees, got {fovy}")
    if spec.camera(camera["name"]) is None:
        world.add_camera(
            name=camera["name"],
            pos=_vector3(camera["pos"], "camera pos").tolist(),
            xyaxes=xyaxes,
            fovy=fovy,
        )

    for light in scene["lights"]:
        if light.get("type", "directional") != "directional":
            raise ValueError(f"unsupported light type {light.get('type')!r}; use directional")
        pos = _vector3(light["pos"], f"{light['name']} pos").tolist()
        direction = _vector3(light["dir"], f"{light['name']} dir").tolist()
        diffuse = _vector3(light["diffuse"], f"{light['name']} diffuse").tolist()
        if spec.light(light["name"]) is not None:
            continue
        added = world.add_light(name=light["name"])
        added.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        added.pos = pos
        added.dir = direction
        added.diffuse = diffuse
    return scene
