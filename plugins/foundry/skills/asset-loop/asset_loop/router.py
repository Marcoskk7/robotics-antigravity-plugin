"""Backend routing and environment inspection for asset_loop."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Dict, List

BACKENDS = ("geometry_only", "mujoco", "isaac_usd", "dual")
DEFAULT_BACKEND = "dual"

MODULE_ALIASES = {"usd-core": "pxr"}

_GEOMETRY = ("numpy", "scipy", "trimesh", "manifold3d", "PIL")
_BOOLEAN = _GEOMETRY + ("coacd",)

REQUIREMENTS: Dict[str, tuple] = {
    "geometry_only": _GEOMETRY,
    "mujoco": _BOOLEAN + ("mujoco",),
    "isaac_usd": _BOOLEAN + ("usd-core",),
    "dual": _BOOLEAN + ("mujoco", "usd-core"),
}

ALL_DEPENDENCIES = ("numpy", "scipy", "trimesh", "manifold3d", "mujoco", "PIL", "usd-core", "coacd")


def _has_module(name: str) -> bool:
    module = MODULE_ALIASES.get(name, name)
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _dependency_flags() -> Dict[str, bool]:
    return {name: _has_module(name) for name in ALL_DEPENDENCIES}


def _missing(backend: str, flags: Dict[str, bool]) -> List[str]:
    return [name for name in REQUIREMENTS[backend] if not flags.get(name, False)]


def rendering_default():
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return "osmesa"
    return None


def inspect_environment() -> Dict[str, Any]:
    flags = _dependency_flags()
    flags.update(cadquery=_has_module("cadquery"), fcl=_has_module("fcl"), isaacsim=_has_module("isaacsim"), pxr=flags["usd-core"])
    return {
        "dependencies": flags,
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", rendering_default()),
        "backends": [name for name in BACKENDS if not _missing(name, flags)],
        "missing": {name: _missing(name, flags) for name in BACKENDS},
    }


def route(backend: str = DEFAULT_BACKEND) -> List[Any]:
    if backend not in REQUIREMENTS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of: {', '.join(BACKENDS)}"
        )

    missing = _missing(backend, _dependency_flags())
    if missing:
        raise ImportError(
            f"Backend {backend!r} is missing dependencies: {', '.join(missing)}. "
            f"Install them (e.g. pip install {' '.join('pillow' if m == 'PIL' else m for m in missing)})."
        )

    from .backends.geometry_backend import GeometryBackend

    adapters: List[Any] = [GeometryBackend()]

    if backend in ("mujoco", "dual"):
        if rendering_default():
            os.environ.setdefault("MUJOCO_GL", rendering_default())
        from .backends.mujoco_backend import MujocoBackend

        adapters.append(MujocoBackend())

    if backend in ("isaac_usd", "dual"):
        from .backends.usd_backend import UsdBackend

        adapters.append(UsdBackend())

    return adapters
