"""Rigid-body mass properties for multi-part assets."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

VOLUME_TOL = 1e-12
INERTIA_RTOL = 1e-9

def _density(name: str, finish: Mapping[str, Any]) -> float:
    for key in ("density_kg_m3", "density"):
        if key in finish:
            value = float(finish[key])
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"part {name!r}: density must be positive, got {value}")
            return value
    raise ValueError(f"part {name!r}: finish has no density")

def _prepare(name: str, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"part {name!r}: empty or invalid mesh")
    mesh = mesh.copy()
    mesh.merge_vertices()
    if not mesh.is_watertight:
        raise ValueError(f"part {name!r}: mesh is not watertight")
    mesh.density = 1.0
    if mesh.volume <= VOLUME_TOL:
        raise ValueError(f"part {name!r}: non-positive volume")
    return mesh

def _bounds_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a[0] < b[1]) and np.all(b[0] < a[1]))

def _exclusive_meshes(parts: Mapping[str, trimesh.Trimesh]) -> dict[str, trimesh.Trimesh]:
    prepared = {name: _prepare(name, mesh) for name, mesh in parts.items()}
    owned: dict[str, trimesh.Trimesh] = {}
    earlier: list[trimesh.Trimesh] = []
    for name, mesh in prepared.items():
        cutters = [other for other in earlier if _bounds_overlap(mesh.bounds, other.bounds)]
        result = mesh
        if cutters:
            result = trimesh.boolean.difference([mesh, *cutters], engine="manifold")
            if not isinstance(result, trimesh.Trimesh) or len(result.faces) == 0:
                raise ValueError(f"part {name!r}: completely hidden by earlier parts")
            if result.volume < 0.0:
                result.invert()
        if result.volume <= VOLUME_TOL:
            raise ValueError(f"part {name!r}: completely hidden by earlier parts")
        owned[name] = result
        earlier.append(mesh)
    return owned

def _validate_inertia(inertia: np.ndarray) -> None:
    if inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)):
        raise ValueError("inertia must be a finite 3x3 matrix")
    if not np.allclose(inertia, inertia.T, rtol=1e-9, atol=1e-15):
        raise ValueError("inertia is not symmetric")
    eig = np.linalg.eigvalsh(inertia)
    tol = INERTIA_RTOL * max(float(eig.max()), 1e-30)
    if eig.min() <= 0.0:
        raise ValueError(f"inertia is not positive definite: {eig}")
    a, b, c = eig
    if a + b < c - tol:
        raise ValueError(f"principal moments violate triangle inequality: {eig}")

def integrate(
    parts: Mapping[str, trimesh.Trimesh],
    finishes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not parts:
        raise ValueError("no parts")
    missing = set(parts) - set(finishes)
    if missing:
        raise ValueError(f"missing finishes for parts: {sorted(missing)}")

    owned = _exclusive_meshes(parts)
    records = []
    for name, mesh in owned.items():
        density = _density(name, finishes[name])
        volume = float(mesh.volume)
        mass = density * volume
        center = np.asarray(mesh.center_mass, dtype=float)
        inertia = np.asarray(mesh.moment_inertia, dtype=float) * density
        if mass <= 0.0 or not np.all(np.isfinite(center)):
            raise ValueError(f"part {name!r}: invalid mass properties")
        records.append((name, mass, volume, center, inertia))

    return _combine(records)


def integrate_links(parts, finishes, groups):
    links = {key: integrate({p: parts[p] for p in group}, finishes)
             for key, group in groups.items()}
    total = _combine([(k, v["mass"], v["volume"], v["center_mass"], v["inertia"])
                      for k, v in links.items()])
    total["per_part_mass_kg"] = {p: m for v in links.values()
                                 for p, m in v["per_part_mass_kg"].items()}
    return links, total


def _combine(records):
    total_mass = float(sum(r[1] for r in records))
    total_volume = float(sum(r[2] for r in records))
    if total_mass <= 0.0:
        raise ValueError("total mass must be positive")
    center_mass = sum(r[1] * r[3] for r in records) / total_mass

    inertia = np.zeros((3, 3))
    identity = np.eye(3)
    for _, mass, _, center, local in records:
        offset = center - center_mass
        inertia += local + mass * (np.dot(offset, offset) * identity - np.outer(offset, offset))
    inertia = 0.5 * (inertia + inertia.T)
    _validate_inertia(inertia)

    return {
        "mass": total_mass,
        "center_mass": np.asarray(center_mass, dtype=float),
        "inertia": inertia,
        "volume": total_volume,
        "per_part_mass_kg": {r[0]: float(r[1]) for r in records},
    }

def principal(props: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    inertia = np.asarray(props["inertia"], dtype=float)
    _validate_inertia(inertia)
    eigenvalues, vectors = np.linalg.eigh(0.5 * (inertia + inertia.T))
    if np.linalg.det(vectors) < 0.0:
        vectors[:, 2] *= -1.0
    x, y, z, w = Rotation.from_matrix(vectors).as_quat()
    quat = np.array([w, x, y, z], dtype=float)
    if quat[0] < 0.0:
        quat = -quat
    return eigenvalues, quat
