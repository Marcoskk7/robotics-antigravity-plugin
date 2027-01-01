"""Geometry primitives for trusted `check(sample)` validators.

All functions use triangle geometry with numpy/trimesh only (no rtree or networkx).
Invalid arguments raise ValueError. Reports include `pass_` and diagnostics.
"""
import numpy as np
import trimesh

from ..probes import vertical_hits

_EPS = 1e-9
_CONTAINS_DIRS = np.array([[.31, .52, .80], [-.62, .27, -.74], [.41, -.83, .38]])


def _vec(value, name, unit=False):
    vec = np.asarray(value, dtype=float)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be a finite 3-vector")
    if unit:
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            raise ValueError(f"{name} must be nonzero")
        vec = vec / norm
    return vec


def _triangles(mesh):
    tri = np.asarray(getattr(mesh, "triangles", mesh), dtype=float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.all(np.isfinite(tri)):
        raise ValueError("mesh must provide finite (n, 3, 3) triangles")
    return tri


def _frame(axis):
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    side = np.cross(helper, axis)
    side /= np.linalg.norm(side)
    return np.stack([side, np.cross(axis, side), axis])


def _line_hits(triangles, origin, frame):
    """Signed distances where the infinite line origin + t * frame[2] meets the mesh."""
    if not len(triangles):
        return np.empty(0)
    return vertical_hits((triangles - origin) @ frame.T, np.zeros(2))


def ray_hits(mesh, origin, direction):
    """Sorted unique forward distances along unit(direction) from origin."""
    origin, direction = _vec(origin, "origin"), _vec(direction, "direction", unit=True)
    hits = _line_hits(_triangles(mesh), origin, _frame(direction))
    return hits[hits > _EPS]


def contains(mesh, point):
    """Point-in-mesh test using the majority parity vote of three skew rays."""
    point = _vec(point, "point")
    triangles = _triangles(mesh)
    votes = [len(ray_hits(triangles, point, d)) % 2 == 1 for d in _CONTAINS_DIRS]
    return sum(votes) >= 2


def overlap_volume(a, b):
    """Intersection volume of two watertight meshes using the manifold boolean engine."""
    for name, mesh in (("a", a), ("b", b)):
        if not isinstance(mesh, trimesh.Trimesh) or not mesh.is_volume:
            raise ValueError(f"{name} must be a watertight trimesh volume")
    (alo, ahi), (blo, bhi) = a.bounds, b.bounds
    if np.any(ahi < blo) or np.any(bhi < alo):
        return 0.0
    result = trimesh.boolean.intersection([a, b], engine="manifold")
    return 0.0 if result.is_empty else float(abs(result.volume))


def through_clearance(sample, center, axis, radius, count=8, rings=(.5, 1.)):
    """Check that a cylinder made of infinite lines parallel to axis misses all geometry.

    Lines pass through center and through `rings` fractions of radius at `count` angles.
    The check uses visual parts and, when present, collision hulls.
    """
    center, axis = _vec(center, "center"), _vec(axis, "axis", unit=True)
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative")
    if int(count) < 1 or not all(np.isfinite(r) and 0 < r <= 1 for r in rings):
        raise ValueError("count must be >= 1 and rings must be in (0, 1]")
    sources = [("visual", n, _triangles(m)) for n, m in (sample.parts or {}).items()]
    sources += [("collision", n, _triangles(h)) for n, h in (sample.hulls or [])]
    if not sources:
        raise ValueError("sample has no visual parts or collision hulls")
    frame = _frame(axis)
    angles = np.linspace(0, 2 * np.pi, int(count), endpoint=False)
    offsets = [(0., 0.)] + ([(r * radius * np.cos(t), r * radius * np.sin(t))
                             for r in rings for t in angles] if radius > 0 else [])
    blocked = []
    for index, (x, y) in enumerate(offsets):
        origin = center + x * frame[0] + y * frame[1]
        by = [f"{kind}:{name}" for kind, name, tri in sources
              if len(_line_hits(tri, origin, frame))]
        if by:
            blocked.append(dict(ray=index, offset=[float(x), float(y)], by=by))
    center_clear = not blocked or blocked[0]["ray"] != 0
    return dict(pass_=not blocked, center_clear=bool(center_clear), rays=len(offsets),
                blocked_rays=len(blocked), clear_fraction=1 - len(blocked) / len(offsets),
                collision_checked=bool(sample.hulls), center=center.tolist(),
                axis=axis.tolist(), radius=radius, blocked=blocked[:10],
                reason="ok" if not blocked else "Geometry blocks the clearance cylinder")
