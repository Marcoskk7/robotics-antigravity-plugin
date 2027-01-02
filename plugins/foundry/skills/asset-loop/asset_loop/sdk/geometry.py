"""Trimesh adapters for the Apache-licensed Articraft geometry kernel."""
import numpy as np
import trimesh
from .precision import adaptive_curve, circle_segments

from ..primitive_collision import tag_lathe, tag_sweep, tag_box_shell
from .._articraft._core.v0 import mesh as cad, placement, section_loft, shell_partition
from .collision import box_walls
from .._articraft._core.v0._mesh import booleans, primitives, sweeps
from .._articraft._core.v0._mesh.common import (
    rounded_rect_profile, superellipse_profile, sample_arc_3d,
    sample_catmull_rom_spline_2d, sample_catmull_rom_spline_3d,
    sample_cubic_bezier_spline_2d, sample_cubic_bezier_spline_3d,
)


def solid(geometry, center=(0, 0, 0)):
    """Convert a closed SDK geometry to a positive-volume Trimesh."""
    mesh = trimesh.Trimesh(geometry.vertices, geometry.faces, process=True)
    # SDK v0 planar retriangulation can split shared edges on manifold3d 3.x.
    # Recover the original indexed Boolean surface before validating the solid.
    source = getattr(geometry, "_manifold_source", None)
    if source is not None and not mesh.is_watertight:
        raw = source.to_mesh()
        mesh = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if not mesh.is_volume:
        raise ValueError("Expected a closed solid. Check profiles and winding.")
    return mesh.apply_translation(center)


def _geometry(mesh):
    return primitives.MeshGeometry(mesh.vertices.tolist(), mesh.faces.tolist())


def rounded_box(extents, radius, center=(0, 0, 0)):
    """Extrude a rounded XY rectangle along Z."""
    x, y, z = extents
    steps = circle_segments(radius, 16, 96) // 4 if radius > 0 else 6
    profile = rounded_rect_profile(x, y, radius, corner_segments=steps)
    return solid(primitives.ExtrudeGeometry(profile, z), center)


def ellipsoid(radii, center=(0, 0, 0)):
    return solid(primitives.SphereGeometry(1).scale(*radii), center)


def lathe(profile, **kwargs):
    """Revolve a closed (radius, z) profile."""
    profile = list(profile)
    if "segments" not in kwargs:
        kwargs["segments"] = circle_segments(max(r for r, _ in profile), minimum=96)
    raw = primitives.LatheGeometry(profile, **kwargs)
    return tag_lathe(solid(raw), raw, kwargs.get("segments", 32))


def shell(outer, inner, **kwargs):
    outer = list(outer)
    if "segments" not in kwargs:
        kwargs["segments"] = circle_segments(max(r for r, _ in outer), minimum=96)
    raw = primitives.LatheGeometry.from_shell_profiles(outer, inner, **kwargs)
    return tag_lathe(solid(raw), raw, kwargs.get("segments", 32))


def loft(sections):
    return solid(primitives.LoftGeometry(sections))


def extrude(profile, height, holes=()):
    if len(holes):
        return solid(primitives.ExtrudeWithHolesGeometry(profile, holes, height))
    return solid(primitives.ExtrudeGeometry(profile, height))


def sweep(profile, path, **kwargs):
    raw = sweeps.PipeGeometry(profile, path, cap=True, **kwargs)
    return tag_sweep(solid(raw), raw)


def tube(points, radius, **kwargs):
    kwargs.setdefault("radial_segments", circle_segments(radius, 16, 32))
    raw = sweeps.tube_from_spline_points(points, radius=radius, **kwargs)
    return tag_sweep(solid(raw), raw)


def union(a, b):
    return solid(booleans.boolean_union(_geometry(a), _geometry(b)))


def difference(a, b):
    return solid(booleans.boolean_difference(_geometry(a), _geometry(b)))


def intersection(a, b):
    return solid(booleans.boolean_intersection(_geometry(a), _geometry(b)))


def attach(part, anchor, target):
    """Translate a copy so its local anchor coincides with a design point."""
    return part.copy().apply_translation(np.subtract(target, anchor))


def hollow_box(inner_size, wall, floor):
    """Open box with outer base at z=0. Inner height excludes the base."""
    size = np.asarray(inner_size, float)
    if (size.shape != (3,) or not np.isfinite([*size, wall, floor]).all()
            or min(*size, wall, floor) <= 0):
        raise ValueError("Expected positive interior dimensions, wall and floor")
    boxes = box_walls((*size[:2], size[2] + floor), wall, floor)
    body = trimesh.boolean.union(boxes, engine="manifold")
    if not body.is_volume:
        raise ValueError("Invalid box union")
    return tag_box_shell(body, boxes)


def align_centers(child, parent, axes="xyz"):
    """Return a translated copy using the SDK's AABB convention."""
    offset = placement.align_centers(child.bounds.tolist(), parent.bounds.tolist(), axes=axes)
    return child.copy().apply_translation(offset.xyz)
