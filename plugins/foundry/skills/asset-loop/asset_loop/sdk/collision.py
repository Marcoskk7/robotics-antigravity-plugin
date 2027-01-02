"""Articraft primitive collision descriptors in the plugin rest frame."""
import trimesh
from .._articraft._core.v0 import collision_helpers, exact_collisions
from .._articraft._core.v0.types import Box, Cylinder, Sphere


def primitive_mesh(collision):
    shape = collision.geometry
    if isinstance(shape, Box):
        mesh = trimesh.creation.box(shape.size)
    elif isinstance(shape, Cylinder):
        mesh = trimesh.creation.cylinder(shape.radius, shape.length, sections=16).convex_hull
    elif isinstance(shape, Sphere):
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=shape.radius)
    else:
        raise TypeError(f"Unsupported primitive {type(shape).__name__}")
    transform = trimesh.transformations.euler_matrix(*collision.origin.rpy)
    transform[:3, 3] = collision.origin.xyz
    return mesh.apply_transform(transform)


def box_walls(inner_size, wall, floor):
    return [primitive_mesh(c) for c in collision_helpers.make_hollow_box_collisions(
        inner_size=inner_size, wall_thickness=wall, floor_thickness=floor)]


def cylinder_walls(radius, height, wall, floor, segments=24):
    return [primitive_mesh(c) for c in collision_helpers.make_hollow_cylinder_wall_collisions(
        inner_radius=radius, height=height, wall_thickness=wall,
        floor_thickness=floor, segments=segments)]
