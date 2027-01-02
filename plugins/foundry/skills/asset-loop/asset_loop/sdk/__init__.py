"""Portable helpers for writing procedural Asset Loop generators."""
import math
import random

import numpy as np
import trimesh
from .precision import circle_segments

GROUPS = ("absolute", "relative", "discrete")
_SURFACE = dict(solref=[0.006, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
MATERIALS = {
    "ceramic": dict(density_kg_m3=2400., rgba=[.94, .92, .87, 1.], metallic=0., roughness=.25, specular=.6, shininess=.75, friction=[.45, .004, .0001]),
    "glass": dict(density_kg_m3=2230., rgba=[.16, .20, .22, 1.], metallic=0., roughness=.15, specular=.8, shininess=.85, friction=[.4, .004, .0001]),
    "steel": dict(density_kg_m3=7850.0, rgba=[0.60, 0.61, 0.63, 1.0], metallic=1.0, roughness=0.3, specular=0.8, shininess=0.8, friction=[0.5, 0.005, 0.0001]),
    "aluminum": dict(density_kg_m3=2700.0, rgba=[0.77, 0.78, 0.80, 1.0], metallic=1.0, roughness=0.4, specular=0.7, shininess=0.6, friction=[0.6, 0.005, 0.0001]),
    "rubber": dict(density_kg_m3=1100.0, rgba=[0.08, 0.08, 0.08, 1.0], metallic=0.0, roughness=0.9, specular=0.1, shininess=0.1, friction=[1.2, 0.01, 0.0002]),
    "plastic": dict(density_kg_m3=1200.0, rgba=[0.80, 0.10, 0.10, 1.0], metallic=0.0, roughness=0.5, specular=0.4, shininess=0.4, friction=[0.7, 0.005, 0.0001]),
    "wood": dict(density_kg_m3=700.0, rgba=[0.62, 0.43, 0.24, 1.0], metallic=0.0, roughness=0.7, specular=0.2, shininess=0.2, friction=[0.6, 0.005, 0.0001]),
}


def box(extents, center=(0.0, 0.0, 0.0)):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def cylinder(radius, height, center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), sections=None):
    if sections is None:
        sections = circle_segments(radius, 32, 64)
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis))
    mesh.apply_translation(center)
    return mesh


def ring(r_inner, r_outer, height, center=(0.0, 0.0, 0.0)):
    mesh = trimesh.creation.annulus(r_min=r_inner, r_max=r_outer, height=height,
                                    sections=circle_segments(r_outer))
    mesh.apply_translation(center)
    return mesh


def finish(material, **overrides):
    """Return a complete finish dict from a material preset plus overrides."""
    base = {key: list(value) if isinstance(value, list) else value for key, value in MATERIALS[material].items()}
    base.update(material=material, **{key: list(value) for key, value in _SURFACE.items()})
    base.update(overrides)
    base["rgba"] = [min(1.0, max(0.0, float(c))) for c in base["rgba"]]
    for key in ("metallic", "roughness", "specular", "shininess"):
        base[key] = min(1.0, max(0.0, float(base[key])))
    return base


def shade(rgba, factor):
    return [min(1.0, max(0.0, c * factor)) for c in rgba[:3]] + [rgba[3]]


def sample_params(space, seed, overrides=None):
    """Draw a flat parameter dict deterministically, then apply validated overrides."""
    unknown = set(space) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown parameter groups: {sorted(unknown)}")
    rng, out, where = random.Random(seed), {}, {}
    for group in GROUPS:
        for name in sorted(space.get(group, {})):
            spec = space[group][name]
            if name in where:
                raise ValueError(f"duplicate parameter: {name}")
            where[name] = group
            if not isinstance(spec, (list, tuple)) or not spec:
                raise ValueError(f"Expected nonempty options or bounds for {name}")
            if group == "discrete":
                out[name] = rng.choice(spec)
            else:
                if len(spec) != 2 or not all(map(math.isfinite, spec)) or spec[0] >= spec[1]:
                    raise ValueError(f"Expected finite increasing bounds for {name}")
                out[name] = rng.uniform(*spec)
    for name, value in (overrides or {}).items():
        if name not in where:
            raise ValueError(f"unknown parameter: {name}")
        spec = space[where[name]][name]
        if where[name] == "discrete":
            if not any(type(v) is type(value) and v == value for v in spec):
                raise ValueError(f"{name}={value!r} not in {list(spec)}")
        else:
            value = float(value)
            if not (math.isfinite(value) and float(spec[0]) <= value <= float(spec[1])):
                raise ValueError(f"{name}={value} outside {list(spec)}")
        out[name] = value
    return out


def joint(name, parent, child, kind, origin, axis, limits, damping=0.0, frictionloss=0.0):
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.linalg.norm(axis):
        raise ValueError("Expected a finite nonzero 3D axis")
    axis = axis / np.linalg.norm(axis)
    return dict(name=name, parent=parent, child=child, type=kind, origin=[float(v) for v in origin],
                axis=axis.tolist(), range=[float(limits[0]), float(limits[1])], damping=float(damping), frictionloss=float(frictionloss))
