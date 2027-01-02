import numpy as np
import trimesh


def _slab(low, high):
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    mesh = trimesh.creation.box(extents=high - low)
    mesh.apply_translation((low + high) / 2.0)
    return mesh


def _finish(material, rgba, friction, density, metallic, roughness, specular, shininess):
    return {
        "material": material,
        "rgba": list(rgba),
        "friction": list(friction),
        "solref": [0.006, 1.0],
        "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
        "density_kg_m3": density,
        "metallic": metallic,
        "roughness": roughness,
        "specular": specular,
        "shininess": shininess,
    }


def build(seed):
    rng = np.random.default_rng(int(seed))
    width = float(rng.uniform(0.18, 0.22))
    depth = float(rng.uniform(0.13, 0.15))
    height = float(rng.uniform(0.07, 0.09))
    wall = 0.006
    lid_thickness = 0.008
    gap = 0.002
    half_x = width / 2.0
    half_y = depth / 2.0
    lid_z0 = height + gap
    lid_z1 = lid_z0 + lid_thickness
    parts = {
        "box": _slab([-half_x, -half_y, 0.0], [half_x, half_y, wall]),
        "box_front": _slab([-half_x, -half_y, wall], [half_x, -half_y + wall, height]),
        "box_back": _slab([-half_x, half_y - wall, wall], [half_x, half_y, height]),
        "box_left": _slab([-half_x, -half_y + wall, wall], [-half_x + wall, half_y - wall, height]),
        "box_right": _slab([half_x - wall, -half_y + wall, wall], [half_x, half_y - wall, height]),
        "lid": _slab([-half_x, -half_y, lid_z0], [half_x, half_y, lid_z1]),
        "lid_knob": _slab([-0.015, -half_y + 0.008, lid_z1 - 0.001], [0.015, -half_y + 0.020, lid_z1 + 0.010]),
    }
    oak = _finish("oak wood", [0.66, 0.47, 0.28, 1.0], [0.6, 0.005, 0.0001], 700.0, 0.0, 0.65, 0.25, 0.3)
    cherry = _finish("cherry wood", [0.55, 0.30, 0.18, 1.0], [0.6, 0.005, 0.0001], 600.0, 0.0, 0.6, 0.3, 0.35)
    brass = _finish("brass", [0.78, 0.62, 0.30, 1.0], [0.45, 0.005, 0.0001], 8500.0, 1.0, 0.3, 0.8, 0.8)
    finishes = {}
    for name in parts:
        if name.startswith("box"):
            finishes[name] = dict(oak)
        elif name == "lid_knob":
            finishes[name] = dict(brass)
        else:
            finishes[name] = dict(cherry)
    links = {
        "box": [name for name in parts if name.startswith("box")],
        "lid": ["lid", "lid_knob"],
    }
    joints = [{
        "name": "lid_hinge",
        "parent": "box",
        "child": "lid",
        "type": "hinge",
        "axis": [-1.0, 0.0, 0.0],
        "origin": [0.0, half_y, lid_z0],
        "range": [0.0, 1.75],
        "damping": 0.05,
        "frictionloss": 0.01,
    }]
    sites = {
        "lid_knob": {"part": "lid", "pos": [0.0, -half_y + 0.014, lid_z1 + 0.010], "xyaxes": [1, 0, 0, 0, 1, 0]},
        "hinge_axis": {"pos": [0.0, half_y, lid_z0], "xyaxes": [0, 1, 0, 0, 0, 1]},
        "box_inside": {"pos": [0.0, 0.0, wall]},
    }
    metadata = {
        "category": "hinged_box",
        "seed": int(seed),
        "units": "meters",
        "up_axis": "Z",
        "pose": "closed_on_table",
        "deterministic": True,
        "width_m": width,
        "depth_m": depth,
        "height_m": height,
        "lid_gap_m": gap,
        "lid_open_max_rad": 1.75,
    }
    return {"parts": parts, "finishes": finishes, "sites": sites, "metadata": metadata,
            "links": links, "joints": joints}
