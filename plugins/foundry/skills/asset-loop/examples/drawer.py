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
    width = float(rng.uniform(0.28, 0.32))
    depth = float(rng.uniform(0.23, 0.26))
    height = float(rng.uniform(0.13, 0.15))
    wall = 0.010
    gap = 0.003
    drawer_wall = 0.008
    half_x = width / 2.0
    half_y = depth / 2.0
    inner_x = half_x - wall - gap
    drawer_z0 = wall + gap
    drawer_z1 = height - wall - gap - 0.012
    drawer_back = half_y - wall - gap
    drawer_front = -half_y - 0.005
    parts = {
        "cabinet": _slab([-half_x, -half_y, 0.0], [half_x, half_y, wall]),
        "cabinet_top": _slab([-half_x, -half_y, height - wall], [half_x, half_y, height]),
        "cabinet_left": _slab([-half_x, -half_y, wall], [-half_x + wall, half_y, height - wall]),
        "cabinet_right": _slab([half_x - wall, -half_y, wall], [half_x, half_y, height - wall]),
        "cabinet_back": _slab([-half_x + wall, half_y - wall, wall], [half_x - wall, half_y, height - wall]),
        "drawer": _slab([-inner_x, drawer_front, drawer_z0], [inner_x, drawer_back, drawer_z0 + drawer_wall]),
        "drawer_left": _slab([-inner_x, drawer_front, drawer_z0 + drawer_wall], [-inner_x + drawer_wall, drawer_back, drawer_z1]),
        "drawer_right": _slab([inner_x - drawer_wall, drawer_front, drawer_z0 + drawer_wall], [inner_x, drawer_back, drawer_z1]),
        "drawer_back": _slab([-inner_x + drawer_wall, drawer_back - drawer_wall, drawer_z0 + drawer_wall], [inner_x - drawer_wall, drawer_back, drawer_z1]),
        "drawer_front": _slab([-half_x, drawer_front - 0.012, gap], [half_x, drawer_front + 0.002, height - gap]),
        "drawer_handle": _slab([-0.045, drawer_front - 0.030, height / 2.0 - 0.008],
                               [0.045, drawer_front - 0.011, height / 2.0 + 0.008]),
    }
    plywood = _finish("birch plywood", [0.80, 0.68, 0.50, 1.0], [0.6, 0.005, 0.0001], 680.0, 0.0, 0.7, 0.2, 0.25)
    pine = _finish("pine", [0.86, 0.72, 0.52, 1.0], [0.55, 0.005, 0.0001], 500.0, 0.0, 0.75, 0.2, 0.2)
    aluminum = _finish("brushed aluminum", [0.75, 0.76, 0.78, 1.0], [0.45, 0.005, 0.0001], 2700.0, 1.0, 0.35, 0.7, 0.7)
    finishes = {}
    for name in parts:
        if name.startswith("cabinet"):
            finishes[name] = dict(plywood)
        elif name == "drawer_handle":
            finishes[name] = dict(aluminum)
        else:
            finishes[name] = dict(pine)
    links = {
        "cabinet": [name for name in parts if name.startswith("cabinet")],
        "drawer": [name for name in parts if name.startswith("drawer")],
    }
    travel = 0.75 * (drawer_back - drawer_front)
    joints = [{
        "name": "drawer_slide",
        "parent": "cabinet",
        "child": "drawer",
        "type": "slide",
        "axis": [0.0, -1.0, 0.0],
        "origin": [0.0, drawer_front, drawer_z0],
        "range": [0.0, float(travel)],
        "damping": 1.0,
        "frictionloss": 0.05,
    }]
    sites = {
        "drawer_handle": {"part": "drawer", "pos": [0.0, drawer_front - 0.030, height / 2.0], "xyaxes": [1, 0, 0, 0, 0, 1]},
        "cabinet_top_center": {"pos": [0.0, 0.0, height]},
        "drawer_inside": {"part": "drawer", "pos": [0.0, (drawer_front + drawer_back) / 2.0, drawer_z0 + drawer_wall]},
    }
    metadata = {
        "category": "drawer_cabinet",
        "seed": int(seed),
        "units": "meters",
        "up_axis": "Z",
        "pose": "closed_on_table",
        "deterministic": True,
        "width_m": width,
        "depth_m": depth,
        "height_m": height,
        "clearance_m": gap,
        "drawer_travel_m": float(travel),
    }
    return {"parts": parts, "finishes": finishes, "sites": sites, "metadata": metadata,
            "links": links, "joints": joints}
