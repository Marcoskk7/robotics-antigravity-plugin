import numpy as np
import trimesh


def _box(extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation([center[0], center[1], extents[2] / 2.0])
    return mesh


def _finish(material, rgba, friction, density, metallic, roughness, specular, shininess):
    return {
        "material": material,
        "rgba": list(rgba),
        "friction": list(friction),
        "solref": [0.006, 1.0],
        "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
        "density_kg_m3": density,
        "metallic": metallic,
        "roughness": roughness,
        "specular": specular,
        "shininess": shininess,
    }


def build(seed):
    width = float(np.random.default_rng(seed).uniform(.034, .039))
    parts = {
        "shaft": _box([0.30, 0.030, 0.020], [0.000, 0.0]),
        "grip": _box([0.12, width, 0.026], [-0.100, 0.0]),
        "head": _box([0.04, 0.120, 0.030], [0.160, 0.0]),
    }
    finishes = {
        "shaft": _finish("wood", [0.62, 0.43, 0.24, 1.0], [0.6, 0.005, 0.0001], 700.0, 0.0, 0.7, 0.2, 0.2),
        "grip": _finish("rubber", [0.08, 0.08, 0.08, 1.0], [1.2, 0.01, 0.0002], 1100.0, 0.0, 0.9, 0.1, 0.1),
        "head": _finish("steel", [0.55, 0.56, 0.58, 1.0], [0.5, 0.005, 0.0001], 7850.0, 1.0, 0.3, 0.8, 0.8),
    }
    sites = {
        "grip_center": {"pos": [-0.100, 0.0, 0.013], "xyaxes": [1, 0, 0, 0, 1, 0]},
        "head_strike": {"pos": [0.160, 0.060, 0.015], "xyaxes": [1, 0, 0, 0, 0, 1]},
        "shaft_center": {"pos": [0.000, 0.0, 0.020]},
    }
    metadata = {
        "category": "hammer",
        "seed": int(seed),
        "units": "meters",
        "up_axis": "Z",
        "pose": "lying_flat",
        "deterministic": True,
    }
    return {"parts": parts, "finishes": finishes, "sites": sites, "metadata": metadata, "joints": []}
