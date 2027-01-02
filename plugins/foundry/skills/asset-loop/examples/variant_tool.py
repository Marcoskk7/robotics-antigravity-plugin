import numpy as np

from asset_loop.sdk.geometry import rounded_box
from asset_loop.sdk import finish, ring, sample_params, shade

PARAMETER_SPACE = {
    "absolute": {"length": [0.15, 0.30]},
    "relative": {"ratio": [0.18, 0.26]},
    "discrete": {"style": ["open_jaw", "box_ring"]},
}


def build(seed, params=None):
    p = sample_params(PARAMETER_SPACE, seed, params)
    length, style = p["length"], p["style"]
    head = p["ratio"] * length
    thick = max(0.005, 0.035 * length)
    width = 0.1 * length
    tip = length / 2.0
    rng = np.random.default_rng(seed)
    polish = float(rng.uniform(0.0, 1.0))
    steel = finish("steel", rgba=shade([0.55, 0.56, 0.58, 1.0], 0.85 + 0.3 * polish),
                   roughness=0.45 - 0.3 * polish, specular=0.5 + 0.4 * polish, shininess=0.4 + 0.5 * polish)
    grip_rgba = [[0.75, 0.10, 0.08, 1.0], [0.10, 0.25, 0.65, 1.0], [0.08, 0.08, 0.08, 1.0]][int(rng.integers(3))]
    parts = {
        "grip": rounded_box([0.45 * length, 1.15 * width, 1.3 * thick], 0.45 * width, [-0.25 * length, 0.0, 0.65 * thick]),
        "handle": rounded_box([length, width, thick], 0.16 * width, [0.0, 0.0, thick / 2.0]),
    }
    if style == "open_jaw":
        parts["jaw_bridge"] = rounded_box([0.35 * head, head, thick], 0.16 * head, [tip + 0.15 * head, 0.0, thick / 2.0])
        for side, sign in (("upper", 1.0), ("lower", -1.0)):
            parts[f"jaw_{side}"] = rounded_box([0.6 * head, 0.3 * head, thick], 0.06 * head, [tip + 0.6 * head, sign * 0.35 * head, thick / 2.0])
        opening = 0.4 * head
    else:
        parts["ring"] = ring(0.25 * head, 0.5 * head, thick, [tip + 0.45 * head, 0.0, thick / 2.0])
        opening = 0.5 * head
    finishes = {name: dict(steel) for name in parts}
    finishes["grip"] = finish("rubber", rgba=grip_rgba, roughness=0.85 + 0.1 * (1.0 - polish))
    sites = {
        "grip_center": {"pos": [-0.25 * length, 0.0, 1.3 * thick], "xyaxes": [1, 0, 0, 0, 1, 0]},
        "head_center": {"pos": [tip + 0.45 * head, 0.0, thick]},
    }
    metadata = {
        "category": "wrench",
        "seed": int(seed),
        "units": "meters",
        "up_axis": "Z",
        "pose": "lying_flat",
        "deterministic": True,
        "parameters": p,
        "materials": {"body": "steel", "grip": "rubber"},
        "design": {"head_type": "open_jaw" if style == "open_jaw" else "box_ring", "opening_m": opening,
                   "linked": "head, thickness, and width scale with length", "polish": polish},
    }
    return {"parts": parts, "finishes": finishes, "sites": sites, "metadata": metadata, "joints": []}
