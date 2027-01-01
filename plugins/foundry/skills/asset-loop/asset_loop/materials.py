import numpy as np


def validate_finishes(raw, timestep=.002):
    finishes = [dict(f) for f in raw.values()]
    for finish in finishes:
        finish["material"] = finish.get("material", finish.get("material_family", "unknown"))
        friction = np.asarray(finish["friction"], dtype=float).reshape(-1)
        if len(friction) == 1:
            friction = np.r_[friction, .005, .0001]
        if len(friction) != 3 or not np.isfinite(friction).all() or min(friction) < 0:
            raise ValueError("Invalid friction")
        finish["friction"] = friction.tolist()
    densities = [float(f["density_kg_m3"]) for f in finishes]
    if not np.isfinite(densities).all() or min(densities) <= 0:
        raise ValueError("Invalid physical material")
    for key, size in (("solref", 2), ("solimp", 5)):
        values = [np.asarray(f[key], dtype=float) for f in finishes]
        if any(v.shape != (size,) or not np.isfinite(v).all() for v in values):
            raise ValueError(f"Invalid {key}")
        for v in values:
            if key == "solref" and (v[0] < 2 * max(.002, timestep) or v[1] <= 0):
                raise ValueError("solref needs time constant >= 2 timesteps and positive damping")
            if key == "solimp":
                dmin, dmax, width, midpoint, power = v
                if not (0 < dmin <= dmax < 1 and width > 0 and 0 < midpoint < 1 and power >= 1):
                    raise ValueError("Invalid impedance")
    for finish in finishes:
        finish.setdefault("specular", .5)
        finish.setdefault("shininess", 1. - float(finish.get("roughness", .5)))
        spec = float(finish["specular"])
        shine = float(finish["shininess"])
        finish.setdefault("metallic", 0.)
        finish.setdefault("roughness", 1. - shine)
        if not all(0 <= float(finish[k]) <= 1 for k in ("metallic", "roughness")):
            raise ValueError("Invalid metallic or roughness")
        rgba = np.asarray(finish["rgba"], dtype=float)
        if not (0 <= spec <= 1 and 0 <= shine <= 1 and rgba.shape == (4,)
                and np.isfinite(rgba).all() and ((rgba >= 0) & (rgba <= 1)).all()):
            raise ValueError("Invalid visual finish")
    return dict(zip(raw, finishes))
