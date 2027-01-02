import numpy as np

from asset_loop.probes import collision_rays, vertical_hits


def _width(bounds, axis, cross, position):
    covering = [b for b in bounds if b[0][axis] <= position <= b[1][axis]]
    return max((b[1][cross] for b in covering), default=0.0) - min((b[0][cross] for b in covering), default=0.0)


def check(sample):
    parts = sample.parts or {}
    if not parts:
        return {"pass_": False, "reason": "no parts"}
    bounds = [np.asarray(mesh.bounds) for mesh in parts.values()]
    lo = np.min([b[0] for b in bounds], axis=0)
    hi = np.max([b[1] for b in bounds], axis=0)
    size = hi - lo
    axis = int(np.argmax(size[:2]))
    cross = 1 - axis
    span = float(size[axis])
    mid = _width(bounds, axis, cross, lo[axis] + 0.5 * span)
    head = max(_width(bounds, axis, cross, lo[axis] + 0.05 * span), _width(bounds, axis, cross, hi[axis] - 0.05 * span))
    elongation = span / max(float(size[cross]), 1e-9)
    flatness = float(size[2]) / max(float(size[cross]), 1e-9)
    head_ratio = head / max(mid, 1e-9)
    if "head_center" not in sample.sites:
        return dict(pass_=False, reason="Missing head_center site")
    x, y, _ = sample.sites["head_center"]["pos"]
    triangles = np.concatenate([m.triangles for m in parts.values()])
    with collision_rays(sample) as cast:
        clear = not len(vertical_hits(triangles, (x, y))) and (cast is None or cast(2, x, y) is None)
    passed = elongation >= 2.5 and flatness <= 0.6 and head_ratio >= 1.2 and clear
    return {"pass_": bool(passed), "elongation": elongation, "flatness": flatness,
            "head_ratio": head_ratio, "head_center_clear": clear}
