"""Composable local-frame probes. The universal connectivity gate always runs."""
from contextlib import contextmanager

import numpy as np
import trimesh


def check_part_attachment(parts):
    meshes = list(parts.values())
    solid = meshes[0] if len(meshes) == 1 else trimesh.boolean.union(meshes, engine="manifold")
    return dict(pass_=bool(solid.is_volume and solid.body_count == 1),
                components=int(solid.body_count), volume=float(solid.volume))


def vertical_hits(triangles, xy):
    """Distinct intersections of a vertical line with a triangle mesh."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u, v = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    d = np.asarray(xy) - a[:, :2]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(det) > 1e-16
    det = np.where(valid, det, 1.)
    s = (d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) / det
    valid &= (s >= -1e-10) & (t >= -1e-10) & (s + t <= 1 + 1e-10)
    z = a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2])
    return np.unique(np.round(z[valid], 9))


@contextmanager
def collision_rays(sample):
    if sample.model is None:
        if not sample.hulls:
            yield None
            return
        triangles = np.concatenate([h.triangles for _, h in sample.hulls])
        def cast(axis, a, b):
            if axis == 2:
                hits = vertical_hits(triangles, np.array([a, b]))
                return hits[-1] if len(hits) else None
            hits = vertical_hits(triangles[..., [0, 2, 1]], np.array([a, b]))
            return hits[0] if len(hits) else None
        yield cast
        return
    import mujoco
    model = sample.model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rot = data.xmat[1].reshape(3, 3)
    ids = model.geom_group == 3
    alpha = model.geom_rgba[ids, 3].copy()
    groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    hi = max(m.bounds[1, 2] for m in sample.parts.values()) + .05
    low = min(m.bounds[0, 1] for m in sample.parts.values()) - .05

    def cast(axis, a, b):
        start = [a, b, hi] if axis == 2 else [a, low, b]
        direction = [0., 0., -1.] if axis == 2 else [0., 1., 0.]
        dist = mujoco.mj_ray(model, data, data.xpos[1] + rot @ start, rot @ direction,
                             groups, 1, -1, np.array([-1], dtype=np.int32))
        return None if dist < 0 else start[axis] + direction[axis] * dist

    try:
        model.geom_rgba[ids, 3] = 1
        yield cast
    finally:
        model.geom_rgba[ids, 3] = alpha


def check_through_hole(parts, part, ray=None, size=128, min_fraction=.90, max_rays=800):
    """Compare the mesh XZ handle hole with +Y MuJoCo rays against collision group 3."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    low, high = parts[part].bounds
    margin = .05 * float(max(high[0] - low[0], high[2] - low[2]))
    x0, x1, z0, z1 = low[0] - margin, high[0] + margin, low[2] - margin, high[2] + margin
    scale = (size - 1) / max(x1 - x0, z1 - z0)
    image = Image.new("1", (int((x1 - x0) * scale) + 1, int((z1 - z0) * scale) + 1), 0)
    draw = ImageDraw.Draw(image)
    triangles = np.concatenate([m.triangles for m in parts.values()])
    pixels = np.stack([(triangles[..., 0] - x0) * scale, (z1 - triangles[..., 2]) * scale], -1)
    for triangle in pixels.tolist():
        draw.polygon([tuple(p) for p in triangle], fill=1, outline=1)
    solid = np.array(image, dtype=bool)
    labels, count = ndimage.label(~solid)
    border = set(np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist())
    inner = [k for k in range(1, count + 1) if k not in border]
    if not inner:
        return dict(pass_=False, reason="No enclosed handle opening in mesh silhouette")
    areas = ndimage.sum(np.ones_like(labels), labels, inner)
    hole = labels == inner[int(np.argmax(areas))]
    center = np.unravel_index(np.argmax(ndimage.distance_transform_edt(hole)), hole.shape)
    rows, cols = np.nonzero(hole)
    pick = np.linspace(0, len(rows) - 1, min(max_rays, len(rows))).astype(int)
    rows, cols = np.r_[center[0], rows[pick]], np.r_[center[1], cols[pick]]
    xs, zs = x0 + cols / scale, z1 - rows / scale
    if ray is None:
        return dict(pass_=True, mesh_hole_area_m2=float(hole.sum() / scale ** 2),
                    center_xz=[float(xs[0]), float(zs[0])], collision_checked=False)
    clear = [ray(1, x, z) is None for x, z in zip(xs, zs)]
    clear = np.asarray(clear, dtype=bool)
    fraction = float(clear[1:].mean()) if len(clear) > 1 else 0.
    center_clear = bool(clear[0])
    ok = center_clear and fraction >= min_fraction
    return dict(pass_=bool(ok), mesh_hole_area_m2=float(hole.sum() / scale ** 2),
                collision_checked=True, preserved_fraction=fraction, center_clear=center_clear,
                center_xz=[float(xs[0]), float(zs[0])], rays=int(len(clear)),
                min_fraction=min_fraction,
                reason="ok" if ok else "Collision hulls block the handle opening")


def check_cavity(body, ray=None):
    low, high = body.bounds
    center = (low[:2] + high[:2]) / 2
    radius = float(np.min(high[:2] - low[:2]) / 2)
    distances, errors = [], []
    samples = [(0.013, .017)] + [(r * np.cos(a), r * np.sin(a))
              for r in (.35, .65) for a in np.linspace(.13, 2 * np.pi + .13, 8, endpoint=False)]
    for dx, dy in samples:
        xy = center + radius * np.array([dx, dy])
        hits = vertical_hits(body.triangles, xy)
        actual = hits[-1] if len(hits) >= 2 else None
        surface = ray(2, *xy) if ray else actual
        distances.append(None if surface is None else float(high[2] - surface))
        errors.append(None if surface is None or actual is None else abs(float(surface - actual)))
    tolerance = max(.002, .02 * float(high[2] - low[2]))
    ok = all(d is not None and .2 * (high[2] - low[2]) <= d <= high[2] - low[2] + .001
             for d in distances) and all(e is not None and e <= tolerance for e in errors)
    return dict(pass_=bool(ok), sampled_depth_m=distances, surface_error_m=errors,
                tolerance_m=tolerance)


PROFILES = {"rigid_general": (), "open_vessel": ("cavity",),
            "handled_vessel": ("cavity", "through_hole")}


def evaluate(sample):
    parts = sample.parts
    results = {}
    with collision_rays(sample) as ray:
        for item in (*PROFILES[sample.profile], *sample.probes):
            kind, _, key = item.partition(":")
            if kind == "cavity":
                name = key or ("body" if "body" in parts else next(iter(parts)))
                results[item] = check_cavity(parts[name], ray)
            elif kind == "through_hole":
                name = key or ("handle" if "handle" in parts else next(iter(parts)))
                results[item] = check_through_hole(parts, name, ray)
            elif kind == "part_attachment":
                results[item] = check_part_attachment(parts)
            else:
                raise ValueError(f"Unknown probe {kind}")
    return dict(pass_=all(r["pass_"] for r in results.values()), results=results)
