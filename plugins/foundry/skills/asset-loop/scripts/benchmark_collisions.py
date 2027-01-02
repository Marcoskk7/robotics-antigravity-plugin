"""Compare upright cylindrical proxies against a shared visual mesh in SI units."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from asset_loop import quality
from asset_loop.sdk import geometry, collision


def evaluate(mesh, kind, r, h, wall, floor):
    start = time.perf_counter()
    if kind == "sdk":
        hulls = collision.cylinder_walls(r, h, wall, floor)
    else:
        body = mesh.copy()
        if kind == "coacd":
            body.metadata.clear()
        routes = {}
        hulls = [m for _, m in quality.collision_hulls({"body": body}, routes=routes)]
        assert routes["body"]["method"] == kind
    elapsed = time.perf_counter() - start
    assert len(hulls) <= 32 and all(len(m.vertices) <= 32 and m.is_volume for m in hulls)
    # Intersect horizontal rays from the bore with every convex half-space.
    # Retain only intervals with nonzero thickness.
    angles = np.arange(144) * np.pi / 72
    directions = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    distances = []
    for z in np.linspace(floor + .001, h - .001, 5):
        nearest = np.full(len(angles), np.inf)
        for hull in hulls:
            eq = ConvexHull(hull.vertices).equations
            dot = directions @ eq[:, :3].T
            rhs = -eq[:, 3] - z * eq[:, 2]
            plane = np.divide(rhs, dot, out=np.zeros_like(dot), where=np.abs(dot) > 1e-10)
            lo = np.maximum(0, np.where(dot < -1e-10, plane, -np.inf).max(1))
            hi = np.where(dot > 1e-10, plane, np.inf).min(1)
            ok = (hi > lo) & ~np.any((np.abs(dot) <= 1e-10) & (rhs < -1e-10), axis=1)
            nearest[ok] = np.minimum(nearest[ok], lo[ok])
        # Exact distance to the 48-sided visual bore.
        delta = angles % (2*np.pi/48) - np.pi/48
        distances.extend(np.abs(nearest - r*np.cos(np.pi/48)/np.cos(delta)))
    errors = np.asarray(distances)
    hits = errors[np.isfinite(errors)]
    return dict(route=kind, hulls=len(hulls), seconds=elapsed,
                missed=int(len(errors)-len(hits)), rays=len(errors),
                bore_p95_mm=float(1000*np.percentile(hits, 95)) if len(hits) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for r,h,w,f in [(.04,.09,.004,.006),(.06,.05,.003,.005),(.095,.12,.002,.004)]:
        mesh = geometry.lathe([(0,0),(r+w,0),(r+w,h),(r,h),(r,f),(0,f)],segments=48)
        for route in ("lathe","sdk","coacd"):
            rows.append(dict(radius=r, **evaluate(mesh,route,r,h,w,f)))
    with args.out.open("x") as fp:
        json.dump(rows, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
