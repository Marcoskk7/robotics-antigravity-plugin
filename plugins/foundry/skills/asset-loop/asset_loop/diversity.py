"""Optional sampled surface shape diversity report for eval runs.

describe() samples the zero-pose surfaces of all parts with a private fixed-seed
generator. It does not use global RNG state. Each sample is centred and divided
by its RMS radius so shape is compared independently of size. Raw size is kept
separately as `scale` in metres plus bounding extents.

report() compares normalized shapes by symmetric Chamfer distance: the mean of
the two nearest-neighbour directions, computed with scipy cKDTree.
Area-weighted sampling of a surface with normalized area A and N points has an
expected nearest-neighbour noise floor of about 0.5*sqrt(A/N), even for
identical shapes with different triangulations. A pair is a near duplicate when the structural signatures match, the RMS sizes differ by at most 10%, and
its Chamfer distance is at most NEAR_FACTOR times the larger floor.

Orientation is not normalized because generators share a canonical frame.
Each pair costs two O(N log N) queries. When a batch has more than MAX_PAIRS
possible pairs, each asset is compared only with its k = MAX_PAIRS // n closest
candidates by a cheap covariance/radial signature. In that case, true nearest
neighbours can be missed and `exhaustive` is false.
"""
import numpy as np
from scipy.spatial import cKDTree

POINTS = 1024
NEAR_FACTOR = 1.25
SCALE_TOL = 0.10
MAX_PAIRS = 4096
SEED = 0


def describe(sample):
    if not sample.parts:
        raise ValueError("describe requires loaded zero-pose parts; run load_ir first")
    names = sorted(sample.parts)
    tris = np.concatenate([np.asarray(sample.parts[k].triangles, float) for k in names])
    area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2
    rng = np.random.default_rng(SEED)
    face = rng.choice(len(tris), POINTS, p=area / area.sum())
    uv = rng.random((POINTS, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    tri = tris[face]
    pts = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    pts -= pts.mean(0)
    rms = float(np.sqrt((pts ** 2).sum(1).mean()))
    pts /= rms
    radial = np.histogram(np.linalg.norm(pts, axis=1), bins=8, range=(0, 3))[0] / POINTS
    bounds = np.array([sample.parts[k].bounds for k in names])
    extents = bounds[:, 1].max(0) - bounds[:, 0].min(0)
    joints = sample.joints or []
    finishes = sample.finishes or {}
    materials = sorted({(str(f["material"]), round(float(f["density_kg_m3"]), 3),
                         tuple(round(float(v), 4) for v in f["friction"])) for f in finishes.values()})
    return dict(points=pts.astype(np.float32), area=float(area.sum() / rms ** 2), scale=rms,
                extents=[float(v) for v in extents],
                signature=np.r_[np.sort(np.linalg.eigvalsh(np.cov(pts.T))), radial],
                structure=(len(names), len(sample.links or {}) or 1,
                           tuple(sorted(j["type"] for j in joints))),
                materials=tuple(materials))


def report(items):
    items = sorted(items, key=lambda item: str(item[0]))
    ids, ds = [str(i) for i, _ in items], [d for _, d in items]
    n = len(ds)
    out = dict(count=n, points=POINTS, near_factor=NEAR_FACTOR, scale_tolerance=SCALE_TOL,
               max_pairs=MAX_PAIRS, distinct_structures=len({d["structure"] for d in ds}),
               distinct_materials=len({d["materials"] for d in ds}),
               scale_range_m=[float(min(d["scale"] for d in ds)), float(max(d["scale"] for d in ds))] if ds else None)
    if n < 2:
        return dict(out, exhaustive=True, compared_pairs=0, near_duplicate_rate=0.0,
                    scale_only_variants=0, duplicate_ids=[], nearest={})
    trees = [cKDTree(d["points"]) for d in ds]
    floor = [0.5 * np.sqrt(d["area"] / POINTS) for d in ds]
    exhaustive = n * (n - 1) // 2 <= MAX_PAIRS
    if exhaustive:
        pairs = {(i, j) for i in range(n) for j in range(i + 1, n)}
    else:
        sig = np.array([d["signature"] for d in ds])
        _, nb = cKDTree(sig).query(sig, max(1, MAX_PAIRS // n) + 1)
        pairs = {(min(i, int(j)), max(i, int(j))) for i in range(n) for j in nb[i] if j != i}
    best = [(np.inf, None)] * n
    duplicates, scaled_only = set(), set()
    for i, j in sorted(pairs):
        dist = 0.5 * (trees[j].query(ds[i]["points"])[0].mean() + trees[i].query(ds[j]["points"])[0].mean())
        if ds[i]["structure"] == ds[j]["structure"] and dist <= NEAR_FACTOR * max(floor[i], floor[j]):
            size_gap = abs(np.log(ds[i]["scale"] / ds[j]["scale"]))
            (scaled_only if size_gap > np.log1p(SCALE_TOL) else duplicates).update([i, j])
        for a, b in ((i, j), (j, i)):
            if dist < best[a][0]:
                best[a] = (float(dist), b)
    nearest = {}
    for i, (dist, j) in enumerate(best):
        if j is None:
            continue
        dup = dist <= NEAR_FACTOR * max(floor[i], floor[j])
        ratio = ds[i]["scale"] / ds[j]["scale"]
        scaled = abs(np.log(ratio)) > np.log1p(SCALE_TOL)
        dup = dup and not scaled and ds[i]["structure"] == ds[j]["structure"]
        nearest[ids[i]] = dict(neighbour=ids[j], chamfer=round(dist, 5),
                               floor=round(float(max(floor[i], floor[j])), 5), near_duplicate=bool(dup),
                               scale_ratio=round(float(ratio), 4),
                               same_structure=ds[i]["structure"] == ds[j]["structure"],
                               same_materials=ds[i]["materials"] == ds[j]["materials"])
    return dict(out, exhaustive=exhaustive, compared_pairs=len(pairs), near_duplicate_rate=len(duplicates) / n,
                duplicate_ids=sorted(ids[i] for i in duplicates),
                scale_only_variants=len(scaled_only - duplicates), nearest=nearest)