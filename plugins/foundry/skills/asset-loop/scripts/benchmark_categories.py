#!/usr/bin/env python3
"""Compare candidate generators against reference webgen generators on the same seeds."""
import argparse
import csv
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
import numpy as np

FIELDS = ["parts", "joints", "params", "triangles", "watertight_parts", "size_x", "size_y", "size_z"]


def gen_dir(ref):
    return next(d for d in (ref / "generators", ref / "src" / "generators") if d.is_dir())


def to_mesh(obj):
    import trimesh
    if isinstance(obj, trimesh.Trimesh):
        return obj
    if hasattr(obj, "to_mesh"):
        raw = obj.to_mesh()
        obj = (raw.vert_properties[:, :3], raw.tri_verts)
    elif isinstance(obj, dict):
        obj = (obj["vertices"], obj["faces"])
    elif hasattr(obj, "vertices"):
        obj = (obj.vertices, obj.faces)
    return trimesh.Trimesh(np.asarray(obj[0], float), np.asarray(obj[1], int), process=True)


def stats(parts, joints, params, target=None):
    meshes = {name: to_mesh(m) for name, m in parts.items()}
    if not meshes:
        raise ValueError("generator returned no parts")
    bounds = np.array([m.bounds for m in meshes.values()])
    size = bounds[:, 1].max(0) - bounds[:, 0].min(0)
    leaky = sorted(n for n, m in meshes.items() if not m.is_watertight)
    preview = {}
    if target:
        try:
            from benchmark_render import render
            render(meshes, target)
            preview["preview"] = target.name
        except Exception as exc:
            preview["render_error"] = f"{type(exc).__name__}: {exc}"
    return dict(**preview, parts=len(meshes), joints=len(joints or []), params=len(params or {}),
                triangles=int(sum(len(m.faces) for m in meshes.values())),
                watertight_parts=len(meshes) - len(leaky), non_watertight=leaky,
                size_x=float(size[0]), size_y=float(size[1]), size_z=float(size[2]))


def attempt(fn):
    try:
        return dict(status="ok", error=None, **fn())
    except Exception as exc:
        return dict(status="error", error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(limit=5), **{f: None for f in FIELDS})


def official_worker(ref, cat, seeds, out_file, previews=None):
    # Load native libraries before the browser-only Pyodide shims.
    import manifold3d, trimesh  # noqa: F401
    sys.path.insert(0, str(ref / "src" if (ref / "src").is_dir() else ref))
    import webgen_stubs  # noqa: F401
    import webgen_runtime as R
    R._patch_sdk()
    from assetengine.loading import load_generator
    loaded = attempt(lambda: {"spec": load_generator(gen_dir(ref).joinpath(cat + ".py").resolve())})

    def build(seed):
        if loaded["status"] != "ok":
            raise RuntimeError(f"load failed: {loaded['error']}")
        R._REGISTRY.clear()
        params = loaded["spec"].sample(seed=seed).values
        model = loaded["spec"].build(params)
        edges = {a.child: a for a in model.articulations}

        def frame(name):
            if name not in edges:
                return np.eye(3), np.zeros(3)
            edge = edges[name]
            rotation, xyz = frame(edge.parent)
            return rotation @ R._rpy_matrix(edge.origin.rpy), xyz + rotation @ edge.origin.xyz
        meshes = {}
        for part in model.parts:
            for i, vis in enumerate(part.visuals):
                verts, faces = R._geometry_arrays(vis.geometry)
                rot, xyz = frame(part.name)
                verts = (verts @ R._rpy_matrix(vis.origin.rpy).T + vis.origin.xyz) @ rot.T + xyz
                meshes[f"{part.name}/{i}/{vis.name}"] = (verts, faces)
        return stats(meshes, model.articulations, dict(params),
                     previews / f"{cat}-official-{seed}.jpg" if previews else None)

    Path(out_file).write_text(json.dumps({str(s): attempt(lambda s=s: build(s)) for s in seeds}))


def run_worker(args, cat, seeds, tmp, candidate=False):
    out_file = tmp / f"{cat}-{candidate}.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--reference", str(args.reference), "--worker", cat,
           "--worker-out", str(out_file), "--count", str(args.count), "--seed-start", str(args.seed_start)]
    if candidate:
        cmd.extend(["--candidates", str(args.candidates.resolve())])
    if args.render:
        cmd.extend(["--render", "--out", str(args.out.resolve())])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=args.timeout)
        reason = f"worker exit {proc.returncode}: {proc.stderr[-800:]}"
    except subprocess.TimeoutExpired:
        reason = f"worker timeout after {args.timeout}s"
    if out_file.is_file():
        return {int(k): v for k, v in json.loads(out_file.read_text()).items()}
    return {s: dict(status="error", error=reason, **{f: None for f in FIELDS}) for s in seeds}


def load_candidate(cdir, cat):
    for path in (cdir / cat / "generator.py", cdir / f"{cat}.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location(f"candidate_{cat}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError(f"no candidate generator for {cat}")


def run_candidate(module, seed, target=None):
    def build():
        spec = getattr(module, "GENERATOR_SPEC", None)
        out = module.build(seed, params=spec.sample(seed)) if spec else module.build(seed)
        return stats(out["parts"], out.get("joints"), (out.get("metadata") or {}).get("parameters"), target)
    return attempt(build)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidates", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--render", action="store_true", help="Save matched clay previews under --out")
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--seed-start", type=int, default=7001)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("count must be positive")
    args.reference = args.reference.resolve()
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    if args.worker:
        if args.candidates:
            module = load_candidate(args.candidates, args.worker)
            data = {str(seed): run_candidate(module, seed, args.out / f"{args.worker}-candidate-{seed}.jpg"
                                             if args.render else None) for seed in seeds}
            args.worker_out.write_text(json.dumps(data))
            return
        return official_worker(args.reference, args.worker, seeds, args.worker_out,
                               args.out if args.render else None)
    if args.out is None:
        ap.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    cats = sorted(p.stem for p in gen_dir(args.reference).glob("*.py") if not p.name.startswith("_"))
    if not cats:
        ap.error("No reference generators")
    if len(cats) != 21:
        print(f"warning: expected 21 reference generators, found {len(cats)}", file=sys.stderr)
    samples, rows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for cat in cats:
            official = run_worker(args, cat, seeds, Path(tmp))
            candidates = run_worker(args, cat, seeds, Path(tmp), True) if args.candidates else {}
            for seed in seeds:
                ref = official[seed]
                cand = candidates.get(seed)
                samples.append(dict(category=cat, seed=seed, official=ref, candidate=cand))
                print(f"{cat} seed={seed} official={ref['status']} candidate={cand and cand['status']}", flush=True)
            for side, values in (("official", official), ("candidate", candidates)):
                if not values:
                    continue
                valid = [v for v in values.values() if v["status"] == "ok"]
                rows.append(dict(category=cat, side=side, built=len(valid), attempted=len(seeds),
                                 watertight_assets=sum(not v["non_watertight"] for v in valid),
                                 **{f"mean_{k}": statistics.mean(v[k] for v in valid) if valid else None
                                    for k in FIELDS}))
    fails = lambda key: [f"{s['category']}:{s['seed']}" for s in samples if s[key] and s[key]["status"] != "ok"]
    summary = dict(categories=len(cats), seeds=seeds, samples=len(samples),
                   official_failures=fails("official"), candidate_failures=fails("candidate"))
    (args.out / "benchmark.json").write_text(json.dumps(dict(summary=summary, samples=samples), indent=2))
    with open(args.out / "benchmark.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["category"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
