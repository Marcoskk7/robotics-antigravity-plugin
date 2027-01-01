"""Worker process. Generated code requires an externally isolated environment."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from . import task_checks
from .backends.base import Sample
from .coverage import report
from .review import MODES, prepare
from .router import route

OPTIONS = ("--task-probes", "--category-probes", "--mode", "--reference-plan", "--sampling", "--joint-poses", "--diversity")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=json_value), encoding="utf8")


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def load_generator(path, name="generated_asset"):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Expected a Python generator module (.py)")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_check(path, name, label):
    check = getattr(load_generator(path, name), "check", None)
    if not callable(check):
        raise TypeError(f"{label} module must expose check(sample)")
    return check


def passed(row, key):
    flag = "simulation_ok" if key.startswith("tilt_30") else "pass" if key.startswith("table") else "pass_"
    return bool(row.get(key, {}).get(flag))


def overview(root, rows):
    from PIL import Image, ImageDraw
    nviews = 3 if any(len(r.get("views", {})) == 3 for r in rows) else 1
    sheet = Image.new("RGB", (240 * min(len(rows), 4), nviews * 265 * ((min(len(rows), 12) + 3) // 4)), "#19212a")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows[:12]):
        for j, (label, path) in enumerate(row.get("views", {"failed": None}).items()):
            x, y = i % 4 * 240, (i // 4 * nviews + j) * 265
            if path:
                with Image.open(root / path) as im:
                    sheet.paste(im.resize((236, 236)), (x, y))
            draw.text((x + 5, y + 239), f"{row['seed']} {label}", fill="white")
    sheet.save(root / "overview.jpg", quality=92)


def run(backend, source, count, root, start, command, profile="rigid_general", probes="", multiview=False,
        task_probes=None, category_probes=None, mode="standard", reference_plan=None,
        sampling="random", joint_poses=(), diversity=False):
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    if (root / "feedback.json").exists():
        raise FileExistsError("Use a fresh output directory")
    stages = route(backend)
    checks = [key for stage in stages for key in stage.checks]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    module = load_generator(source)
    if getattr(module, "COMPONENT_PLAN", None) is not None:
        json.dumps(module.COMPONENT_PLAN, allow_nan=False)
        checks.append("component_plan")
    spec = getattr(module, "GENERATOR_SPEC", None)
    space = spec.space if spec is not None else getattr(module, "PARAMETER_SPACE", None)
    if reference_plan:
        from . import evidence
        plan = evidence.load(reference_plan)
        dump(root / "reference-plan.json", plan)
    plans = None
    if sampling != "random":
        from .sampling import make_plan, pair_stats
        if not space or not any(space.values()):
            raise ValueError("Structured sampling requires a nonempty PARAMETER_SPACE and build(seed, params=...)")
        plans = make_plan(space, sampling, count, start)
    if diversity:
        from . import diversity as metrics
        descriptors = []
    task_check = None if task_probes is None else load_check(task_probes, "asset_task_probes", "Task")
    category_check = None if category_probes is None else load_check(
        category_probes, "asset_category_probes", "Category")
    probe_sets = [(key, check, label) for key, check, label in (
        ("task_checks", task_check, "task"), ("category_checks", category_check, "category")) if check is not None]
    render = command == "eval" and backend in ("mujoco", "dual")
    if render:
        (root / "frames").mkdir()
    rows = []
    for i in range(count):
        row = dict(id=f"{i:04d}", seed=start + i, group="assets", passed=False)
        sample = Sample(module, root, backend, row, render, profile, tuple(filter(None, probes.split(","))), multiview)
        sample.joint_poses = joint_poses
        if plans:
            sample.parameters = plans[i]
            row["requested_parameters"] = plans[i]
        rows.append(row)
        try:
            if spec is not None:
                sample.parameters = (spec.from_plan(row["seed"], plans[i]) if plans
                                     else spec.sample(row["seed"]))
                row["resolved_parameters"] = sample.parameters
            for stage in stages:
                stage.evaluate(sample)
                if not all(passed(row, key) for key in stage.checks) or (
                        "joint_sweep" in row and not passed(row, "joint_sweep")):
                    break
            row["passed"] = all(passed(row, key) for key in checks) and (
                "joint_sweep" not in row or passed(row, "joint_sweep"))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        try:
            json.dumps(row, allow_nan=False, default=json_value)
        except (TypeError, ValueError) as exc:
            row.clear()
            row.update(id=f"{i:04d}", seed=start + i, passed=False,
                       error=f"Invalid generator output: {exc}")

        incomplete = "error" in row or any(key not in row for key in checks)
        results = {}
        for key, check, label in probe_sets:
            if incomplete:
                results[key] = {"skipped": dict(pass_=False, reason="Backend incomplete")}
            else:
                results[key] = task_checks.evaluate(check, sample, label)
        row.update(results)
        if category_check is not None:
            row["generic_passed"] = bool(row["passed"])
            row["passed"] = row["generic_passed"] and task_checks.all_passed(row["category_checks"])

        if mode == "enhanced" and command == "eval" and sample.links and not incomplete:
            if importlib.util.find_spec("fcl") is None:
                row["assembly_qc"] = {"skipped": "Install the qc extra for SDK diagnostics"}
            else:
                from .sdk.assembly import diagnose
                try:
                    row["assembly_qc"] = diagnose(sample.parts, sample.links, sample.joints,
                                                    max_pose_samples=16, seed=row["seed"])
                except Exception as exc:
                    row["assembly_qc"] = {"error": f"{type(exc).__name__}: {exc}"}

        if diversity and row["passed"]:
            try:
                descriptors.append((row["id"], metrics.describe(sample)))
            except Exception as exc:
                row["diversity_error"] = str(exc)

    if render:
        overview(root, rows)
    dump(root / "results.json", rows)
    if any("joint_sweep" in r for r in rows):
        checks.append("joint_sweep")
    failed = [r for r in rows if not r["passed"]]
    summary = dict(backend=backend, profile=profile, probes=probes, mode=mode, sampling=sampling, total=count,
                   passed=count - len(failed),
                   checks={key: sum(passed(r, key) for r in rows) for key in checks},
                   source_sha256=digest)
    if category_check is not None:
        summary["generic_passed"] = sum(bool(r.get("generic_passed")) for r in rows)
    failures = []
    for r in failed[:8]:
        item = dict(seed=r["seed"], error=r.get("error"), **{key: r[key] for key in checks if key in r})
        if category_check is not None:
            item["category_checks"] = r.get("category_checks")
        failures.append(item)
    top = []
    for r in failed[:5]:
        item = dict(seed=r["seed"], error=r.get("error"),
                    failed_checks=[k for k in checks if k in r and not passed(r, k)])
        if category_check is not None:
            bad = task_checks.failing(r.get("category_checks"))
            item["failed_category_checks"] = list(bad)
            item["category_errors"] = [
                f"{name}: {entry.get('error') or entry.get('reason')}" for name, entry in bad.items()
                if isinstance(entry, dict) and (entry.get("error") or entry.get("reason"))]
        top.append(item)
    appearance = []
    for row in rows[:12]:
        item = {k: row[k] for k in ("seed", "finishes", "collision_probes", "views", "table_2ms", "image_std")
                if k in row}
        if "tilt_30" in row:
            item["tilt_30_deg"] = row["tilt_30"].get("final_tilt_deg")
        appearance.append(item)
    feedback = dict(**summary, failures=failures, top_failures=top, appearance=appearance,
                    rendered=sum("frame" in r for r in rows),
                    tilt_30_stable=sum(bool(r.get("tilt_30", {}).get("pass")) for r in rows),
                    material_counts=Counter(str(f["material"]) for r in rows for f in r.get("finishes", {}).values()),
                    note="Tilt stability is diagnostic. Simulation validity is required.")
    feedback["visual_complexity"] = [
        dict(seed=r["seed"], parts=len(r["visual_triangles"]), triangles=sum(r["visual_triangles"].values()))
        for r in rows if "visual_triangles" in r]
    if "component_plan" in checks:
        feedback["component_plan"] = module.COMPONENT_PLAN
    if reference_plan:
        feedback["reference_coverage"] = evidence.compare(plan, rows)
    if plans:
        feedback["planned_pairs"] = pair_stats(space, plans)
    if diversity:
        feedback["diversity"] = metrics.report(descriptors)
    if joint_poses:
        feedback["joint_poses"] = joint_poses
    if mode == "enhanced":
        feedback["assembly_qc"] = [dict(seed=r["seed"], **r["assembly_qc"])
                                   for r in rows if "assembly_qc" in r]
        feedback["critics"] = dict(
            handled_by="host", worker_llm=False,
            note="Enhanced mode: critics run on the host using these artifacts; the worker makes no LLM calls.")
    projected = rows
    if spec is not None:
        projected = []
        for row in rows:
            meta = row.get("metadata", {})
            values = spec.coordinates(row.get("resolved_parameters", {}))
            projected.append(dict(row, metadata=dict(meta, parameters=values)))
        feedback["population_checks"] = spec.population(
            [r["resolved_parameters"] for r in rows if r["passed"]])
        feedback["population_passed"] = all(feedback["population_checks"].values())
    feedback["coverage"] = report(projected, space)
    if task_check is not None:
        feedback["task_checks"] = task_checks.summarize(rows)
    if category_check is not None:
        feedback["category_checks"] = task_checks.summarize(rows, "category_checks")
    if command == "eval":
        dump(root / "review.json", prepare(mode, feedback, rows))
    dump(root / "feedback.json", feedback)
    if command == "export":
        assets = [{key: r[key] for key in ("id", "seed", "asset", "metadata_path", "mass_kg", "usd") if key in r}
                  for r in rows if r["passed"]]
        if task_check is not None:
            for asset, row in zip(assets, (r for r in rows if r["passed"])):
                asset["task_passed"] = task_checks.all_passed(row["task_checks"])
        manifest = dict(**summary, assets=assets)
        if spec is not None:
            manifest["population_checks"] = feedback["population_checks"]
            manifest["population_passed"] = feedback["population_passed"]
        if category_check is not None:
            manifest["category_checks"] = {k: feedback["category_checks"][k] for k in ("passed", "total")}
        dump(root / "manifest.json", manifest)
    if failed and all("error" in r for r in rows):
        raise RuntimeError(failed[0]["error"])
    return feedback


def parse_options(extra):
    if len(extra) % 2:
        raise ValueError(f"Expected option/value pairs from {', '.join(OPTIONS)}")
    options = {}
    for flag, value in zip(extra[::2], extra[1::2]):
        if flag not in OPTIONS or flag in options:
            raise ValueError(f"Unexpected or repeated worker option {flag}")
        options[flag] = value
    return options


if __name__ == "__main__":
    backend, source, count, output, start, command, profile, probes, multi, *extra = sys.argv[1:]
    try:
        options = parse_options(extra)
        run(backend, Path(source), int(count), Path(output), int(start), command, profile,
            probes, bool(int(multi)),
            Path(options["--task-probes"]) if "--task-probes" in options else None,
            Path(options["--category-probes"]) if "--category-probes" in options else None,
            options.get("--mode", "standard"), options.get("--reference-plan"),
            options.get("--sampling", "random"),
            tuple(float(v) for v in options.get("--joint-poses", "").split(",") if v),
            bool(int(options.get("--diversity", "0"))))
    except Exception as exc:
        dump(Path(output) / "error.json", dict(error_type=type(exc).__name__, message=str(exc)))
        sys.exit(1)
