"""Descriptive parameter-space coverage for feedback['coverage']. Diagnostic only; never gates."""
from collections import Counter
import math

KINDS = ("absolute", "relative", "discrete")
BINS = 4
NOTE = "Coverage is descriptive only and never affects pass/fail gates."


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _label(value):
    return value if isinstance(value, str) else repr(value)[:80]


def _parse(space):
    specs, errors = {}, []
    if space is None:
        return specs, errors
    if not isinstance(space, dict):
        return specs, [f"PARAMETER_SPACE must be a dict, got {type(space).__name__}"]
    for kind, group in space.items():
        if kind not in KINDS:
            errors.append(f"Unknown kind {kind!r}; expected one of {KINDS}")
            continue
        if not isinstance(group, dict):
            errors.append(f"{kind}: expected a dict of parameters")
            continue
        for name, spec in group.items():
            name = str(name)
            if name in specs:
                errors.append(f"{kind}.{name}: duplicate parameter name")
            elif kind == "discrete":
                if isinstance(spec, (list, tuple)) and spec:
                    specs[name] = (kind, list(spec))
                else:
                    errors.append(f"discrete.{name}: expected a non-empty option list")
            else:
                ok = isinstance(spec, (list, tuple)) and len(spec) == 2
                bounds = [_number(v) for v in spec] if ok else [None]
                if None not in bounds and bounds[0] < bounds[1]:
                    specs[name] = (kind, bounds)
                else:
                    errors.append(f"{kind}.{name}: expected [min, max] with finite min < max")
    return specs, errors


def _structure(row):
    meshes, geometry = row.get("meshes"), row.get("geometry")
    parts = sorted(map(str, meshes)) if isinstance(meshes, dict) else []
    count = len(parts) if parts else geometry.get("parts") if isinstance(geometry, dict) else None
    grouping = row.get("links")
    grouping = grouping if isinstance(grouping, dict) else {}
    links = sorted(f"{k}({','.join(sorted(v))})" for k, v in grouping.items())
    if not links and parts:
        links = ["rigid(" + ",".join(parts) + ")"]
    if count is None:
        return None
    return f"parts={count}:{','.join(parts)}|links={len(links)}:{','.join(links)}"


def _stats(rows, specs):
    out = dict(rows=len(rows), with_parameters=0, unknown_parameters=Counter(), parameters={})
    for name, (kind, spec) in specs.items():
        item = dict(kind=kind, missing=0, invalid=0)
        if kind == "discrete":
            item.update(options=[_label(o) for o in spec], counts=Counter(), invalid_values=Counter())
        else:
            item.update(range=spec, observed_min=None, observed_max=None, bins=[0] * BINS, below=0, above=0)
        out["parameters"][name] = item
    for row in rows:
        params = row.get("metadata", {}).get("parameters")
        if not isinstance(params, dict):
            for item in out["parameters"].values():
                item["missing"] += 1
            continue
        out["with_parameters"] += 1
        out["unknown_parameters"].update(str(k) for k in params if str(k) not in specs)
        for name, (kind, spec) in specs.items():
            item = out["parameters"][name]
            if name not in params:
                item["missing"] += 1
                continue
            value = params[name]
            if kind == "discrete":
                try:
                    hit = any(type(value) is type(o) and bool(value == o) for o in spec)
                except Exception:
                    hit = False
                if hit:
                    item["counts"][_label(value)] += 1
                else:
                    item["invalid"] += 1
                    item["invalid_values"][_label(value)] += 1
                continue
            num = _number(value)
            if num is None:
                item["invalid"] += 1
                continue
            lo, hi = spec
            item["observed_min"] = num if item["observed_min"] is None else min(item["observed_min"], num)
            item["observed_max"] = num if item["observed_max"] is None else max(item["observed_max"], num)
            if num < lo:
                item["below"] += 1
            elif num > hi:
                item["above"] += 1
            else:
                item["bins"][min(int((num - lo) / (hi - lo) * BINS), BINS - 1)] += 1
    for item in out["parameters"].values():
        if item["kind"] == "discrete":
            item["missing_options"] = [o for o in item["options"] if o not in item["counts"]]
            item["counts"], item["invalid_values"] = dict(item["counts"]), dict(item["invalid_values"])
            item["filled"] = f"{len(item['options']) - len(item['missing_options'])}/{len(item['options'])}"
        else:
            item["filled"] = f"{BINS - item['bins'].count(0)}/{BINS}"
    out["unknown_parameters"] = dict(out["unknown_parameters"])
    return out


def report(rows, space=None):
    """Return a JSON-safe coverage summary; never raises and never changes row pass state."""
    try:
        items = list(rows) if isinstance(rows, (list, tuple)) else []
        valid = [r for r in items if isinstance(r, dict)]
        good = [r for r in valid if r.get("passed") is True]
        specs, errors = _parse(space)
        if rows is not None and not isinstance(rows, (list, tuple)):
            errors.append(f"rows must be a list, got {type(rows).__name__}")
        variants = {}
        for label, subset in (("attempted", valid), ("passed", good)):
            found = Counter(_structure(r) for r in subset)
            variants[label] = dict(count=len([k for k in found if k]), unknown=found.pop(None, 0),
                                   variants=dict(found.most_common(20)))
        return dict(
            note=NOTE, declared=bool(specs), legacy=not specs, space_errors=errors,
            attempted=len(valid), passed=len(good), errored=sum("error" in r for r in valid),
            invalid_rows=len(items) - len(valid), structural=variants,
            parameters=dict(attempted=_stats(valid, specs), passed=_stats(good, specs)) if specs else {})
    except Exception as exc:
        return dict(note=NOTE, error=f"{type(exc).__name__}: {exc}")