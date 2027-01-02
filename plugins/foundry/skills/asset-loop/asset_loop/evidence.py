"""Reference-plan evidence for `eval/export --reference-plan PLAN.json`. Diagnostic only; never gates.

Schema (JSON object; duplicate JSON keys are rejected):
  {"sources": [{"id": "chair-01", "url": "https://example.com/chair", "license": "CC-BY-4.0",
                "dimensions_m": [0.5, 0.5, 0.9], "mass_kg": 6.0, "features": ["four_legs", "armrests"]}],
   "features": {"four_legs": {"parameter": "leg_count", "equals": 4, "supported": true},
                "tall": {"parameter": "height", "range": [0.8, 1.2]},
                "armrests": {"part": "armrest", "supported": false}}}
Each source needs a unique id and a URL. license, dimensions_m (3 positive numbers) and mass_kg (positive)
are optional. Each feature uses exactly one of parameter+equals (scalar), parameter+range ([lo, hi]) or part.
supported defaults to true. Every feature named by a source must be declared. URLs are recorded only;
nothing is fetched. Frequencies describe only the listed sources and are not market estimates.
"""
import json
import math

NOTE = "Reference counts/frequencies describe only the listed sources; they are not market estimates."
STATUSES = ("unsupported", "unknown", "unsampled", "filtered", "observed")


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise ValueError(f"duplicate JSON keys: {dupes}")
    return dict(pairs)


def _validate(plan):
    if not isinstance(plan, dict):
        return None, [f"plan must be an object, got {type(plan).__name__}"]
    errors, features, sources, seen = [], {}, [], set()
    if set(plan) - {"version", "sources", "features"}:
        errors.append(f"unknown top-level keys: {sorted(map(str, set(plan) - {'version', 'sources', 'features'}))}")
    raw = plan.get("features")
    if not isinstance(raw, dict) or not raw:
        errors.append("features must be a non-empty object")
    for name, spec in (raw if isinstance(raw, dict) else {}).items():
        where = f"features.{name}"
        if not _text(name) or not isinstance(spec, dict):
            errors.append(f"{where}: expected a non-empty name mapped to an object")
            continue
        extra = set(spec) - {"parameter", "equals", "range", "part", "supported"}
        kinds = [k for k in ("equals", "range", "part") if k in spec]
        supported = spec.get("supported", True)
        if extra or len(kinds) != 1 or not isinstance(supported, bool):
            errors.append(f"{where}: need exactly one of equals/range/part, bool supported, no keys {sorted(extra)}")
            continue
        item, value = {"supported": supported}, spec[kinds[0]]
        if kinds[0] == "part":
            if "parameter" in spec or not _text(value):
                errors.append(f"{where}: part must be a non-empty string without parameter")
                continue
        elif not _text(spec.get("parameter")):
            errors.append(f"{where}: parameter must be a non-empty string")
            continue
        elif kinds[0] == "equals" and not (isinstance(value, (str, bool)) or _number(value) is not None):
            errors.append(f"{where}: equals must be a string, bool or finite number")
            continue
        elif kinds[0] == "range":
            bounds = [_number(v) for v in value] if isinstance(value, (list, tuple)) and len(value) == 2 else [None]
            if None in bounds or bounds[0] > bounds[1]:
                errors.append(f"{where}: range must be [lo, hi] with finite lo <= hi")
                continue
            value = bounds
        if kinds[0] != "part":
            item["parameter"] = spec["parameter"]
        item[kinds[0]] = value
        features[name] = item
    raw = plan.get("sources")
    if not isinstance(raw, list) or not raw:
        errors.append("sources must be a non-empty list")
    for i, src in enumerate(raw if isinstance(raw, list) else []):
        where = f"sources[{i}]"
        if not isinstance(src, dict) or not _text(src.get("id")) or not _text(src.get("url")):
            errors.append(f"{where}: expected an object with non-empty string id and url")
            continue
        if not src["url"].startswith(("https://", "http://")) or any(s["url"] == src["url"] for s in sources):
            errors.append(f"{where}: expected a distinct HTTP(S) URL")
        if src["id"] in seen:
            errors.append(f"{where}: duplicate source id {src['id']!r}")
            continue
        seen.add(src["id"])
        item = {"id": src["id"], "url": src["url"]}
        if "license" in src:
            if _text(src["license"]):
                item["license"] = src["license"]
            else:
                errors.append(f"{where}.license must be a non-empty string")
        if "dimensions_m" in src:
            dims = src["dimensions_m"]
            dims = [_number(v) for v in dims] if isinstance(dims, list) and len(dims) == 3 else [None]
            if None in dims or min(dims) <= 0:
                errors.append(f"{where}.dimensions_m must be three positive numbers")
            else:
                item["dimensions_m"] = dims
        if "mass_kg" in src:
            mass = _number(src["mass_kg"])
            if mass is None or mass <= 0:
                errors.append(f"{where}.mass_kg must be a positive number")
            else:
                item["mass_kg"] = mass
        feats = src.get("features")
        if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats):
            errors.append(f"{where}.features must be a list of strings")
            feats = []
        if len(set(feats)) != len(feats):
            errors.append(f"{where}.features contains duplicates")
        undeclared = sorted(set(feats) - set(features) - set(raw_names(plan)))
        if undeclared:
            errors.append(f"{where}.features not declared: {undeclared}")
        item["features"] = list(dict.fromkeys(feats))
        sources.append(item)
    return {"sources": sources, "features": features}, errors


def raw_names(plan):
    raw = plan.get("features")
    return [n for n in raw if isinstance(n, str)] if isinstance(raw, dict) else []


def load(path):
    """Read and validate a reference plan; raise ValueError listing every problem."""
    try:
        with open(path, encoding="utf-8") as handle:
            plan = json.load(handle, object_pairs_hook=_no_duplicate_keys)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read reference plan {path}: {exc}") from exc
    norm, errors = _validate(plan)
    if errors:
        raise ValueError("invalid reference plan: " + "; ".join(errors))
    return norm


def _evidence(row, spec):
    if "part" in spec:
        names = row.get("meshes") or row.get("finishes")
        return spec["part"] in names if isinstance(names, dict) and names else None
    meta = row.get("metadata")
    params = meta.get("parameters") if isinstance(meta, dict) else None
    if not isinstance(params, dict) or spec["parameter"] not in params:
        return None
    value, num = params[spec["parameter"]], _number(params[spec["parameter"]])
    if "equals" in spec:
        target = spec["equals"]
        if isinstance(target, (str, bool)):
            return type(value) is type(target) and value == target
        return None if num is None else num == float(target)
    return None if num is None else spec["range"][0] <= num <= spec["range"][1]


def compare(plan, rows):
    """Return a JSON-safe reference-vs-generated coverage matrix; never raises or changes row state."""
    try:
        norm, errors = _validate(plan)
        if errors:
            return {"note": NOTE, "valid": False, "errors": errors}
        items = list(rows) if isinstance(rows, (list, tuple)) else []
        valid = [r for r in items if isinstance(r, dict)]
        subsets = {"attempted": valid, "passed": [r for r in valid if r.get("passed") is True]}
        total, matrix = len(norm["sources"]), {}
        for name, spec in norm["features"].items():
            ids = [s["id"] for s in norm["sources"] if name in s["features"]]
            counts = {}
            for label, subset in subsets.items():
                hits = [_evidence(r, spec) for r in subset]
                counts[label] = {"matched": sum(h is True for h in hits), "unmatched": sum(h is False for h in hits),
                                 "unknown": sum(h is None for h in hits)}
            att, ok = counts["attempted"], counts["passed"]
            status = ("unsupported" if not spec["supported"] else ("observed" if ok["matched"] else "filtered")
                      if att["matched"] else "unknown" if att["unknown"] else "unsampled")
            matrix[name] = {"status": status, "evidence": spec, "reference": {
                "count": len(ids), "frequency": round(len(ids) / total, 4), "source_ids": ids}, **counts}
        return {"note": NOTE, "valid": True, "errors": [] if isinstance(rows, (list, tuple))
                else [f"rows must be a list, got {type(rows).__name__}"],
                "sources": total, "source_ids": [s["id"] for s in norm["sources"]],
                "attempted": len(valid), "passed": len(subsets["passed"]), "invalid_rows": len(items) - len(valid),
                "statuses": {s: sorted(n for n, m in matrix.items() if m["status"] == s) for s in STATUSES},
                "features": matrix}
    except Exception as exc:
        return {"note": NOTE, "valid": False, "errors": [f"{type(exc).__name__}: {exc}"]}