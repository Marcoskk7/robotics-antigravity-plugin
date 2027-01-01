"""Task and category checks that run after backend evaluation."""
import copy
import dataclasses
import json
import math
from collections.abc import Mapping

import numpy as np

_SHARED_FIELDS = ("generator", "root")


def _clean(value, path):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not finite")
        return value
    if isinstance(value, Mapping):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} has non-string key {key!r}")
            out[key] = _clean(item, f"{path}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_clean(item, f"{path}[{i}]") for i, item in enumerate(value)]
    raise TypeError(f"{path} has unsupported type {type(value).__name__}")


def normalize(result, label="task"):
    if not isinstance(result, Mapping) or not result:
        raise TypeError(f"{label.capitalize()} check must return a nonempty mapping")
    if "pass_" in result:
        result = {label: result}
    out = {}
    for name, entry in result.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"Invalid check name {name!r}")
        if not isinstance(entry, Mapping):
            raise TypeError(f"Check {name!r} must return a mapping")
        entry = _clean(entry, name)
        if not isinstance(entry.get("pass_"), bool):
            raise TypeError(f"Check {name!r} needs a boolean pass_")
        out[name] = entry
    json.dumps(out, allow_nan=False)
    return out


def isolate(sample):
    """Return a sample copy whose mutable state cannot leak into the run or into other probes."""
    state = {field.name: getattr(sample, field.name) for field in dataclasses.fields(sample)
             if field.name not in _SHARED_FIELDS}
    return dataclasses.replace(sample, **copy.deepcopy(state))


def evaluate(check, sample, label="task"):
    try:
        return normalize(check(isolate(sample)), label)
    except (Exception, SystemExit) as exc:
        return {"probe_error": {"pass_": False, "error": f"{type(exc).__name__}: {exc}"}}


def all_passed(checks):
    return isinstance(checks, Mapping) and bool(checks) and all(
        isinstance(entry, Mapping) and entry.get("pass_") is True for entry in checks.values())


def failing(checks):
    if not isinstance(checks, Mapping):
        return {}
    return {name: entry for name, entry in checks.items()
            if not isinstance(entry, Mapping) or entry.get("pass_") is not True}


def summarize(rows, key="task_checks"):
    failures = [{"seed": row.get("seed"), key: row.get(key)}
                for row in rows if not all_passed(row.get(key))]
    return dict(total=len(rows), passed=len(rows) - len(failures), failures=failures)
