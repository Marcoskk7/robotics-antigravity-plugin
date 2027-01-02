"""Check a generator's named parts against its optional COMPONENT_PLAN.

A plan maps a group name to a spec:
    names | pattern   exact part names, or a regex the full part name must match
    count             int or parameter name giving how many parts (default 1)
    optional          if true, an active group may have zero parts
    active_when       {param: [allowed values]}; all must hold for the group to be active
    mount             parent group that must have parts whenever this group has parts
"""
import re

_KEYS = {"names", "pattern", "count", "optional", "active_when", "mount"}


def _check_spec(group, spec, plan, owner, matchers, errors):
    where = f"group {group!r}"
    if not isinstance(spec, dict):
        return errors.append(f"{where}: spec must be a dict")
    if set(spec) - _KEYS:
        errors.append(f"{where}: unknown keys {sorted(set(spec) - _KEYS)}")
    if ("names" in spec) == ("pattern" in spec):
        return errors.append(f"{where}: give exactly one of 'names' or 'pattern'")
    if "names" in spec:
        names = spec["names"]
        if not isinstance(names, (list, tuple)) or not names \
                or not all(isinstance(n, str) and n for n in names):
            return errors.append(f"{where}: 'names' must be a non-empty list of strings")
        if len(set(names)) != len(names):
            errors.append(f"{where}: duplicate names")
        for name in names:
            if name in owner and owner[name] != group:
                errors.append(f"part {name!r} is claimed by {owner[name]!r} and {group!r}")
            owner.setdefault(name, group)
        matchers[group] = ("names", frozenset(names))
    else:
        if not isinstance(spec["pattern"], str) or not spec["pattern"]:
            return errors.append(f"{where}: pattern must be a nonempty string")
        try:
            matchers[group] = ("pattern", re.compile(spec["pattern"]))
        except (re.error, TypeError) as exc:
            return errors.append(f"{where}: invalid pattern ({exc})")
    count = spec.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, (int, str)) \
            or (isinstance(count, int) and count < 0) or count == "":
        errors.append(f"{where}: 'count' must be a non-negative int or a parameter name")
    elif isinstance(count, int) and "names" in spec and count > len(spec["names"]):
        errors.append(f"{where}: count {count} exceeds the {len(spec['names'])} listed names")
    if not isinstance(spec.get("optional", False), bool):
        errors.append(f"{where}: 'optional' must be a bool")
    rules = spec.get("active_when", {})
    if not isinstance(rules, dict) or not all(
            isinstance(k, str) and isinstance(v, (list, tuple)) for k, v in rules.items()):
        errors.append(f"{where}: 'active_when' must map parameter names to lists")
    mount = spec.get("mount")
    if mount is not None and (not isinstance(mount, str) or mount not in plan):
        errors.append(f"{where}: mounts on unknown group {mount!r}")


def _plan_errors(plan):
    """Return (errors, matchers) describing whether the plan itself is well formed."""
    if not isinstance(plan, dict) or not plan:
        return ["COMPONENT_PLAN must be a nonempty dict"], {}
    errors, owner, matchers = [], {}, {}
    for group, spec in plan.items():
        if not isinstance(group, str) or not group:
            errors.append(f"group name {group!r} must be a non-empty string")
        else:
            _check_spec(group, spec, plan, owner, matchers, errors)
    for name, group in owner.items():
        for other, (kind, matcher) in matchers.items():
            if kind == "pattern" and other != group and matcher.fullmatch(name):
                errors.append(f"part {name!r} of {group!r} also matches pattern of {other!r}")
    if errors:
        return errors, matchers
    reported = set()
    for group in plan:
        seen, current = [], group
        while isinstance(plan.get(current), dict) and plan[current].get("mount") in plan:
            if current in seen:
                cycle = frozenset(seen[seen.index(current):])
                if cycle not in reported:
                    reported.add(cycle)
                    errors.append(f"mount cycle among {sorted(cycle)}")
                break
            seen.append(current)
            current = plan[current]["mount"]
    return errors, matchers


def check(plan, parts, params):
    """Validate part names against a plan; returns a JSON-safe report dict."""
    params = params or {}
    names = sorted(str(n) for n in parts)
    report = {"passed": False, "missing": [], "unexpected": [], "groups": {}, "errors": []}
    if plan is None:
        report["passed"] = True
        return report
    errors, matchers = _plan_errors(plan)
    report["errors"] = errors
    if errors:
        return report

    found = {group: [] for group in plan}
    for name in names:
        hits = [g for g, (kind, m) in matchers.items()
                if (name in m if kind == "names" else m.fullmatch(name))]
        if not hits:
            report["unexpected"].append(name)
        elif len(hits) > 1:
            errors.append(f"part {name!r} is ambiguous between groups {hits}")
        else:
            found[hits[0]].append(name)

    def fail(group, message):
        report["groups"][group]["ok"] = False
        errors.append(f"group {group!r}: {message}")

    for group, spec in plan.items():
        got = found[group]
        conditions = spec.get("active_when", {})
        active = all(k in params and params[k] in allowed for k, allowed in conditions.items())
        report["groups"][group] = {"active": active, "expected": 0, "found": got, "ok": True}
        for key in conditions.keys() - params.keys():
            fail(group, f"missing condition parameter {key!r}")
        if not active:
            if got:
                fail(group, f"inactive but has parts {got}")
                report["unexpected"].extend(got)
            continue
        if spec.get("optional", False) and not got:
            continue
        count, (kind, matcher) = spec.get("count", 1), matchers[group]
        if isinstance(count, str):
            value = params.get(count)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                fail(group, f"count parameter {count!r} is not a non-negative int ({value!r})")
                continue
            count = value
        if kind == "names" and count > len(matcher):
            fail(group, f"count {count} exceeds the {len(matcher)} listed names")
            continue
        report["groups"][group]["expected"] = count
        if len(got) < count:
            report["groups"][group]["ok"] = False
            report["missing"].append({
                "group": group, "short": count - len(got),
                "candidates": sorted(matcher - set(got)) if kind == "names" else spec["pattern"]})
        elif len(got) > count:
            fail(group, f"expected {count} parts, found {len(got)}")

    for group, spec in plan.items():
        parent = spec.get("mount")
        if parent is not None and found[group] and not found[parent]:
            fail(group, f"has parts but its mount {parent!r} has none")

    report["unexpected"] = sorted(set(report["unexpected"]))
    report["passed"] = not (errors or report["missing"] or report["unexpected"])
    return report
