"""Deterministic experiment plans for Asset Loop parameter spaces."""
import itertools
import random

from asset_loop.sdk import GROUPS, sample_params

STRATEGIES = ("boundary", "stratified", "pairwise")


def _specs(space):
    sample_params(space, 0)
    return [(name, group, space[group][name]) for group in GROUPS for name in sorted(space.get(group, {}))]


def _levels(group, spec):
    if group == "discrete":
        return list(spec)
    low, high = float(spec[0]), float(spec[1])
    return [low, (low + high) / 2.0, high]


def _level_index(name, group, spec, value):
    if group == "discrete":
        for index, option in enumerate(spec):
            if type(option) is type(value) and option == value:
                return index
        raise ValueError(f"{name}={value!r} not in {list(spec)}")
    low, high = float(spec[0]), float(spec[1])
    return min(2, max(0, int(3.0 * (float(value) - low) / (high - low))))


def _boundary(specs):
    levels = {name: _levels(group, spec) for name, group, spec in specs}
    center = {name: levels[name][0 if group == "discrete" else 1] for name, group, _ in specs}
    rows = [{name: values[0] for name, values in levels.items()},
            {name: values[-1] for name, values in levels.items()}, dict(center)]
    for name, group, _ in specs:
        values = levels[name] if group == "discrete" else [levels[name][0], levels[name][-1]]
        rows.extend(dict(center, **{name: value}) for value in values)
    unique, seen = [], set()
    for row in rows:
        key = tuple((name, type(value).__name__, repr(value)) for name, value in sorted(row.items()))
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _stratified(specs, count, rng):
    rows = [{} for _ in range(count)]
    for name, group, spec in specs:
        if group == "discrete":
            values = [spec[index % len(spec)] for index in range(count)]
            rng.shuffle(values)
        else:
            low, high = float(spec[0]), float(spec[1])
            strata = list(range(count))
            rng.shuffle(strata)
            values = [min(high, low + (stratum + rng.random()) / count * (high - low)) for stratum in strata]
        for row, value in zip(rows, values):
            row[name] = value
    return rows


def _pair_key(first, first_level, second, second_level):
    if first < second:
        return (first, first_level, second, second_level)
    return (second, second_level, first, first_level)


def _pairwise(specs, count, rng):
    levels = [_levels(group, spec) for _, group, spec in specs]
    if len(specs) < 2:
        return [{specs[0][0]: value} for value in levels[0]][:count] if specs else []
    if sum(len(a)*len(b) for a,b in itertools.combinations(levels, 2)) > 100000:
        raise ValueError("Split large pairwise plans into smaller parameter groups")
    uncovered = {(i, a, j, b) for i, j in itertools.combinations(range(len(specs)), 2)
                 for a in range(len(levels[i])) for b in range(len(levels[j]))}
    rows = []
    while uncovered and len(rows) < count:
        first, first_level, second, second_level = min(uncovered)
        pick = {first: first_level, second: second_level}
        order = [index for index in range(len(specs)) if index not in pick]
        rng.shuffle(order)
        for index in order:
            size = len(levels[index])

            def score(choice, index=index, size=size):
                gain = sum(_pair_key(other, level, index, choice) in uncovered for other, level in pick.items())
                return gain, -((choice - len(rows)) % size)

            pick[index] = max(range(size), key=score)
        for i, j in itertools.combinations(range(len(specs)), 2):
            uncovered.discard((i, pick[i], j, pick[j]))
        rows.append({specs[index][0]: levels[index][pick[index]] for index in range(len(specs))})
    return rows


def pair_stats(space, plans):
    """Report low/mid/high and discrete pair coverage achieved by plans."""
    specs = _specs(space)
    sizes = [len(_levels(group, spec)) for _, group, spec in specs]
    pairs = list(itertools.combinations(range(len(specs)), 2))
    total = sum(sizes[i] * sizes[j] for i, j in pairs)
    seen = set()
    for plan in plans:
        index = [_level_index(name, group, spec, plan[name]) for name, group, spec in specs]
        seen.update((i, index[i], j, index[j]) for i, j in pairs)
    return {"covered": len(seen), "total": total, "ratio": len(seen) / total if total else 1.0}


def make_plan(space, strategy, count, start=0):
    """Return exactly count full parameter dicts; plan i is intended for build(start + i, params=plan)."""
    specs = _specs(space)
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError("start must be an integer")
    rng = random.Random(f"{strategy}:{start}")
    if strategy == "boundary":
        rows = _boundary(specs)[:count]
    elif strategy == "stratified":
        rows = _stratified(specs, count, rng)
    else:
        rows = _pairwise(specs, count, rng)
    rows += [sample_params(space, start + index) for index in range(len(rows), count)]
    return [sample_params(space, start + index, row) for index, row in enumerate(rows)]