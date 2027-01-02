"""Declarative, deterministic parameter specs for Asset Loop generators.

Factors are evaluated in the order they are declared. A reference, such as a
``RelativeUniformFloat.parent`` or an ``ActiveWhen.key``, must name an earlier
factor. An inactive factor is left out of the result. This includes a relative
factor whose parent is inactive.

    spec = GeneratorSpec(
        [
            UniformFloat("height", 0.1, 0.5),
            RelativeUniformFloat("radius", "height", 0.2, 0.4),  # radius = ratio * height
            UniformChoice("handle", ["none", "loop"]),
            UniformInt("spokes", 3, 8, active_when=ActiveWhen("handle", ["loop"])),
            Derived("volume", lambda p: 3.14159 * p["radius"] ** 2 * p["height"]),
        ],
        constraints={"small": lambda p: p["volume"] < 0.05},
        population_checks={"both_handles": lambda rows: {r["handle"] for r in rows} == {"none", "loop"}},
    )
    params = spec.sample(7, overrides={"height": 0.3})  # radius is redrawn relative to 0.3

Sampling always uses one random draw per factor, so a pinned value does not
change the values drawn for other factors. Overrides are absolute values.
Each override is checked when it is applied. A relative override must fall
within ``parent * [low, high]``. An override on a gated factor must be active.
Because of this, pin the parent or gating key too when the check depends on it.
Derived values cannot be overridden.

Legacy bridge: ``spec.space`` returns the grouped PARAMETER_SPACE used by
``asset_loop.sampling.make_plan``. Relative factors appear there as
dimensionless ratio bounds. Small integer ranges appear as discrete lists.
``spec.from_plan(seed, row)`` converts a possibly partial plan row back into
a full sample. It multiplies ratios by their parents and ignores inactive
entries.
"""
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

MAX_TRIES = 100
MAX_DISCRETE_INT_SPAN = 32
_SCALARS = (bool, int, float, str, type(None))


def _same(left, right):
    return type(left) is type(right) and left == right


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: expected a finite number, got {value!r}")
    return float(value)


def _json(name, value):
    if isinstance(value, (list, tuple)):
        return [_json(name, item) for item in value]
    if not isinstance(value, _SCALARS):
        raise ValueError(f"{name}: {value!r} is not JSON-safe")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name}: non-finite value {value}")
    return value


@dataclass
class ActiveWhen:
    """Activate a factor only when earlier factor ``key`` took one of ``values``."""
    key: str
    values: Any

    def __post_init__(self):
        if not isinstance(self.values, (list, tuple)) or not self.values:
            raise ValueError("ActiveWhen requires a nonempty list or tuple")
        self.values = tuple(self.values)

    def holds(self, out):
        return self.key in out and any(_same(out[self.key], value) for value in self.values)


@dataclass
class UniformFloat:
    """Float drawn uniformly from [low, high]."""
    name: str
    low: float
    high: float
    active_when: Optional[ActiveWhen] = None

    def validate(self):
        if not _number(self.name, self.low) < _number(self.name, self.high):
            raise ValueError(f"{self.name}: expected low < high")

    def draw(self, unit, out):
        return float(self.low + unit * (self.high - self.low))

    def check(self, value, out):
        value = _number(self.name, value)
        if not self.low <= value <= self.high:
            raise ValueError(f"{self.name}={value} outside [{self.low}, {self.high}]")
        return value


@dataclass
class UniformInt:
    """Integer drawn uniformly from the inclusive range [low, high]."""
    name: str
    low: int
    high: int
    active_when: Optional[ActiveWhen] = None

    def validate(self):
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (self.low, self.high)) or self.low > self.high:
            raise ValueError(f"{self.name}: expected integer bounds with low <= high")

    def draw(self, unit, out):
        count = self.high - self.low + 1
        return self.low + min(int(unit * count), count - 1)

    def check(self, value, out):
        if isinstance(value, bool) or not isinstance(value, int) or not self.low <= value <= self.high:
            raise ValueError(f"{self.name}={value!r} is not an integer in [{self.low}, {self.high}]")
        return value


@dataclass
class UniformChoice:
    """One item chosen uniformly from ``choices``. Each item must be JSON-safe."""
    name: str
    choices: Any
    active_when: Optional[ActiveWhen] = None

    def validate(self):
        if not isinstance(self.choices, (list, tuple)):
            raise ValueError("choices must be a list or tuple")
        self.choices = tuple(self.choices)
        if not self.choices:
            raise ValueError(f"{self.name}: choices must be nonempty")
        for choice in self.choices:
            _json(self.name, choice)

    def draw(self, unit, out):
        return self.choices[min(int(unit * len(self.choices)), len(self.choices) - 1)]

    def check(self, value, out):
        if not any(_same(value, choice) for choice in self.choices):
            raise ValueError(f"{self.name}={value!r} not in {list(self.choices)}")
        return value


@dataclass
class RelativeUniformFloat:
    """Float equal to ``ratio * out[parent]``, with the ratio drawn uniformly from [low, high]."""
    name: str
    parent: str
    low: float
    high: float
    active_when: Optional[ActiveWhen] = None

    validate = UniformFloat.validate

    def draw(self, unit, out):
        return float((self.low + unit * (self.high - self.low)) * _number(self.parent, out[self.parent]))

    def check(self, value, out):
        value, parent = _number(self.name, value), _number(self.parent, out[self.parent])
        low, high = sorted((parent * self.low, parent * self.high))
        tolerance = 1e-9 * max(1.0, abs(low), abs(high))
        if not low - tolerance <= value <= high + tolerance:
            raise ValueError(f"{self.name}={value} outside [{low}, {high}] for {self.parent}={parent}")
        return value

    def from_ratio(self, ratio, out):
        ratio = _number(self.name, ratio)
        if not self.low <= ratio <= self.high:
            raise ValueError(f"{self.name} ratio {ratio} outside [{self.low}, {self.high}]")
        return float(ratio * _number(self.parent, out[self.parent]))


@dataclass
class Derived:
    """Value computed as ``fn(params_so_far)``. It must be JSON-safe and cannot be overridden."""
    name: str
    fn: Callable[[dict], Any]
    active_when: Optional[ActiveWhen] = None

    def validate(self):
        if not callable(self.fn):
            raise ValueError(f"{self.name}: fn must be callable")


_FACTORS = (UniformFloat, UniformInt, UniformChoice, RelativeUniformFloat, Derived)


@dataclass
class GeneratorSpec:
    """Ordered factors plus named per-sample constraints and named population checks."""
    factors: Any
    constraints: dict = field(default_factory=dict)
    population_checks: dict = field(default_factory=dict)

    def __post_init__(self):
        self.factors, self._by_name = tuple(self.factors), {}
        for factor in self.factors:
            if not isinstance(factor, _FACTORS):
                raise TypeError(f"unsupported factor {factor!r}")
            if not isinstance(factor.name, str) or not factor.name or factor.name in self._by_name:
                raise ValueError(f"factor names must be unique nonempty strings: {factor.name!r}")
            if factor.active_when is not None and not isinstance(factor.active_when, ActiveWhen):
                raise TypeError(f"{factor.name}: active_when must be an ActiveWhen")
            refs = [factor.active_when.key] if factor.active_when else []
            if isinstance(factor, RelativeUniformFloat):
                refs.append(factor.parent)
                if isinstance(self._by_name.get(factor.parent), UniformChoice):
                    raise ValueError(f"{factor.name}: parent must be numeric")
            for ref in refs:
                if ref not in self._by_name:
                    raise ValueError(f"{factor.name}: {ref!r} must name an earlier factor")
            factor.validate()
            self._by_name[factor.name] = factor
        for checks in (self.constraints, self.population_checks):
            for key, fn in checks.items():
                if not isinstance(key, str) or not callable(fn):
                    raise ValueError(f"checks must map names to callables: {key!r}")

    def _settable(self, name):
        factor = self._by_name.get(name)
        if factor is None or isinstance(factor, Derived):
            raise ValueError(f"unknown or derived parameter: {name}")
        return factor

    def _draw(self, rng, pins, ratios, strict, quantiles=None):
        out = {}
        for factor in self.factors:
            unit = rng.random() if quantiles is None else quantiles.get(factor.name, 0.5)
            parent = getattr(factor, "parent", None)
            if (factor.active_when and not factor.active_when.holds(out)) or (parent and parent not in out):
                if strict and (factor.name in pins or factor.name in ratios):
                    raise ValueError(f"{factor.name} is inactive and cannot be overridden")
                continue
            if isinstance(factor, Derived):
                out[factor.name] = _json(factor.name, factor.fn(dict(out)))
            elif factor.name in ratios:
                out[factor.name] = factor.from_ratio(ratios[factor.name], out)
            elif factor.name in pins:
                out[factor.name] = factor.check(pins[factor.name], out)
            else:
                out[factor.name] = _json(factor.name, factor.draw(unit, out))
        return out

    def _failing(self, out):
        return [name for name, fn in sorted(self.constraints.items()) if not fn(dict(out))]

    def _run(self, seed, pins, ratios, strict):
        failing = []
        for attempt in range(MAX_TRIES):
            out = self._draw(random.Random(f"{seed!r}:{attempt}"), pins, ratios, strict)
            failing = self._failing(out)
            if not failing:
                return out
        raise ValueError(f"seed {seed!r}: constraints {failing} still failing after {MAX_TRIES} tries")

    def sample(self, seed, overrides=None):
        """Return a deterministic flat dict for ``seed`` after applying validated absolute overrides."""
        overrides = dict(overrides or {})
        for name in overrides:
            self._settable(name)
        return self._run(seed, overrides, {}, strict=True)

    def sample_quantiles(self, quantiles):
        """Evaluate fixed quantiles in [0, 1], defaulting to 0.5. Raise if a constraint fails."""
        for name, value in quantiles.items():
            self._settable(name)
            if not 0.0 <= _number(name, value) <= 1.0:
                raise ValueError(f"{name}: quantile {value} outside [0, 1]")
        out = self._draw(None, {}, {}, False, quantiles)
        failing = self._failing(out)
        if failing:
            raise ValueError(f"constraints {failing} fail at quantiles {quantiles}")
        return out

    def population(self, rows):
        """Evaluate each named population check against a list of sampled dicts."""
        rows = [dict(row) for row in rows]
        return {name: bool(fn(rows)) for name, fn in self.population_checks.items()}

    @property
    def space(self):
        """Return a legacy grouped PARAMETER_SPACE. Relative bounds are ratios and derived factors are omitted."""
        space = {"absolute": {}, "relative": {}, "discrete": {}}
        for factor in self.factors:
            if isinstance(factor, UniformChoice):
                space["discrete"][factor.name] = list(factor.choices)
            elif isinstance(factor, RelativeUniformFloat):
                space["relative"][factor.name] = [float(factor.low), float(factor.high)]
            elif isinstance(factor, UniformInt) and factor.high - factor.low < MAX_DISCRETE_INT_SPAN:
                space["discrete"][factor.name] = list(range(factor.low, factor.high + 1))
            elif isinstance(factor, (UniformFloat, UniformInt)):
                space["absolute"][factor.name] = [float(factor.low), float(factor.high)]
        return space

    def from_plan(self, seed, params):
        """Use a possibly partial ``make_plan`` row. Convert ratios to absolutes and ignore inactive entries."""
        pins, ratios = {}, {}
        for name, value in params.items():
            factor = self._settable(name)
            if isinstance(factor, RelativeUniformFloat):
                ratios[name] = value
            elif isinstance(factor, UniformInt) and isinstance(value, float) and math.isfinite(value):
                pins[name] = int(round(value))
            else:
                pins[name] = value
        return self._run(seed, pins, ratios, strict=False)

    def coordinates(self, params):
        """Project resolved SI values to the independent axes used for coverage."""
        values = {}
        for factor in self.factors:
            name = factor.name
            if name not in params or isinstance(factor, Derived):
                continue
            if isinstance(factor, RelativeUniformFloat):
                if params.get(factor.parent):
                    ratio = params[name] / params[factor.parent]
                    values[name] = min(factor.high, max(factor.low, ratio))
            else:
                values[name] = params[name]
        return values
