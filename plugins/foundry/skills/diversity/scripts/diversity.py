"""Variant injection for the diversity skill.

The scene dict is the single channel from samplers to a task expert:
:func:`wrap_task` wraps a task's ``initialize`` hook, samples every configured
diversity modality deterministically from ``(seed, attempt, spec)`` and stores
the variants under ``scene["diversity"]`` without mutating the original scene.

``appearance`` (HDRI environment per episode) is enabled by default and is
consumed by the data-flywheel renderers, not by the expert.  ``adatempo`` and
``mimicgen`` are pure schedule samplers and must be requested explicitly.
``graspgenx`` needs the task model/robot/data to validate candidates (IK,
clearance), so its sampler is supplied by the caller through
``external_samplers["graspgenx"]`` and called after the base ``initialize``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Callable, Mapping

import adatempo
import appearance
import mimicgen

if TYPE_CHECKING:  # pragma: no cover - data-flywheel's Task protocol
    from task import Task

DIVERSITY_KEY = "diversity"
DEFAULT_MODALITIES = ("appearance",)
_SAMPLERS = (
    ("adatempo", adatempo.sample),
    ("mimicgen", mimicgen.sample),
    ("appearance", appearance.sample),
)
_EXTERNAL_MODALITIES = ("graspgenx",)
ExternalSampler = Callable[..., dict[str, Any]]


def _normalise_spec(spec: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    if spec is None:
        spec = {}
    if not isinstance(spec, Mapping):
        raise TypeError(f"diversity spec must be a mapping, got {type(spec).__name__}")
    known = {name for name, _ in _SAMPLERS} | set(_EXTERNAL_MODALITIES)
    unknown = set(spec) - known
    if unknown:
        raise ValueError(f"unknown diversity modalities: {sorted(unknown)}")
    configs: dict[str, Mapping[str, Any]] = {}
    for name, config in spec.items():
        name = str(name)
        if name == "appearance":
            # enabled by default; None or False opts out
            if config is None or config is False:
                continue
            configs[name] = {} if config is True else config
        elif config is not None:
            configs[name] = config
    if "appearance" not in spec:
        configs["appearance"] = {}
    return configs


def sample_variant(
    seed: int, attempt: int, spec: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Sample every configured deterministic modality from ``(seed, attempt)``.

    ``appearance`` is included unless the spec explicitly disables it
    (``{"appearance": None}`` or ``False``).  ``graspgenx`` is model-dependent
    and cannot be sampled here; use :func:`wrap_task` with
    ``external_samplers``.
    """
    configs = _normalise_spec(spec)
    unsupported = [name for name in _EXTERNAL_MODALITIES if name in configs]
    if unsupported:
        raise ValueError(
            f"{unsupported} variants need model/data validation; "
            "use wrap_task(..., external_samplers={'graspgenx': sampler})"
        )
    return {
        name: sampler(int(seed), int(attempt), configs[name])
        for name, sampler in _SAMPLERS
        if name in configs
    }


def wrap_task(
    task: Task,
    spec: Mapping[str, Any] | None,
    *,
    attempt: int = 0,
    external_samplers: Mapping[str, ExternalSampler] | None = None,
) -> Task:
    """Return a new ``Task`` whose ``initialize`` injects ``scene["diversity"]``.

    ``spec`` maps modality names (``"appearance"``, ``"adatempo"``,
    ``"mimicgen"``, ``"graspgenx"``) to their configs.  ``appearance`` is
    **on by default**: an absent key means its default config (``{}``), and
    ``{"appearance": None}`` or ``{"appearance": False}`` disables it.  When
    no modality remains enabled (e.g. ``{"appearance": None}``) ``task`` is
    returned unchanged.  ``appearance``/``adatempo``/``mimicgen`` use
    fixed-tag sub-RNGs and are independent of each other.  A non-None
    ``"graspgenx"`` config requires ``external_samplers["graspgenx"]``, a
    callable

    ``(model, data, robot, properties, scene, seed, attempt, config) -> dict``

    invoked after the base ``initialize`` (with the base scene, before
    ``"diversity"`` is added); its result is stored under
    ``scene["diversity"]["graspgenx"]``.  Missing sampler raises ``ValueError``.
    """
    configs = _normalise_spec(spec)
    if not configs:
        return task

    external: dict[str, ExternalSampler] = {}
    for name in _EXTERNAL_MODALITIES:
        if name not in configs:
            continue
        sampler = (
            external_samplers.get(name)
            if isinstance(external_samplers, Mapping)
            else None
        )
        if not callable(sampler):
            raise ValueError(
                f"spec includes {name!r} but external_samplers[{name!r}] is missing or not callable"
            )
        external[name] = sampler

    def initialize(model: Any, robot: Any, properties: Any, seed: int) -> tuple[Any, dict[str, Any]]:
        data, scene = task.initialize(model, robot, properties, seed)
        variants = {
            name: sampler(int(seed), int(attempt), configs[name])
            for name, sampler in _SAMPLERS
            if name in configs
        }
        for name, sampler in external.items():
            variants[name] = sampler(
                model,
                data,
                robot,
                properties,
                scene,
                int(seed),
                int(attempt),
                configs[name],
            )
        return data, {**scene, DIVERSITY_KEY: variants}

    return dataclasses.replace(task, initialize=initialize)
