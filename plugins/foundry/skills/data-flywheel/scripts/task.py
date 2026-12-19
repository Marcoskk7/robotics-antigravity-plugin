"""Task protocol consumed by the data-flywheel pipeline.

The skill only owns the pipeline; the task supplies a small set of hooks:

* ``build() -> (model, robot, properties)`` (``properties["model_xml"]`` may
  hold ``MjSpec.to_xml()``; it is stored as the demo ``model_file`` attr)
* ``initialize(model, robot, properties, seed) -> (MjData, scene)``
* ``expert(model, data, robot, properties, scene) -> Iterable[ExpertStep]``
* ``state(model, data, robot) -> Mapping[str, Any]``

The first ``state()`` record is taken before the first control step, so an
episode with N control steps yields N+1 ``qpos``/``qvel`` rows after replay.

``instruction`` (natural-language task description) is required: collection
and export refuse a task without it. ``cameras`` names the MJCF cameras the
exporters render; ``asset_revisions`` pins the asset sources that ``build()``
uses and is checked before every replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class ExpertStep:
    """One control step from the expert (or any other demonstrator)."""

    name: str
    ctrl: np.ndarray
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Task:
    """Robot/task-specific hooks; the rest of the pipeline is task-agnostic."""

    name: str
    instruction: str
    control_dt: float
    build: Callable[[], tuple[Any, Any, dict[str, Any]]]
    initialize: Callable[[Any, Any, dict[str, Any], int], tuple[Any, dict[str, Any]]]
    expert: Callable[[Any, Any, Any, dict[str, Any], dict[str, Any]], Iterable[ExpertStep]]
    state: Callable[[Any, Any, Any], Mapping[str, Any]]
    pack: Callable[[list[Mapping[str, Any]]], dict[str, np.ndarray]] | None = None
    facts: Callable[[dict[str, np.ndarray], dict[str, Any]], Mapping[str, Any]] | None = None
    initial_arrays: Callable[[Any, dict[str, Any]], Mapping[str, Any]] | None = None
    manifest_extras: Callable[[Any, Any], Mapping[str, Any]] | None = None
    cameras: tuple[str, ...] = ()
    asset_revisions: Mapping[str, str] = field(default_factory=dict)
    schema: str = "foundry.robomimic_hdf5.v1"


def default_pack(states: list[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Column-stack every field of the per-step state records."""
    keys = list(states[0])
    return {key: np.asarray([record[key] for record in states]) for key in keys}
