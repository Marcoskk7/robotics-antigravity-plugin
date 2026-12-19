"""robomimic-style HDF5 storage for data-flywheel datasets.

One dataset is one ``*.hdf5`` file following the robomimic layout
(https://robomimic.github.io/docs/datasets/overview.html)::

    data.attrs["total"]            # sum of num_samples
    data.attrs["env_args"]         # JSON: env_name, type, env_type, env_kwargs
    data.attrs["foundry_schema"]   # "foundry.robomimic_hdf5.v1"
    data.attrs["foundry_meta"]     # JSON: task, instruction, cameras, layout, names, ...
    data.attrs["foundry_variants"] # JSON: derived-variant descriptions (noise30, subset25, ...)
    data/demo_<i>/
        attrs: num_samples, model_file (MJCF XML), ep_meta (JSON)
        states        (N, S) float64  integration state before actions[t]
        final_state   (S,)   float64  integration state after the last action
        actions       (N, nu) float64 raw executed ctrl
        action_labels/<name>          training-only action labels (never executed)
        expert/<name>                 expert side channels (phase_id, ik_residual, ...)
    mask/<filter_key>                 demo names as ``S`` byte strings

Task judge labels never live in this file; they go to a ``*.labels.json``
sidecar. Task observation arrays are not stored: ``replay.py`` regenerates
them by dynamics replay.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import mujoco
import numpy as np

SCHEMA = "foundry.robomimic_hdf5.v1"
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
ENV_TYPE = 0  # not one of robomimic's EnvType values (1/2/3): offline-only dataset
ACTION_LABELS = "action_labels"
_COMPRESSION: dict[str, Any] = {"compression": "gzip", "shuffle": True}
_STATE_SEGMENTS = (
    "TIME", "QPOS", "QVEL", "ACT", "WARMSTART", "CTRL", "QFRC_APPLIED",
    "XFRC_APPLIED", "EQ_ACTIVE", "MOCAP_POS", "MOCAP_QUAT", "USERDATA", "PLUGIN",
)


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=False)


def state_layout(model: Any) -> list[list[Any]]:
    """``[[segment, offset, size], ...]`` of ``mjSTATE_INTEGRATION`` (size 0 omitted)."""
    layout: list[list[Any]] = []
    offset = 0
    for name in _STATE_SEGMENTS:
        flag = getattr(mujoco.mjtState, f"mjSTATE_{name}", None)
        if flag is None or not (int(STATE_SPEC) & int(flag)):
            continue
        size = int(mujoco.mj_stateSize(model, flag))
        if size:
            layout.append([name, offset, size])
        offset += size
    if offset != mujoco.mj_stateSize(model, STATE_SPEC):
        raise RuntimeError("state layout does not cover mjSTATE_INTEGRATION")
    return layout


def demo_name(index: int) -> str:
    return f"demo_{int(index)}"


def _demo_index(name: str) -> int:
    if not name.startswith("demo_"):
        raise ValueError(f"not a demo group name: {name!r}")
    return int(name[5:])


def create_file(
    path: Path,
    *,
    env_args: Mapping[str, Any],
    meta: Mapping[str, Any],
    variants: Mapping[str, Any] | None = None,
) -> h5py.File:
    """Create a new dataset file (fails if it exists) and write ``data`` attrs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = h5py.File(path, "w-", track_order=True)
    data = file.create_group("data", track_order=True)
    data.attrs["total"] = 0
    data.attrs["env_args"] = _dumps(env_args)
    data.attrs["foundry_schema"] = SCHEMA
    data.attrs["foundry_meta"] = _dumps(meta)
    data.attrs["foundry_variants"] = _dumps(dict(variants or {}))
    return file


def write_demo(
    file: h5py.File,
    name: str,
    *,
    states: np.ndarray,
    final_state: np.ndarray,
    actions: np.ndarray,
    ep_meta: Mapping[str, Any],
    model_file: str = "",
    expert: Mapping[str, np.ndarray] | None = None,
) -> None:
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float64)
    final_state = np.asarray(final_state, dtype=np.float64)
    if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions) or not len(actions):
        raise ValueError(f"{name}: states/actions must be non-empty (N, D) with equal N")
    if final_state.shape != states.shape[1:]:
        raise ValueError(f"{name}: final_state shape {final_state.shape} != {states.shape[1:]}")
    group = file["data"].create_group(name, track_order=True)
    group.attrs["num_samples"] = int(len(actions))
    group.attrs["model_file"] = str(model_file)
    group.attrs["ep_meta"] = _dumps(ep_meta)
    group.create_dataset("states", data=states, **_COMPRESSION)
    group.create_dataset("final_state", data=final_state)
    group.create_dataset("actions", data=actions, **_COMPRESSION)
    if expert:
        side = group.create_group("expert", track_order=True)
        for key, value in expert.items():
            side.create_dataset(key, data=np.asarray(value), **_COMPRESSION)
    file["data"].attrs["total"] = int(file["data"].attrs["total"]) + int(len(actions))


def read_meta(path: Path) -> dict[str, Any]:
    """Dataset-level metadata plus one ``episodes`` entry per demo (file order)."""
    with h5py.File(path, "r") as file:
        data = file["data"]
        schema = str(data.attrs.get("foundry_schema", ""))
        if schema != SCHEMA:
            raise ValueError(f"{path}: unsupported dataset schema {schema!r} (expected {SCHEMA!r})")
        meta = json.loads(data.attrs["foundry_meta"])
        episodes = []
        for name in _sorted_demos(data):
            entry = json.loads(data[name].attrs["ep_meta"])
            episodes.append({"demo": name, **entry, "num_samples": int(data[name].attrs["num_samples"])})
        return {
            **meta,
            "schema": schema,
            "path": str(path),
            "env_args": json.loads(data.attrs["env_args"]),
            "variants": json.loads(data.attrs.get("foundry_variants", "{}")),
            "total": int(data.attrs["total"]),
            "masks": sorted(file["mask"].keys()) if "mask" in file else [],
            "episodes": episodes,
        }


def _sorted_demos(data: h5py.Group) -> list[str]:
    return sorted(data.keys(), key=_demo_index)


def list_demos(path: Path, filter_key: str | None = None) -> list[str]:
    """Demo names sorted by index; restricted to ``mask/<filter_key>`` if given."""
    with h5py.File(path, "r") as file:
        names = _sorted_demos(file["data"])
        if filter_key is None:
            return names
        selected = {item.decode() for item in file[f"mask/{filter_key}"][()]}
    unknown = selected - set(names)
    if unknown:
        raise ValueError(f"mask/{filter_key} names unknown demos: {sorted(unknown)[:5]}")
    return [name for name in names if name in selected]


def read_demo(path: Path, name: str) -> dict[str, Any]:
    with h5py.File(path, "r") as file:
        group = file["data"][name]
        demo = {
            "name": name,
            "num_samples": int(group.attrs["num_samples"]),
            "ep_meta": json.loads(group.attrs["ep_meta"]),
            "states": group["states"][()],
            "final_state": group["final_state"][()],
            "actions": group["actions"][()],
            "expert": {k: v[()] for k, v in group["expert"].items()} if "expert" in group else {},
            ACTION_LABELS: (
                {k: v[()] for k, v in group[ACTION_LABELS].items()} if ACTION_LABELS in group else {}
            ),
        }
    if len(demo["actions"]) != demo["num_samples"] or len(demo["states"]) != demo["num_samples"]:
        raise ValueError(f"{path}:{name}: num_samples does not match states/actions")
    return demo


def write_action_label(path: Path, name: str, key: str, value: np.ndarray) -> None:
    with h5py.File(path, "r+") as file:
        group = file["data"][name]
        labels = group.require_group(ACTION_LABELS)
        if key in labels:
            raise ValueError(f"{name}: action label {key!r} already exists")
        value = np.asarray(value, dtype=np.float64)
        if value.shape != group["actions"].shape:
            raise ValueError(f"{name}: action label shape {value.shape} != actions")
        labels.create_dataset(key, data=value, **_COMPRESSION)


def write_filter_key(path: Path, key: str, names: Sequence[str]) -> None:
    with h5py.File(path, "r+") as file:
        unknown = set(names) - set(file["data"].keys())
        if unknown:
            raise ValueError(f"filter key {key!r} names unknown demos: {sorted(unknown)[:5]}")
        mask = file.require_group("mask")
        if key in mask:
            raise ValueError(f"filter key already exists: mask/{key}")
        mask.create_dataset(key, data=np.array(list(names), dtype="S"))


def read_filter_key(path: Path, key: str) -> list[str]:
    with h5py.File(path, "r") as file:
        return [item.decode() for item in file[f"mask/{key}"][()]]


def update_variants(path: Path, key: str, value: Mapping[str, Any]) -> None:
    with h5py.File(path, "r+") as file:
        data = file["data"]
        variants = json.loads(data.attrs.get("foundry_variants", "{}"))
        if key in variants:
            raise ValueError(f"variant already recorded: {key}")
        data.attrs["foundry_variants"] = _dumps({**variants, key: dict(value)})


def copy_demos(
    dest: Path,
    sources: Sequence[tuple[Path, str]],
    *,
    template: Path,
    variants: Mapping[str, Any] | None = None,
    exclude: Iterable[str] = (ACTION_LABELS,),
) -> list[str]:
    """Write a new file with ``sources`` demos renumbered ``demo_0..``.

    ``data`` attrs (except variants/total) come from ``template``; child
    groups named in ``exclude`` are not copied.
    """
    excluded = set(exclude)
    with h5py.File(template, "r") as base:
        env_args = json.loads(base["data"].attrs["env_args"])
        meta = json.loads(base["data"].attrs["foundry_meta"])
    names = []
    with create_file(dest, env_args=env_args, meta=meta, variants=variants) as out:
        handles: dict[str, h5py.File] = {}
        try:
            for index, (path, name) in enumerate(sources):
                key = str(Path(path).resolve())
                if key not in handles:
                    handles[key] = h5py.File(path, "r")
                src = handles[key]["data"][name]
                new = demo_name(index)
                group = out["data"].create_group(new, track_order=True)
                for attr, value in src.attrs.items():
                    group.attrs[attr] = value
                for child in src.keys():
                    if child not in excluded:
                        src.file.copy(src[child], group, name=child)
                out["data"].attrs["total"] = int(out["data"].attrs["total"]) + int(src.attrs["num_samples"])
                names.append(new)
        finally:
            for handle in handles.values():
                handle.close()
    return names


def _walk_names(file: h5py.File) -> list[tuple[str, list[str]]]:
    """``(path, attr_names)`` for every group/dataset in the file."""
    entries: list[tuple[str, list[str]]] = [("/", list(file.attrs.keys()))]
    file.visititems(lambda name, obj: entries.append((name, list(obj.attrs.keys()))))
    return entries


def assert_no_task_labels(
    path: Path,
    forbidden: Iterable[str],
    *,
    allowed: Iterable[str] = (ACTION_LABELS,),
) -> None:
    """Reject task labels in HDF5 key names, attr names and ``ep_meta.facts`` keys.

    ``allowed`` path components (default ``action_labels``: training action
    targets, not judge labels) are exempt by exact name.
    """
    tokens = tuple(token.casefold() for token in forbidden)
    allowed_parts = set(allowed)

    def bad(name: str) -> bool:
        return name not in allowed_parts and any(token in name.casefold() for token in tokens)

    with h5py.File(path, "r") as file:
        for item, attrs in _walk_names(file):
            for part in item.strip("/").split("/"):
                if part and bad(part):
                    raise ValueError(f"task label leaked into dataset keys: {path}:{item}")
            for attr in attrs:
                if bad(attr):
                    raise ValueError(f"task label leaked into attrs: {path}:{item}@{attr}")
        for name in _sorted_demos(file["data"]):
            facts = json.loads(file["data"][name].attrs["ep_meta"]).get("facts", {})
            if not isinstance(facts, dict):
                raise ValueError(f"{path}:{name}: ep_meta.facts must be an object")
            for key in facts:
                if bad(key):
                    raise ValueError(f"task label leaked into facts: {path}:{name}:{key}")
