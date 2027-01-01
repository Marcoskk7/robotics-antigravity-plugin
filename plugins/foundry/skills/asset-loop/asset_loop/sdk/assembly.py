"""Bridge plugin Trimesh IR to the bundled Articraft v0 geometry QC diagnostics.

Diagnostic only: meshes are written to a temporary directory as OBJ and the
actual SDK checks are run unchanged. All meshes and joint origins are expected
in one common rest frame; link frames are placed at their joint anchors.
"""
import dataclasses
import enum
import math
import tempfile
from pathlib import Path

import numpy as np

from ..quality import kinematics
from .._articraft._core.v0 import geometry_qc as qc
from .._articraft._core.v0.articulated_object import ArticulatedObject
from .._articraft._core.v0.types import ArticulationType, Mesh, MotionLimits, Origin

_TYPES = {"hinge": ArticulationType.REVOLUTE, "slide": ArticulationType.PRISMATIC}


def _json(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _json(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return _json(value.value)
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return str(value)


def _model(parts, links, joints, root):
    anchors = {next(iter(links)): np.zeros(3)}
    for edge in joints:
        anchors[edge["child"]] = np.asarray(edge["origin"], float)
    model = ArticulatedObject(name="asset_loop_assembly", assets=str(root))
    index = 0
    for link, members in links.items():
        part = model.part(link)
        offset = tuple(float(v) for v in -anchors[link])
        for name in members:
            path = root / f"part_{index:03d}.obj"
            index += 1
            parts[name].export(str(path), file_type="obj", include_texture=False, include_color=False, digits=12)
            part.visual(Mesh(filename=str(path)), origin=Origin(xyz=offset), name=name)
    for edge in joints:
        lower, upper = (float(v) for v in edge["range"])
        rel = anchors[edge["child"]] - anchors[edge["parent"]]
        model.articulation(
            edge["name"], _TYPES[edge["type"]], edge["parent"], edge["child"],
            origin=Origin(xyz=tuple(float(v) for v in rel)),
            axis=tuple(float(v) for v in edge["axis"]),
            motion_limits=MotionLimits(lower=lower, upper=upper))
    return model, anchors


def diagnose(parts, links=None, joints=None, *, max_pose_samples=256, support_pose_samples=1,
             overlap_tol=None, overlap_volume_tol=None, contact_tol=None,
             anchor_tol=0.015, allowed_pairs=None, seed=0):
    """Run Articraft pose overlap, support, connectivity and joint anchor QC.

    Returns a JSON-safe dict; each check holds ``findings`` or an ``error``.
    """
    links, joints = kinematics(parts, list(joints or []), links)
    overlap_tol = qc.default_overlap_tol_from_env() if overlap_tol is None else float(overlap_tol)
    overlap_volume_tol = (qc.default_overlap_volume_tol_from_env()
                          if overlap_volume_tol is None else float(overlap_volume_tol))
    contact_tol = qc.default_contact_tol_from_env() if contact_tol is None else float(contact_tol)
    pairs = [tuple(p) for p in allowed_pairs or []]
    with tempfile.TemporaryDirectory(prefix="asset_loop_qc_") as tmp:
        root = Path(tmp)
        model, anchors = _model(parts, links, joints, root)
        checks = {
            "pose_overlaps": lambda: qc.find_geometry_overlaps(
                model, asset_root=root, max_pose_samples=int(max_pose_samples),
                overlap_tol=overlap_tol, overlap_volume_tol=overlap_volume_tol,
                allowed_pairs=pairs, seed=int(seed)),
            "unsupported_parts": lambda: qc.find_unsupported_parts(
                model, asset_root=root, max_pose_samples=int(support_pose_samples),
                contact_tol=contact_tol, seed=int(seed)),
            "part_connectivity": lambda: qc.find_part_geometry_connectivity_findings(
                model, asset_root=root, contact_tol=contact_tol),
            "joint_anchors": lambda: qc.find_joint_origin_distance_findings(
                model, asset_root=root, tol=float(anchor_tol)),
        }
        results = {}
        for name, check in checks.items():
            try:
                results[name] = {"findings": _json(list(check()))}
            except Exception as exc:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    ok = all("error" not in r and not r["findings"] for r in results.values())
    return _json({
        "ok": ok,
        "links": links,
        "anchors": {k: v.tolist() for k, v in anchors.items()},
        "tolerances": dict(overlap=overlap_tol, overlap_volume=overlap_volume_tol,
                           contact=contact_tol, anchor=float(anchor_tol)),
        "checks": results,
    })


def check_relationships(parts, owners, joints, relationships):
    """Verify declared part interfaces in the rest frame, in metres."""
    import trimesh
    if not isinstance(relationships, list):
        raise ValueError("relationships must be a list")
    checks = []
    for rule in relationships:
        if not isinstance(rule, dict):
            raise ValueError("Expected a relationship mapping")
        kind = rule.get("type")
        parent, child = rule.get("parent"), rule.get("child")
        if parent not in parts or child not in parts or child == parent:
            raise ValueError("Relationships need two distinct, existing parts")
        tol = float(rule["tolerance_m"])
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("Invalid relationship tolerance")
        a, b = parts[parent], parts[child]
        if kind == "joint_mount":
            joint = next((j for j in joints if j["name"] == rule.get("joint")), None)
            if not joint or (joint["parent"], joint["child"]) != (owners[parent], owners[child]):
                raise ValueError("Joint mount does not match the link tree")
            point = [joint["origin"]]
            gap = max(float(trimesh.proximity.closest_point_naive(m, point)[1][0])
                      for m in (a, b))
        elif kind in ("rigid_mount", "support_contact"):
            if kind == "rigid_mount" and owners[parent] != owners[child]:
                raise ValueError("Rigid mounts must share a link")
            try:
                manager = trimesh.collision.CollisionManager()
            except ValueError as exc:
                raise RuntimeError("Contact checks require the qc extra") from exc
            manager.add_object("parent", a)
            gap = max(0., float(manager.min_distance_single(b)))
            if kind == "support_contact":
                # This primitive describes a horizontal top supporting a flat base.
                gap = max(gap, abs(float(a.bounds[1, 2] - b.bounds[0, 2])))
        else:
            raise ValueError(f"Unknown relationship {kind!r}")
        checks.append(dict(rule=rule, measured_m=gap, pass_=gap <= tol))
    return checks
