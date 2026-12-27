"""GraspGenX TCP grasp-pose sampler for the AIRBOT Play + G2 can task.

Builds the ``scene["diversity"]["graspgenx"]`` variant using the funnel tuned
in ``experiments/diversity-ablation-20261227/graspgenx_probe/REPORT.md``:

1. Sample ``point_count`` area-weighted points on the can's visual mesh (cached
   per sampler) and move them to the world frame with the can pose from
   ``scene`` (``can_xy_m``, ``can_yaw_rad``, ``table_z_m`` and the asset
   ``bbox_size_m``).
2. Call GraspGenX once (``num_grasps`` candidates; the server is stochastic and
   ``topk_num_grasps < 64`` is buggy, so we always request the full list) and
   convert gripper-base poses to TCP poses with the 0.145 m offset.
3. Filter: confidence >= ``min_confidence`` -> pose geometry (pitch, toward,
   radial, |zrel|, |closing_x_z|) -> grasp IK path (home -> pregrasp with
   SLERP -> descend, 10 + 5 waypoints) -> gripper/robot clearance at pregrasp
   and grasp -> place path IK (vertical lift 0.10 m -> transfer -> lower) and
   place clearance.
4. Stop validating once enough candidates passed (``TARGET_VALIDATED``) and
   pick one deterministically from the passing pool with
   ``np.random.default_rng([seed, attempt, TAG])``.  The server itself is not
   reproducible, so the chosen pose is stored in the variant for replay/audit.

Errors (service unreachable, zero candidates, nothing executable) raise
``RuntimeError`` with funnel diagnostics instead of silently degrading.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
_SKILLS = _HERE.parents[3]
for _relative in ("diversity/scripts", "airbot-play-g2/scripts", "data-flywheel/scripts"):
    _path = str(_SKILLS / _relative)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import graspgenx  # noqa: E402

TAG = 0x672C  # sub-RNG tag for candidate ordering/selection
POINT_CLOUD_SEED = 20261227
TCP_OFFSET_M = graspgenx.TCP_OFFSET_M
CAN_WORLD_Z_OFFSET_M = 0.001
LIFT_HEIGHT_M = 0.10
PLACE_Z_OFFSET_M = 0.002
APPROACH_WAYPOINTS = 10
DESCEND_WAYPOINTS = 5
PLACE_WAYPOINTS = 10
CLEARANCE_CAP_M = 0.05
# Probe conclusion: same magnitude/handedness-friendly limit on the world-z
# component of the closing axis (|closing_x_z| <= 0.5) kept every executable
# candidate and rejected sideways/inverted fingers.
MAX_ABS_CLOSING_X_Z = 0.5
# Static base/mount plate overlaps the table by this much in the MJCF; used as
# the lower bound for non-gripper robot geoms against the table (probe value).
BASE_MIN_TABLE_CLEARANCE_M = -0.037518729258249756
TABLE_TOL_M = 1e-4
GEOM_TOL_M = 1e-3
# Early stop: enough validated candidates to pick from (SPEC suggests 8-16).
TARGET_VALIDATED = 12
VISUAL_MESH = Path("meshes") / "can_visual.obj"

# Adaptive mode for arbitrary SimReady assets: scale can-tuned thresholds to the
# asset bounding box, then relax in a ladder if nothing passes.
ADAPTIVE_RADIAL_FACTOR = 0.5
ADAPTIVE_ZREL_FACTOR = 0.5
RELAXED_MIN_PITCH_DEG = 70.0
RELAXED_MIN_TOWARD = 0.2
RELAXED_THRESHOLD_SCALE = 1.3
RELAXED_MIN_CONFIDENCE = 0.6
MAX_ADAPTIVE_INFER_CALLS = 3
ADAPTIVE_CONFIG_KEYS = (
    "min_confidence",
    "min_pitch_deg",
    "min_toward",
    "max_radial_m",
    "max_abs_zrel_m",
    "pregrasp_offset_m",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "gripper_name": "airbot_g2",
    "num_grasps": 1000,
    "min_confidence": 0.7,
    "min_pitch_deg": 80.0,
    "pregrasp_offset_m": 0.10,
    "max_radial_m": 0.03,
    "max_abs_zrel_m": 0.065,
    "min_toward": 0.3,
    "min_clearance_m": 0.0,
    "ik_residual_max": 1e-3,
    "point_count": 3000,
}

_POSITIVE_INT_KEYS = ("num_grasps", "point_count")
_FLOAT_KEYS = (
    "min_confidence",
    "min_pitch_deg",
    "pregrasp_offset_m",
    "max_radial_m",
    "max_abs_zrel_m",
    "min_toward",
    "min_clearance_m",
    "ik_residual_max",
)


def _normalise_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise TypeError(f"graspgenx config must be a mapping, got {type(config).__name__}")
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown graspgenx config keys: {sorted(unknown)}")
    merged: dict[str, Any] = dict(DEFAULT_CONFIG)
    merged.update(config)
    gripper = merged["gripper_name"]
    if not isinstance(gripper, str) or not gripper:
        raise ValueError(f"gripper_name must be a non-empty string, got {gripper!r}")
    for key in _POSITIVE_INT_KEYS:
        value = merged[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{key} must be an integer, got {value!r}")
        if int(value) <= 0:
            raise ValueError(f"{key} must be > 0, got {value}")
        merged[key] = int(value)
    for key in _FLOAT_KEYS:
        value = merged[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{key} must be a number, got {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{key} must be finite, got {value!r}")
        merged[key] = number
    if merged["pregrasp_offset_m"] < 0.0:
        raise ValueError("pregrasp_offset_m must be non-negative")
    if merged["max_radial_m"] < 0.0 or merged["max_abs_zrel_m"] < 0.0:
        raise ValueError("max_radial_m and max_abs_zrel_m must be non-negative")
    if merged["ik_residual_max"] <= 0.0:
        raise ValueError("ik_residual_max must be positive")
    return merged


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices (N, 3), triangle faces (M, 3))`` from a Wavefront OBJ."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                idx = [int(token.split("/")[0]) for token in line.split()[1:]]
                for i in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[i], idx[i + 1]])
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError(f"{path}: no vertices found")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError(f"{path}: no triangular faces found")
    if tris.min() < 0:
        raise ValueError(f"{path}: negative OBJ face indices are not supported")
    return verts, tris - 1


def _model_context(model: Any) -> dict[str, Any]:
    try:
        table_id = model.geom("table").id
        can_collision_id = model.geom("asset/can_collision").id
    except KeyError as exc:  # mujoco raises KeyError for unknown names
        raise RuntimeError(f"airbot_can model is missing a required geom: {exc}") from exc
    robot_geoms: list[int] = []
    for g in range(model.ngeom):
        body_name = model.body(model.geom_bodyid[g]).name
        if body_name == "world" or body_name.startswith("asset/"):
            continue
        if model.geom(g).name in ("table", "target_zone"):
            continue
        robot_geoms.append(g)
    gripper_geoms = [
        g for g in robot_geoms if model.geom_contype[g] and model.geom_conaffinity[g]
    ]
    return {
        "table_id": table_id,
        "can_collision_id": can_collision_id,
        "robot_geoms": robot_geoms,
        "gripper_set": set(gripper_geoms),
        "scratch": mujoco.MjData(model),
    }


def _clearances(
    model: Any, ctx: Mapping[str, Any], robot: Any, q_full: np.ndarray
) -> tuple[float, float, float, float]:
    """Min signed distances of gripper/other robot geoms to table and can."""
    data = ctx["scratch"]
    data.qpos[:] = q_full
    data.qpos[robot.finger_q] = robot.open_ctrl / 2
    mujoco.mj_forward(model, data)
    fromto = np.zeros(6)
    grip_table = grip_can = float("inf")
    other_table = other_can = float("inf")
    for g in ctx["robot_geoms"]:
        to_table = float(
            mujoco.mj_geomDistance(model, data, g, ctx["table_id"], CLEARANCE_CAP_M, fromto)
        )
        to_can = float(
            mujoco.mj_geomDistance(
                model, data, g, ctx["can_collision_id"], CLEARANCE_CAP_M, fromto
            )
        )
        if g in ctx["gripper_set"]:
            grip_table = min(grip_table, to_table)
            grip_can = min(grip_can, to_can)
        else:
            other_table = min(other_table, to_table)
            other_can = min(other_can, to_can)
    return grip_table, grip_can, other_table, other_can


def _validate_candidate(
    tcp: np.ndarray,
    *,
    model: Any,
    robot: Any,
    ctx: Mapping[str, Any],
    cfg: Mapping[str, Any],
    can_xy: np.ndarray,
    target_xy: np.ndarray,
    q_home: np.ndarray,
    home_pos: np.ndarray,
    home_rot: np.ndarray,
) -> tuple[dict[str, float] | None, str]:
    """Run the IK/clearance funnel on one TCP pose; return (diagnostics, reason)."""
    rotation = tcp[:3, :3]
    position = tcp[:3, 3]
    approach = rotation[:, 2]
    norm = float(np.linalg.norm(approach))
    if not np.isfinite(norm) or norm < 1e-9:
        return None, "invalid_pose"
    approach = approach / norm
    pre_pos = position - float(cfg["pregrasp_offset_m"]) * approach
    ik_limit = float(cfg["ik_residual_max"])

    # Grasp path: home -> pregrasp (SLERP orientation) -> descend to grasp.
    q = q_home.copy()
    grasp_ik = 0.0
    for i in range(1, APPROACH_WAYPOINTS + 1):
        t = i / APPROACH_WAYPOINTS
        pos_i = home_pos + (pre_pos - home_pos) * t
        rot_i = graspgenx.slerp_rotation(home_rot, rotation, t)
        q_arm, res = robot.ik(pos_i, rot_i, q)
        grasp_ik = max(grasp_ik, float(res))
        if not math.isfinite(grasp_ik) or grasp_ik > ik_limit:
            return None, "ik_grasp"
        q[robot.q] = q_arm
    q_pre = q.copy()
    for i in range(1, DESCEND_WAYPOINTS + 1):
        t = i / DESCEND_WAYPOINTS
        pos_i = pre_pos + (position - pre_pos) * t
        q_arm, res = robot.ik(pos_i, rotation, q)
        grasp_ik = max(grasp_ik, float(res))
        if not math.isfinite(grasp_ik) or grasp_ik > ik_limit:
            return None, "ik_grasp"
        q[robot.q] = q_arm
    q_grasp = q.copy()

    min_clearance = float(cfg["min_clearance_m"])
    gt_pre, gc_pre, ot_pre, oc_pre = _clearances(model, ctx, robot, q_pre)
    gt_grasp, gc_grasp, ot_grasp, oc_grasp = _clearances(model, ctx, robot, q_grasp)
    if min(gt_pre, gt_grasp) < min_clearance:
        return None, "clearance_grasp_table"
    if min(gc_pre, gc_grasp) < min_clearance:
        return None, "clearance_grasp_can"
    if min(ot_pre, ot_grasp) < BASE_MIN_TABLE_CLEARANCE_M - TABLE_TOL_M:
        return None, "clearance_grasp_body_table"
    if min(oc_pre, oc_grasp) < -GEOM_TOL_M:
        return None, "clearance_grasp_body_can"

    # Place path: vertical lift 0.10 m -> transfer to target above -> lower.
    place_pos = np.array(
        [
            target_xy[0] + (position[0] - can_xy[0]),
            target_xy[1] + (position[1] - can_xy[1]),
            position[2] + PLACE_Z_OFFSET_M,
        ],
        dtype=np.float64,
    )
    lift_pos = position + np.array([0.0, 0.0, LIFT_HEIGHT_M])
    transfer_pos = place_pos + np.array([0.0, 0.0, LIFT_HEIGHT_M])
    q = q_grasp.copy()
    place_ik = 0.0
    for start_pos, end_pos in (
        (position, lift_pos),
        (lift_pos, transfer_pos),
        (transfer_pos, place_pos),
    ):
        for i in range(1, PLACE_WAYPOINTS + 1):
            t = i / PLACE_WAYPOINTS
            pos_i = start_pos + (end_pos - start_pos) * t
            q_arm, res = robot.ik(pos_i, rotation, q)
            place_ik = max(place_ik, float(res))
            if not math.isfinite(place_ik) or place_ik > ik_limit:
                return None, "ik_place"
            q[robot.q] = q_arm
    q_place = q.copy()
    gt_place, _gc_place, ot_place, _oc_place = _clearances(model, ctx, robot, q_place)
    if gt_place < min_clearance:
        return None, "clearance_place_table"
    if ot_place < BASE_MIN_TABLE_CLEARANCE_M - TABLE_TOL_M:
        return None, "clearance_place_body_table"

    return (
        {
            "ik_max_residual": float(grasp_ik),
            "place_ik_max_residual": float(place_ik),
            "min_gripper_table_m": float(min(gt_pre, gt_grasp)),
            "min_gripper_can_m": float(min(gc_pre, gc_grasp)),
            "place_min_gripper_table_m": float(gt_place),
        },
        "",
    )


def make_sampler(asset_dir: Path):
    """Return a ``wrap_task`` external sampler bound to ``asset_dir``.

    The can visual mesh is read once and surface samples are cached per
    ``point_count``.  The returned callable has signature
    ``(model, data, robot, properties, scene, seed, attempt, config) -> dict``
    and returns a JSON-serializable graspgenx variant.
    """
    asset_dir = Path(asset_dir)
    mesh_path = asset_dir / VISUAL_MESH
    if not mesh_path.is_file():
        raise FileNotFoundError(f"can visual mesh not found: {mesh_path}")
    vertices, faces = load_obj(mesh_path)
    cloud_cache: dict[int, np.ndarray] = {}
    context_cache: dict[int, dict[str, Any]] = {}

    def local_points(count: int) -> np.ndarray:
        if count not in cloud_cache:
            rng = np.random.default_rng([POINT_CLOUD_SEED, int(count)])
            cloud_cache[count] = graspgenx.sample_surface_points(
                vertices, faces, int(count), rng
            )
        return cloud_cache[count]

    def model_context(model: Any) -> dict[str, Any]:
        key = id(model)
        cached = context_cache.get(key)
        if cached is None or cached.get("model") is not model:
            cached = {**_model_context(model), "model": model}
            context_cache[key] = cached
        return cached

    def sampler(
        model: Any,
        data: Any,
        robot: Any,
        properties: Mapping[str, Any],
        scene: Mapping[str, Any],
        seed: int,
        attempt: int,
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        cfg = _normalise_config(config)
        status = graspgenx.status()
        if not status.reachable:
            raise RuntimeError(
                f"GraspGenX service is unavailable for the airbot_can sampler: {status.message}"
            )
        local_pc = local_points(cfg["point_count"])
        can_xy = np.asarray(scene["can_xy_m"], dtype=np.float64)
        target_xy = np.asarray(scene["target_xy_m"], dtype=np.float64)
        can_yaw = float(scene["can_yaw_rad"])
        table_z = float(scene["table_z_m"])
        can_pos = np.array(
            [
                can_xy[0],
                can_xy[1],
                table_z + float(properties["bbox_size_m"][2]) / 2.0 + CAN_WORLD_Z_OFFSET_M,
            ],
            dtype=np.float64,
        )
        world_pc = local_pc @ graspgenx.rotation_z(can_yaw).T + can_pos
        try:
            poses, confidences = graspgenx.infer_tcp_grasp_poses(
                world_pc,
                cfg["gripper_name"],
                num=cfg["num_grasps"],
                tcp_offset_m=TCP_OFFSET_M,
            )
        except graspgenx.GraspGenXError as exc:
            raise RuntimeError(f"GraspGenX infer failed: {exc}") from exc
        if len(poses) == 0:
            raise RuntimeError("GraspGenX returned no grasp candidates")

        conf_mask = confidences >= float(cfg["min_confidence"])
        features = graspgenx.pose_features(poses, can_pos, can_yaw)
        pose_mask = conf_mask & graspgenx.pose_filter_mask(
            features,
            min_pitch_deg=cfg["min_pitch_deg"],
            min_toward=cfg["min_toward"],
            max_radial_m=cfg["max_radial_m"],
            max_abs_zrel_m=cfg["max_abs_zrel_m"],
            max_abs_closing_x_z=MAX_ABS_CLOSING_X_Z,
        )
        pose_indices = np.flatnonzero(pose_mask)
        if len(pose_indices) == 0:
            raise RuntimeError(
                "no GraspGenX candidate passed confidence/pose filters: "
                f"K={len(poses)}, conf>={cfg['min_confidence']}: {int(conf_mask.sum())}, "
                "pose_filtered=0"
            )

        rng = np.random.default_rng([int(seed), int(attempt), TAG])
        order = pose_indices[rng.permutation(len(pose_indices))]
        ctx = model_context(model)
        q_home = data.qpos.copy()
        home_pos = data.site_xpos[robot.tcp].copy()
        home_rot = data.site_xmat[robot.tcp].reshape(3, 3).copy()
        pool: list[dict[str, Any]] = []
        rejections: Counter[str] = Counter()
        n_checked = 0
        for idx in order:
            n_checked += 1
            candidate = int(idx)
            tcp = poses[candidate]
            validation, reason = _validate_candidate(
                tcp,
                model=model,
                robot=robot,
                ctx=ctx,
                cfg=cfg,
                can_xy=can_xy,
                target_xy=target_xy,
                q_home=q_home,
                home_pos=home_pos,
                home_rot=home_rot,
            )
            if validation is None:
                rejections[reason] += 1
                continue
            pool.append(
                {
                    "index": candidate,
                    "tcp": tcp,
                    "confidence": float(confidences[candidate]),
                    "validation": validation,
                }
            )
            if len(pool) >= TARGET_VALIDATED:
                break
        if not pool:
            raise RuntimeError(
                "no GraspGenX candidate passed IK/clearance validation: "
                f"K={len(poses)}, conf>={cfg['min_confidence']}: {int(conf_mask.sum())}, "
                f"pose_filtered={len(pose_indices)}, checked={n_checked}, "
                f"rejections={dict(sorted(rejections.items()))}"
            )

        pick = int(rng.integers(len(pool)))
        chosen = pool[pick]
        candidate = chosen["index"]
        tcp = np.asarray(chosen["tcp"], dtype=np.float64)
        approach = tcp[:3, 2] / np.linalg.norm(tcp[:3, 2])
        pregrasp = tcp[:3, 3] - float(cfg["pregrasp_offset_m"]) * approach
        pitch = float(features["pitch_deg"][candidate])
        return {
            "kind": "graspgenx",
            "tcp_pose": tcp.tolist(),
            "approach": approach.tolist(),
            "confidence": float(chosen["confidence"]),
            "pitch_deg": pitch,
            "pregrasp_offset_m": float(cfg["pregrasp_offset_m"]),
            "tcp_position_m": tcp[:3, 3].tolist(),
            "pregrasp_position_m": pregrasp.tolist(),
            "candidate_index": int(candidate),
            "candidate_rank": int(pick),
            "n_candidates": int(len(poses)),
            "n_above_confidence": int(conf_mask.sum()),
            "n_pose_filtered": int(len(pose_indices)),
            "n_checked": int(n_checked),
            "n_validated": int(len(pool)),
            "pool_size": int(len(pool)),
            "rejections": {str(k): int(v) for k, v in sorted(rejections.items())},
            "features": {
                "toward": float(features["toward"][candidate]),
                "radial_m": float(features["radial_m"][candidate]),
                "zrel_m": float(features["zrel_m"][candidate]),
                "closing_x_z": float(features["closing_x_z"][candidate]),
                "approach_z": float(features["approach_z"][candidate]),
                "azimuth_approach_deg": float(features["azimuth_approach_deg"][candidate]),
            },
            "validation": dict(chosen["validation"]),
            "can_pose": {"pos": can_pos.tolist(), "yaw_rad": can_yaw},
            "point_cloud": {"n_points": int(len(local_pc)), "mesh": str(VISUAL_MESH)},
        }

    sampler.asset_dir = asset_dir  # type: ignore[attr-defined]
    return sampler


def _asset_bbox_size_m(properties: Mapping[str, Any] | None, asset_dir: Path) -> tuple[float, float, float]:
    if properties is None:
        props_path = Path(asset_dir) / "properties.json"
        if not props_path.is_file():
            raise FileNotFoundError(f"properties.json not found: {props_path}")
        properties = json.loads(props_path.read_text())
    if not isinstance(properties, Mapping):
        raise TypeError(f"properties must be a mapping, got {type(properties).__name__}")
    bbox = properties.get("bbox_size_m")
    if isinstance(bbox, (str, bytes)) or not isinstance(bbox, (list, tuple)) or len(bbox) != 3:
        raise ValueError(f"properties bbox_size_m must be a 3-vector, got {bbox!r}")
    values: list[float] = []
    for value in bbox:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"properties bbox_size_m entries must be numbers, got {bbox!r}")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"properties bbox_size_m entries must be positive, got {bbox!r}")
        values.append(number)
    return values[0], values[1], values[2]


def adaptive_base_config(
    asset_dir: Path,
    properties: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Scale can-tuned thresholds to an arbitrary asset's bounding box.

    ``max_radial_m = max(cfg, 0.5 * max(bbox_x, bbox_y))`` and
    ``max_abs_zrel_m = max(cfg, 0.5 * bbox_z)``; for the reference can this
    equals ``DEFAULT_CONFIG``.
    """
    cfg = _normalise_config(config)
    bx, by, bz = _asset_bbox_size_m(properties, Path(asset_dir))
    cfg["max_radial_m"] = max(cfg["max_radial_m"], ADAPTIVE_RADIAL_FACTOR * max(bx, by))
    cfg["max_abs_zrel_m"] = max(cfg["max_abs_zrel_m"], ADAPTIVE_ZREL_FACTOR * bz)
    return cfg


def adaptive_config_ladder(
    asset_dir: Path,
    properties: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return up to three threshold configs: bbox-scaled, relaxed, relaxed+conf."""
    base = adaptive_base_config(asset_dir, properties, config)
    relaxed = dict(base)
    relaxed["min_pitch_deg"] = min(base["min_pitch_deg"], RELAXED_MIN_PITCH_DEG)
    relaxed["min_toward"] = min(base["min_toward"], RELAXED_MIN_TOWARD)
    relaxed["max_radial_m"] = base["max_radial_m"] * RELAXED_THRESHOLD_SCALE
    relaxed["max_abs_zrel_m"] = base["max_abs_zrel_m"] * RELAXED_THRESHOLD_SCALE
    relaxed["min_confidence"] = base["min_confidence"]
    widest = dict(relaxed)
    widest["min_confidence"] = min(base["min_confidence"], RELAXED_MIN_CONFIDENCE)
    return [base, relaxed, widest]


def make_adaptive_sampler(
    asset_dir: Path, properties: Mapping[str, Any] | None = None
):
    """Return a ``wrap_task`` external sampler with bbox scaling and fallback.

    The first attempt uses the bbox-scaled thresholds (``adaptive_base_config``).
    If no usable candidate comes back (no candidates, all filtered, or none
    validated), up to two more infer calls walk ``adaptive_config_ladder``
    (relaxed pitch/toward and radial/zrel x1.3, then also min_confidence 0.6).
    The funnel, early stopping and candidate validation are the same as
    ``make_sampler``; the threshold config and step finally used are recorded
    in the variant as ``adaptive_config`` / ``adaptive_step`` / ``infer_calls``.
    """
    asset_dir = Path(asset_dir)
    base_sampler = make_sampler(asset_dir)
    stored_properties = properties
    if stored_properties is None:
        props_path = asset_dir / "properties.json"
        if not props_path.is_file():
            raise FileNotFoundError(f"properties.json not found: {props_path}")
        stored_properties = json.loads(props_path.read_text())

    def sampler(
        model: Any,
        data: Any,
        robot: Any,
        properties: Mapping[str, Any],
        scene: Mapping[str, Any],
        seed: int,
        attempt: int,
        config: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        props = properties if properties is not None else stored_properties
        ladder = adaptive_config_ladder(asset_dir, props, config)[:MAX_ADAPTIVE_INFER_CALLS]
        errors: list[str] = []
        for step, cfg in enumerate(ladder):
            try:
                variant = base_sampler(
                    model, data, robot, properties, scene, seed, attempt, cfg
                )
            except RuntimeError as exc:
                if "service is unavailable" in str(exc):
                    raise
                errors.append(f"step {step}: {exc}")
                continue
            result = dict(variant)
            result["adaptive_config"] = {key: cfg[key] for key in ADAPTIVE_CONFIG_KEYS}
            result["adaptive_step"] = int(step)
            result["infer_calls"] = int(step + 1)
            return result
        raise RuntimeError(
            f"adaptive GraspGenX sampler failed after {len(ladder)} infer calls: "
            + "; ".join(errors)
        )

    sampler.asset_dir = asset_dir  # type: ignore[attr-defined]
    sampler.adaptive = True  # type: ignore[attr-defined]
    return sampler
