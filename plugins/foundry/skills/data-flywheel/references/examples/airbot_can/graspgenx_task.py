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
3. Filter: confidence >= ``min_confidence``, then walk the survivors in a
   seeded random order.  Each candidate is first depth-seated with
   ``grasp_seating.seat_and_filter_grasps`` (orientation unchanged; advanced
   along its approach axis toward the can COM, then a bilateral finger
   closing probe rejects shallow/one-sided/colliding grasps), and the seated
   pose goes through the grasp IK path (home -> pregrasp with SLERP ->
   descend, 10 + 5 waypoints) -> gripper/robot clearance at pregrasp and
   grasp -> place path IK (vertical lift 0.10 m -> transfer -> lower) and
   place clearance.  No hand-tuned pitch/radial/height thresholds.
4. Stop validating once enough candidates passed (``TARGET_VALIDATED``) and
   pick one deterministically from the passing pool with
   ``np.random.default_rng([seed, attempt, TAG])``.  The server itself is not
   reproducible, so the chosen (seated) pose and the raw network pose are
   stored in the variant for replay/audit.

Top-up is off by default.  Only when the caller sets ``min_seated`` > 0 and
fewer seated candidates pass, open-feasible but unseated raw poses (which
skipped the closing probe) fill the pool up to ``min_seated``; they are marked
``seating.mode == "topup_unseated"``.

Errors (service unreachable, zero candidates, nothing executable) raise
``RuntimeError`` with funnel diagnostics instead of silently degrading.
"""

from __future__ import annotations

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

import grasp_seating  # noqa: E402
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
CAN_BODY = "asset/can"
# Static base/mount plate overlaps the table by this much in the MJCF; used as
# the lower bound for non-gripper robot geoms against the table (probe value).
BASE_MIN_TABLE_CLEARANCE_M = -0.037518729258249756
TABLE_TOL_M = 1e-4
GEOM_TOL_M = 1e-3
# Early stop: enough validated candidates to pick from (SPEC suggests 8-16).
TARGET_VALIDATED = 12
VISUAL_MESH = Path("meshes") / "can_visual.obj"


DEFAULT_CONFIG: dict[str, Any] = {
    "gripper_name": "airbot_g2",
    "num_grasps": 1000,
    "min_confidence": 0.7,
    "pregrasp_offset_m": 0.10,
    "min_clearance_m": 0.0,
    "ik_residual_max": 1e-3,
    "point_count": 3000,
    # 0 = no top-up.  N > 0: if fewer than N seated candidates pass, fill the
    # pool up to N with open-feasible unseated raw poses (marked in the variant).
    "min_seated": 0,
}

_POSITIVE_INT_KEYS = ("num_grasps", "point_count")
_FLOAT_KEYS = (
    "min_confidence",
    "pregrasp_offset_m",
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
    min_seated = merged["min_seated"]
    if isinstance(min_seated, (bool, np.bool_)) or not isinstance(min_seated, (int, np.integer)):
        raise ValueError(f"min_seated must be an integer, got {min_seated!r}")
    if int(min_seated) < 0:
        raise ValueError(f"min_seated must be >= 0, got {min_seated}")
    merged["min_seated"] = int(min_seated)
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


def _seat_one(
    model: Any, data: Any, robot: Any, pose: np.ndarray, confidence: float
) -> tuple[tuple[np.ndarray, dict[str, Any]] | None, str]:
    """Depth-seat one raw TCP pose; return ``((tcp, seating), "")`` or ``(None, reason)``.

    Reasons are ``base:<why>`` (no open-gripper IK/collision-free pose at all)
    or ``seat:<why>`` (open-feasible, but seating/closing probe rejected it).
    No top-up inside ``grasp_seating``: the caller decides that explicitly.
    """
    result = grasp_seating.seat_and_filter_grasps(
        model,
        data,
        robot,
        CAN_BODY,
        np.asarray(pose, dtype=np.float64)[None],
        np.array([float(confidence)]),
        cap=1,
        min_survivors_before_topup=0,
    )
    if len(result.poses) == 0:
        reasons = sorted(result.rejected_counts) or ["base:invalid"]
        return None, reasons[0]
    seating = {
        "mode": "seated",
        "delta_m": float(result.seat_deltas_m[0]),
        "pad_z_m": float(result.pad_z_m[0]),
    }
    return (np.asarray(result.poses[0], dtype=np.float64), seating), ""


def _pool_entry(
    candidate: int,
    tcp: np.ndarray,
    poses: np.ndarray,
    confidences: np.ndarray,
    validation: Mapping[str, float],
    seating: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "index": int(candidate),
        "tcp": tcp,
        "confidence": float(confidences[candidate]),
        "validation": dict(validation),
        "seating": dict(seating),
    }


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
        conf_indices = np.flatnonzero(conf_mask)
        if len(conf_indices) == 0:
            raise RuntimeError(
                "no GraspGenX candidate passed the confidence filter: "
                f"K={len(poses)}, conf>={cfg['min_confidence']}: 0"
            )

        rng = np.random.default_rng([int(seed), int(attempt), TAG])
        order = conf_indices[rng.permutation(len(conf_indices))]
        ctx = model_context(model)
        q_home = data.qpos.copy()
        home_pos = data.site_xpos[robot.tcp].copy()
        home_rot = data.site_xmat[robot.tcp].reshape(3, 3).copy()
        min_seated = int(cfg["min_seated"])
        target = max(TARGET_VALIDATED, min_seated)

        def validate(tcp: np.ndarray) -> tuple[dict[str, float] | None, str]:
            return _validate_candidate(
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

        pool: list[dict[str, Any]] = []
        unseated: list[int] = []  # open-feasible but failed seating (top-up only)
        rejections: Counter[str] = Counter()
        n_checked = 0
        for idx in order:
            n_checked += 1
            candidate = int(idx)
            seated, reason = _seat_one(model, data, robot, poses[candidate], confidences[candidate])
            if seated is None:
                rejections[reason] += 1
                if reason.startswith("seat:"):
                    unseated.append(candidate)
                continue
            tcp, seating = seated
            validation, reason = validate(tcp)
            if validation is None:
                rejections[reason] += 1
                continue
            pool.append(_pool_entry(candidate, tcp, poses, confidences, validation, seating))
            if len(pool) >= target:
                break
        n_seated = len(pool)
        if len(pool) < min_seated:
            for candidate in unseated:
                tcp = np.asarray(poses[candidate], dtype=np.float64)
                validation, reason = validate(tcp)
                if validation is None:
                    rejections["topup:" + reason] += 1
                    continue
                seating = {"mode": "topup_unseated", "delta_m": 0.0, "pad_z_m": None}
                pool.append(_pool_entry(candidate, tcp, poses, confidences, validation, seating))
                if len(pool) >= min_seated:
                    break
        if not pool:
            raise RuntimeError(
                "no GraspGenX candidate passed seating/IK/clearance validation: "
                f"K={len(poses)}, conf>={cfg['min_confidence']}: {len(conf_indices)}, "
                f"checked={n_checked}, rejections={dict(sorted(rejections.items()))}"
            )

        pick = int(rng.integers(len(pool)))
        chosen = pool[pick]
        candidate = chosen["index"]
        tcp = np.asarray(chosen["tcp"], dtype=np.float64)
        approach = tcp[:3, 2] / np.linalg.norm(tcp[:3, 2])
        pregrasp = tcp[:3, 3] - float(cfg["pregrasp_offset_m"]) * approach
        return {
            "kind": "graspgenx",
            "tcp_pose": tcp.tolist(),
            "raw_tcp_pose": np.asarray(poses[candidate], dtype=np.float64).tolist(),
            "approach": approach.tolist(),
            "confidence": float(chosen["confidence"]),
            # Audit only (90 = top-down, 0 = side); not used as a filter.
            "pitch_deg": float(np.degrees(np.arcsin(np.clip(-approach[2], -1.0, 1.0)))),
            "pregrasp_offset_m": float(cfg["pregrasp_offset_m"]),
            "tcp_position_m": tcp[:3, 3].tolist(),
            "pregrasp_position_m": pregrasp.tolist(),
            "candidate_index": int(candidate),
            "candidate_rank": int(pick),
            "n_candidates": int(len(poses)),
            "n_above_confidence": int(len(conf_indices)),
            "n_checked": int(n_checked),
            "n_validated": int(len(pool)),
            "n_seated": int(n_seated),
            "n_topup": int(len(pool) - n_seated),
            "min_seated": min_seated,
            "pool_size": int(len(pool)),
            "rejections": {str(k): int(v) for k, v in sorted(rejections.items())},
            "seating": dict(chosen["seating"]),
            "validation": dict(chosen["validation"]),
            "can_pose": {"pos": can_pos.tolist(), "yaw_rad": can_yaw},
            "point_cloud": {"n_points": int(len(local_pc)), "mesh": str(VISUAL_MESH)},
        }

    sampler.asset_dir = asset_dir  # type: ignore[attr-defined]
    return sampler

