"""TCP-pose diversity sampling on top of the graspgenx-grasp skill client.

Wraps ``graspgenx-grasp/scripts/graspgenx_client.py`` (imported via
``sys.path``; nothing is copied) to return ``(poses, confidences)`` pairs of
TCP grasp poses.  These are candidates only, not executability guarantees:
callers must still validate IK, collision and task success.

Operational notes from probing a deployed server (see the diversity skill
references for details):

* The server is stochastic (there is no usable seed); the same point cloud
  returns different candidates on every call.  Store the chosen pose in
  ``scene["diversity"]`` so the episode stays fixed and reproducible.
* ``topk_num_grasps < 64`` behaves anomalously on the server (wrong count,
  not sorted, slower).  Always request the full ``num_grasps`` list (the
  client default) and filter on the client side.
* The input point cloud frame and the returned poses share the same frame.
* Confidence is not executability: validate every pose with IK, geometry
  clearance and the task verifier before use.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Mapping

import numpy as np

_CLIENT_SCRIPTS = Path(__file__).resolve().parents[2] / "graspgenx-grasp" / "scripts"
if str(_CLIENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_CLIENT_SCRIPTS))

import graspgenx_client as _client  # noqa: E402

GraspGenXError = _client.GraspGenXError
Status = _client.Status

DEFAULT_INFER_TIMEOUT_MS = _client.DEFAULT_INFER_TIMEOUT_MS

# Gripper-base to TCP offset used by AIRBOT Play + G2 (``airbot_g2``).
TCP_OFFSET_M = 0.145

# Two TCP poses are near-duplicates when both position and orientation are
# within these tolerances.
DEDUPE_POS_TOL_M = 0.005
DEDUPE_ROT_TOL_RAD = float(np.deg2rad(5.0))

# One radian of rotation counts as this much translation when comparing poses
# during farthest-point selection.
ROT_DISTANCE_SCALE_M = 0.05


def status(timeout_ms: int = _client.DEFAULT_STATUS_TIMEOUT_MS) -> Status:
    """Return the client's health status; never raises."""
    return _client.status(timeout_ms=timeout_ms)


def available(timeout_ms: int = _client.DEFAULT_STATUS_TIMEOUT_MS) -> bool:
    """True when GraspGenX is configured and reachable; never raises."""
    return status(timeout_ms=timeout_ms).reachable


def _empty_poses() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.empty((0, 4, 4), dtype=np.float64),
        np.empty((0,), dtype=np.float64),
    )


def _grasp_base_to_tcp(grasps: np.ndarray, tcp_offset_m: float) -> np.ndarray:
    """Shift gripper-base poses to TCP poses along each pose's local +Z."""
    poses = np.asarray(grasps, dtype=np.float64).copy()
    poses[:, :3, 3] += poses[:, :3, 2] * float(tcp_offset_m)
    return poses


def _rotation_angle(r_a: np.ndarray, r_b: np.ndarray) -> float:
    trace = float(np.trace(r_a.T @ r_b))
    return float(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))


def _is_duplicate(candidate: np.ndarray, kept: np.ndarray) -> bool:
    pos_dist = float(np.linalg.norm(candidate[:3, 3] - kept[:3, 3]))
    if pos_dist > DEDUPE_POS_TOL_M:
        return False
    return _rotation_angle(candidate[:3, :3], kept[:3, :3]) <= DEDUPE_ROT_TOL_RAD


def _pose_distances(reference: np.ndarray, poses: np.ndarray) -> np.ndarray:
    pos_dist = np.linalg.norm(poses[:, :3, 3] - reference[:3, 3], axis=1)
    relative = np.matmul(poses[:, :3, :3], reference[:3, :3].T)
    trace = np.trace(relative, axis1=1, axis2=2)
    angle = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return pos_dist + ROT_DISTANCE_SCALE_M * angle


def _farthest_point_indices(
    poses: np.ndarray, top_k: int, rng: np.random.Generator
) -> list[int]:
    n = len(poses)
    if top_k <= 0 or n == 0:
        return []
    if n <= top_k:
        return list(range(n))
    first = int(rng.integers(n))
    selected = [first]
    min_dist = _pose_distances(poses[first], poses)
    while len(selected) < top_k:
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        np.minimum(min_dist, _pose_distances(poses[next_idx], poses), out=min_dist)
    return selected


def sample_tcp_grasp_poses(
    point_cloud_m: np.ndarray,
    gripper_name: str = "airbot_g2",
    *,
    rng: np.random.Generator,
    num: int = 1000,
    top_k: int = 16,
    min_confidence: float = 0.7,
    tcp_offset_m: float = 0.145,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to ``top_k`` diverse TCP grasp poses above ``min_confidence``.

    Returns ``(poses, confidences)``: ``poses`` is ``(M, 4, 4)`` float64 TCP
    poses in the point-cloud frame (gripper base shifted ``tcp_offset_m``
    along local +Z), ordered by farthest-point selection; ``confidences`` is
    ``(M,)`` float64. Returns empty float64 arrays when GraspGenX is
    unconfigured, unreachable or errors; check :func:`status` for the reason.
    """
    if num <= 0:
        raise ValueError(f"num must be > 0; got {num}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0; got {top_k}")

    try:
        grasps, confidences = _client.infer(
            point_cloud_m,
            gripper_name,
            num_grasps=num,
            timeout_ms=DEFAULT_INFER_TIMEOUT_MS,
        )
    except GraspGenXError:
        return _empty_poses()

    confidences = np.asarray(confidences, dtype=np.float64)
    keep = confidences >= float(min_confidence)
    if not np.any(keep):
        return _empty_poses()

    poses = _grasp_base_to_tcp(np.asarray(grasps, dtype=np.float64)[keep], tcp_offset_m)
    confidences = confidences[keep]

    order = np.argsort(-confidences, kind="stable")
    kept_poses: list[np.ndarray] = []
    kept_confidences: list[float] = []
    for idx in order:
        candidate = poses[idx]
        if any(_is_duplicate(candidate, kept) for kept in kept_poses):
            continue
        kept_poses.append(candidate)
        kept_confidences.append(float(confidences[idx]))

    kept_array = np.stack(kept_poses)
    selected = _farthest_point_indices(kept_array, top_k, rng)
    if not selected:
        return _empty_poses()
    return (
        kept_array[selected],
        np.asarray(kept_confidences, dtype=np.float64)[selected],
    )


def infer_tcp_grasp_poses(
    point_cloud_m: np.ndarray,
    gripper_name: str = "airbot_g2",
    *,
    num: int = 1000,
    top_k: int | None = None,
    tcp_offset_m: float = TCP_OFFSET_M,
    timeout_ms: int = DEFAULT_INFER_TIMEOUT_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all server grasp candidates converted to TCP poses.

    Unlike :func:`sample_tcp_grasp_poses`, this does not swallow client
    errors: it raises :class:`GraspGenXError` when the service is
    unconfigured, unreachable or replies with an error.  The full
    ``num_grasps`` list is requested (``topk_num_grasps=None`` on the wire;
    never pass ``topk_num_grasps < 64``) and sorted by descending confidence.
    ``top_k`` only truncates after sorting on the client side.

    Returns ``(poses, confidences)`` with ``poses`` ``(K, 4, 4)`` float64 TCP
    poses in the point cloud's frame and ``confidences`` ``(K,)`` float64.
    """
    if isinstance(num, (bool, np.bool_)) or int(num) <= 0:
        raise ValueError(f"num must be a positive integer, got {num!r}")
    if top_k is not None and (isinstance(top_k, (bool, np.bool_)) or int(top_k) < 0):
        raise ValueError(f"top_k must be None or >= 0, got {top_k!r}")
    grasps, confidences = _client.infer(
        point_cloud_m,
        gripper_name,
        num_grasps=int(num),
        timeout_ms=int(timeout_ms),
    )
    grasps = np.asarray(grasps, dtype=np.float64)
    confidences = np.asarray(confidences, dtype=np.float64)
    if len(grasps) == 0:
        return _empty_poses()
    poses = _grasp_base_to_tcp(grasps, tcp_offset_m)
    order = np.argsort(-confidences, kind="stable")
    if top_k is not None:
        order = order[: int(top_k)]
    return poses[order], confidences[order]


def rotation_z(angle_rad: float) -> np.ndarray:
    """Rotation matrix about +Z."""
    c, s = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a unit ``[w, x, y, z]`` quaternion."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"rotation must be 3x3, got {r.shape}")
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = np.array(
            [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        )
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = np.array(
            [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = np.array(
            [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
        )
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("cannot represent a zero rotation matrix as a quaternion")
    return q / norm


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """Convert a ``[w, x, y, z]`` quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("quaternion must be non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_rotation(r_a: np.ndarray, r_b: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc orientation interpolation between two rotation matrices."""
    qa = rotation_to_quaternion(r_a)
    qb = rotation_to_quaternion(r_b)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        q = qa + float(t) * (qb - qa)
        q = q / np.linalg.norm(q)
    else:
        theta = math.acos(dot)
        q = (
            math.sin((1.0 - float(t)) * theta) * qa
            + math.sin(float(t) * theta) * qb
        ) / math.sin(theta)
    return quaternion_to_rotation(q)


def pregrasp_pose(tcp_pose: np.ndarray, offset_m: float = 0.10) -> np.ndarray:
    """Retreat a TCP pose along its local -Z (approach axis) by ``offset_m``."""
    pose = np.asarray(tcp_pose, dtype=np.float64).copy()
    if pose.shape != (4, 4):
        raise ValueError(f"tcp_pose must be 4x4, got {pose.shape}")
    pose[:3, 3] -= pose[:3, 2] * float(offset_m)
    return pose


def pose_features(
    tcp_poses: np.ndarray, can_pos: np.ndarray, can_yaw_rad: float = 0.0
) -> dict[str, np.ndarray]:
    """Geometric features of TCP poses relative to an upright can at ``can_pos``.

    The can frame is the world frame rotated by ``can_yaw_rad`` about +Z (the
    can mesh origin is its geometric centre).  Returns 1-D arrays keyed by
    ``pitch_deg`` (90 = top-down, 0 = side, negative = from below),
    ``azimuth_approach_deg``, ``toward`` (dot of approach with the direction
    to the can centre), ``radial_m``, ``zrel_m``, ``closing_x_z`` and
    ``approach_z``.
    """
    poses = np.asarray(tcp_poses, dtype=np.float64)
    if poses.shape == (4, 4):
        poses = poses[None]
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"tcp_poses must be (K, 4, 4) or (4, 4), got {poses.shape}")
    centre = np.asarray(can_pos, dtype=np.float64)
    if centre.shape != (3,):
        raise ValueError(f"can_pos must be (3,), got {centre.shape}")
    r_can = rotation_z(can_yaw_rad)
    approach = poses[:, :3, 2]
    closing_x = poses[:, :3, 0]
    approach_local = approach @ r_can
    tcp_local = (poses[:, :3, 3] - centre) @ r_can
    pitch_deg = np.degrees(np.arcsin(np.clip(-approach_local[:, 2], -1.0, 1.0)))
    azimuth_deg = np.degrees(np.arctan2(approach[:, 1], approach[:, 0]))
    norm_tcp = np.linalg.norm(tcp_local, axis=1)
    direction_to_can = -tcp_local / np.maximum(norm_tcp, 1e-9)[:, None]
    toward = np.sum(approach_local * direction_to_can, axis=1)
    return {
        "pitch_deg": pitch_deg,
        "azimuth_approach_deg": azimuth_deg,
        "toward": toward,
        "radial_m": np.linalg.norm(tcp_local[:, :2], axis=1),
        "zrel_m": tcp_local[:, 2],
        "closing_x_z": closing_x[:, 2],
        "approach_z": approach[:, 2],
    }


def pose_filter_mask(
    features: Mapping[str, np.ndarray],
    *,
    min_pitch_deg: float = 80.0,
    min_toward: float = 0.3,
    max_radial_m: float = 0.03,
    max_abs_zrel_m: float = 0.065,
    max_abs_closing_x_z: float = 0.5,
) -> np.ndarray:
    """Boolean mask over :func:`pose_features` output.

    Keeps ``pitch_deg >= min_pitch_deg``, ``toward > min_toward``,
    ``radial_m <= max_radial_m``, ``abs(zrel_m) <= max_abs_zrel_m`` and
    ``abs(closing_x_z) <= max_abs_closing_x_z``.
    """
    keys = ("pitch_deg", "toward", "radial_m", "zrel_m", "closing_x_z")
    missing = [key for key in keys if key not in features]
    if missing:
        raise ValueError(f"pose features missing keys: {missing}")
    arrays = {key: np.asarray(features[key], dtype=np.float64) for key in keys}
    shape = arrays["pitch_deg"].shape
    for key, value in arrays.items():
        if value.shape != shape:
            raise ValueError(f"pose feature {key!r} shape {value.shape} != {shape}")
    return (
        (arrays["pitch_deg"] >= float(min_pitch_deg))
        & (arrays["toward"] > float(min_toward))
        & (arrays["radial_m"] <= float(max_radial_m))
        & (np.abs(arrays["zrel_m"]) <= float(max_abs_zrel_m))
        & (np.abs(arrays["closing_x_z"]) <= float(max_abs_closing_x_z))
    )


def sample_surface_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Area-weighted uniform surface samples on a triangle mesh.

    ``faces`` are 0-based triangles into ``vertices``; returns ``(count, 3)``
    float64 points in the mesh frame.
    """
    if isinstance(count, (bool, np.bool_)) or int(count) <= 0:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3), got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError(f"faces must be non-empty (M, 3), got {tris.shape}")
    if tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError("face vertex indices out of range")
    n = int(count)
    tri = verts[tris]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(areas.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("mesh has zero surface area")
    choice = rng.choice(len(tris), size=n, p=areas / total)
    u = rng.random(n)
    v = rng.random(n)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    selected = tri[choice]
    return (
        selected[:, 0]
        + u[:, None] * (selected[:, 1] - selected[:, 0])
        + v[:, None] * (selected[:, 2] - selected[:, 0])
    )
