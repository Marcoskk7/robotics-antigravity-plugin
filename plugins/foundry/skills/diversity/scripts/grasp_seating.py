"""Approach-axis 1D depth seating and unbiased feasibility prefilter for 6-DOF grasps.

Adapts raw 6-DOF grasp proposals from any generator into deeper, collision-
checked MuJoCo TCP poses for independent-finger parallel-jaw grippers
(validated on AIRBOT G2; coupled linkages such as xArm are rejected explicitly):

- Descending score order (stable on ties); zero tilt, direction, or top/side bias.
- Rotation matrix ``R`` is preserved bit-exact (0.00 deg orientation change).
- Advances each open-feasible pose along its approach axis ``+R[:, 2]`` toward
  the target COM while respecting arm IK, non-target environment clearance, and
  palm-to-target clearance.
- Rejects shallow fingertip grasps and closure collisions via an independent-
  finger discrete closing probe.
- Copies the caller's ``MjData`` via ``mj_copyData`` (preserving mocap and full
  scene state; note ``arm.ik`` may still use its own internal scratch buffer).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

DEFAULT_CAP = 256
DEFAULT_MIN_SURVIVORS_BEFORE_TOPUP = 16
DEFAULT_TARGET_Z_M = -0.004
DEFAULT_MAX_ADVANCE_M = 0.030
DEFAULT_ENV_MARGIN_M = 0.002
DEFAULT_PALM_MARGIN_M = 0.005
DEFAULT_GATE_PAD_Z_M = 0.005
DEFAULT_CLOSE_STEP_M = 0.001

_ADVANCE_STEP_M = 0.004
_IK_TOL = 1e-4
_PEN_ENV_M = 1e-4
_PEN_PAD_M = 1e-3
_ORTHO_TOL = 1e-4
_HINGE_CLOSE_STEPS = 36


@dataclass(frozen=True)
class SeatedGrasps:
    """Filtered and depth-seated world TCP grasp proposals."""

    poses: np.ndarray
    scores: np.ndarray
    original_indices: np.ndarray
    seat_deltas_m: np.ndarray
    pad_z_m: np.ndarray
    mode: str
    rejected_counts: dict[str, int]


def gripper_base_to_tcp(poses: np.ndarray, offset_z: float) -> np.ndarray:
    """Shift ``(K, 4, 4)`` floating-point poses along local ``+Z`` by ``offset_z``."""
    arr = np.asarray(poses)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"poses must have shape (K, 4, 4); got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"poses must have a floating dtype; got {arr.dtype}")
    out = arr.copy()
    if offset_z != 0.0 and len(out) > 0:
        out[:, :3, 3] = (
            out[:, :3, 3].astype(np.float64)
            + float(offset_z) * out[:, :3, 2].astype(np.float64)
        ).astype(out.dtype)
    return out


def _body_id(model: mujoco.MjModel, body: str | int) -> int:
    if isinstance(body, (int, np.integer)):
        bid = int(body)
        if not 0 < bid < model.nbody:
            raise ValueError(f"body id out of range: {bid}")
        return bid
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(body))
    if bid <= 0:
        raise ValueError(f"unknown body {body!r}")
    return int(bid)


def _lca_body(model: mujoco.MjModel, a: int, b: int) -> int:
    ancestors: set[int] = set()
    cur = a
    while cur > 0:
        ancestors.add(cur)
        cur = int(model.body_parentid[cur])
    cur = b
    while cur > 0 and cur not in ancestors:
        cur = int(model.body_parentid[cur])
    if cur <= 0:
        raise ValueError("finger pads do not share a non-world ancestor; pass palm_body")
    return cur


def _subtree_bodies(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    bodies: set[int] = set()
    for b in range(1, model.nbody):
        p = b
        while p > 0:
            if p == root_body_id:
                bodies.add(b)
                break
            p = int(model.body_parentid[p])
    return bodies


def _subtree_collision_geoms(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    bodies = _subtree_bodies(model, root_body_id)
    return {
        g
        for g in range(model.ngeom)
        if (model.geom_contype[g] or model.geom_conaffinity[g])
        and int(model.geom_bodyid[g]) in bodies
    }


def _infer_arm_root_body(model: mujoco.MjModel, arm: Any) -> int:
    q0_adr = int(arm.q[0])
    for j in range(model.njnt):
        if int(model.jnt_qposadr[j]) == q0_adr:
            body_id = int(model.jnt_bodyid[j])
            parent_id = int(model.body_parentid[body_id])
            return parent_id if parent_id > 0 else body_id
    body_id = int(model.site_bodyid[arm.tcp])
    while int(model.body_parentid[body_id]) > 0:
        body_id = int(model.body_parentid[body_id])
    return body_id


def _reject_coupled_gripper(
    model: mujoco.MjModel,
    work: mujoco.MjData,
    gripper_bodies: set[int],
    finger_jnts: list[int],
) -> None:
    finger_set = set(finger_jnts)
    gripper_jnts = {
        j for j in range(model.njnt) if int(model.jnt_bodyid[j]) in gripper_bodies
    }
    for eq in range(model.neq):
        if not bool(work.eq_active[eq]):
            continue
        eq_type = int(model.eq_type[eq])
        o1, o2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
        if eq_type == mujoco.mjtEq.mjEQ_JOINT:
            if (o1 in gripper_jnts or o2 in gripper_jnts) and not (
                o1 in finger_set and o2 in finger_set
            ):
                raise NotImplementedError(
                    "coupled-linkage grippers (joint equality to passive follower joints, "
                    "e.g. xArm four-bar) are not supported by independent-finger closing"
                )
        elif eq_type in (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_WELD):
            if o1 in gripper_bodies or o2 in gripper_bodies:
                raise NotImplementedError(
                    "coupled-linkage grippers (connect/weld constraint inside gripper subtree) "
                    "are not supported by independent-finger closing"
                )


def _pad_gap(
    model: mujoco.MjModel,
    work: mujoco.MjData,
    fq: np.ndarray,
    q_fingers: np.ndarray,
    lp: list[int],
    rp: list[int],
) -> float:
    work.qpos[fq] = q_fingers
    mujoco.mj_kinematics(model, work)
    return float(np.linalg.norm(work.geom_xpos[lp].mean(0) - work.geom_xpos[rp].mean(0)))


def _infer_finger_bounds(
    model: mujoco.MjModel,
    work: mujoco.MjData,
    fq: np.ndarray,
    finger_jnts: list[int],
    lp: list[int],
    rp: list[int],
    finger_open_q: np.ndarray | None,
    finger_closed_q: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if (finger_open_q is None) != (finger_closed_q is None):
        raise ValueError("pass both finger_open_q and finger_closed_q, or omit both")
    if finger_open_q is not None and finger_closed_q is not None:
        open_q = np.asarray(finger_open_q, dtype=np.float64)
        closed_q = np.asarray(finger_closed_q, dtype=np.float64)
        if open_q.shape != (2,) or closed_q.shape != (2,):
            raise ValueError("finger_open_q and finger_closed_q must each have length 2")
        if not (np.isfinite(open_q).all() and np.isfinite(closed_q).all()):
            raise ValueError("finger_open_q and finger_closed_q must be finite")
        return open_q, closed_q

    saved = work.qpos[fq].copy()
    try:
        lo = np.array([float(model.jnt_range[j, 0]) for j in finger_jnts], dtype=np.float64)
        hi = np.array([float(model.jnt_range[j, 1]) for j in finger_jnts], dtype=np.float64)
        gap_lo = _pad_gap(model, work, fq, lo, lp, rp)
        gap_hi = _pad_gap(model, work, fq, hi, lp, rp)
        if abs(gap_hi - gap_lo) <= 1e-4:
            raise ValueError(
                "cannot infer gripper open/closed polarity from joint ranges; "
                "pass finger_open_q and finger_closed_q explicitly"
            )
        return (hi, lo) if gap_hi > gap_lo else (lo, hi)
    finally:
        work.qpos[fq] = saved
        mujoco.mj_kinematics(model, work)


def _open_collision_reason(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gripper_geoms: set[int],
    pad_geoms: set[int],
    palm_geoms: set[int],
    target_geoms: set[int],
    env_geoms: list[int],
    *,
    env_margin: float,
    palm_margin: float,
    check_margins: bool,
) -> str | None:
    con = data.contact
    for g1, g2, d in zip(
        con.geom1[: data.ncon], con.geom2[: data.ncon], con.dist[: data.ncon]
    ):
        i1, i2 = int(g1), int(g2)
        if d >= -_PEN_ENV_M or ((i1 in gripper_geoms) == (i2 in gripper_geoms)):
            continue
        r, o = (i1, i2) if i1 in gripper_geoms else (i2, i1)
        if o in target_geoms:
            if r in pad_geoms and d >= -_PEN_PAD_M:
                continue
            return "target_penetration"
        return "env:" + model.body(int(model.geom_bodyid[o])).name

    if check_margins:
        ft = np.zeros(6)
        for rg in gripper_geoms:
            for eg in env_geoms:
                if (
                    mujoco.mj_geomDistance(model, data, rg, eg, env_margin + 0.001, ft)
                    < env_margin
                ):
                    return "margin_env:" + model.body(int(model.geom_bodyid[eg])).name
        for pg in palm_geoms:
            for tg in target_geoms:
                if (
                    mujoco.mj_geomDistance(model, data, pg, tg, palm_margin + 0.001, ft)
                    < palm_margin
                ):
                    return "margin_palm"
    return None


def seat_and_filter_grasps(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: Any,
    target_body: str | int,
    poses: np.ndarray,
    scores: np.ndarray,
    *,
    cap: int = DEFAULT_CAP,
    widths: np.ndarray | None = None,
    min_survivors_before_topup: int = DEFAULT_MIN_SURVIVORS_BEFORE_TOPUP,
    target_z_m: float = DEFAULT_TARGET_Z_M,
    max_advance_m: float = DEFAULT_MAX_ADVANCE_M,
    env_margin_m: float = DEFAULT_ENV_MARGIN_M,
    palm_margin_m: float = DEFAULT_PALM_MARGIN_M,
    gate_pad_z_m: float = DEFAULT_GATE_PAD_Z_M,
    finger_open_q: np.ndarray | None = None,
    finger_closed_q: np.ndarray | None = None,
    palm_body: str | int | None = None,
    arm_root_body: str | int | None = None,
) -> SeatedGrasps:
    """Filter and 1D-seat world TCP grasp proposals in descending score order.

    Args:
        model: MuJoCo model containing the robot, target object, and scene.
        data: Current MuJoCo state (copied via ``mj_copyData``; never mutated).
        arm: Robot arm adapter exposing ``q``, ``finger_q``, ``tcp``, ``pads``,
            ``limits``, and ``ik(position, rotation, start_qpos)``.
        target_body: Body name or ID of the target object to grasp.
        poses: ``(K, 4, 4)`` floating-point world TCP poses (``+Z`` approach).
        scores: ``(K,)`` proposal confidence scores (higher is better).
        cap: Maximum number of proposals to keep (default ``256``).
        widths: Optional ``(K,)`` grasp widths; non-finite or negative entries
            are rejected. Map surviving widths via ``widths[res.original_indices]``.
        min_survivors_before_topup: Minimum seated survivors before topping up
            from open-feasible unseated proposals (default ``16``).
        target_z_m: Target COM Z in TCP frame after seating (default ``-0.004`` m).
        max_advance_m: Maximum 1D forward advance along ``+R[:, 2]`` (default ``0.030`` m).
        env_margin_m: Min clearance to non-target env during advance (default ``0.002`` m).
        palm_margin_m: Min palm clearance to target during advance (default ``0.005`` m).
        gate_pad_z_m: Max allowed equal-weighted finger contact Z_tcp (default ``0.005`` m).
        finger_open_q: Optional ``(2,)`` open finger qpos (inferred geometrically if omitted).
        finger_closed_q: Optional ``(2,)`` closed finger qpos (must pair with ``finger_open_q``).
        palm_body: Optional gripper base body override (defaults to LCA of pad bodies).
        arm_root_body: Optional arm root body excluded from env distance checks.
    """
    poses_arr = np.asarray(poses)
    scores_arr = np.asarray(scores, dtype=np.float64)
    if poses_arr.ndim != 3 or poses_arr.shape[1:] != (4, 4):
        raise ValueError(f"poses must have shape (K, 4, 4); got {poses_arr.shape}")
    if not np.issubdtype(poses_arr.dtype, np.floating):
        raise TypeError(f"poses must have a floating dtype; got {poses_arr.dtype}")
    if scores_arr.shape != (len(poses_arr),):
        raise ValueError(
            f"scores must have shape ({len(poses_arr)},); got {scores_arr.shape}"
        )
    if widths is not None:
        widths_arr = np.asarray(widths, dtype=np.float64)
        if widths_arr.shape != (len(poses_arr),):
            raise ValueError(
                f"widths must have shape ({len(poses_arr)},); got {widths_arr.shape}"
            )
    else:
        widths_arr = None
    if cap <= 0:
        raise ValueError(f"cap must be positive; got {cap}")
    if not np.isfinite(max_advance_m) or max_advance_m < 0.0:
        raise ValueError(f"max_advance_m must be finite and >= 0; got {max_advance_m}")
    if len(arm.pads) != 2 or not arm.pads[0] or not arm.pads[1]:
        raise ValueError("arm.pads must define two non-empty finger pad geom groups")

    fq = np.asarray(arm.finger_q, dtype=int)
    if fq.size != 2:
        raise ValueError(f"seat_and_filter_grasps expects 2 finger joints; got {fq.size}")
    qadr_to_jnt = {int(model.jnt_qposadr[j]): j for j in range(model.njnt)}
    finger_jnts = [qadr_to_jnt[int(adr)] for adr in fq]

    lp_list = [int(g) for g in arm.pads[0]]
    rp_list = [int(g) for g in arm.pads[1]]
    lp, rp = set(lp_list), set(rp_list)
    pad_geoms = lp | rp

    target_bid = _body_id(model, target_body)
    palm_bid = (
        _body_id(model, palm_body)
        if palm_body is not None
        else _lca_body(
            model, int(model.geom_bodyid[lp_list[0]]), int(model.geom_bodyid[rp_list[0]])
        )
    )
    arm_root_bid = (
        _body_id(model, arm_root_body)
        if arm_root_body is not None
        else _infer_arm_root_body(model, arm)
    )

    work = mujoco.MjData(model)
    mujoco.mj_copyData(work, model, data)
    mujoco.mj_forward(model, work)
    q0 = work.qpos.copy()
    com = work.xipos[target_bid].copy()

    gripper_bodies = _subtree_bodies(model, palm_bid)
    _reject_coupled_gripper(model, work, gripper_bodies, finger_jnts)

    open_q, closed_q = _infer_finger_bounds(
        model, work, fq, finger_jnts, lp_list, rp_list, finger_open_q, finger_closed_q
    )
    is_slide = all(
        int(model.jnt_type[j]) == mujoco.mjtJoint.mjJNT_SLIDE for j in finger_jnts
    )

    limits = np.asarray(arm.limits, dtype=np.float64)
    lo, hi = limits[:, 0], limits[:, 1]
    starts = []
    for arm_q in [np.clip(q0[arm.q], lo, hi)] + [
        lo + frac * (hi - lo) for frac in (0.25, 0.5, 0.75)
    ]:
        s = q0.copy()
        s[arm.q] = arm_q
        s[fq] = open_q
        starts.append(s)

    arm_subtree = _subtree_collision_geoms(model, arm_root_bid)
    gripper_geoms = _subtree_collision_geoms(model, palm_bid) | pad_geoms
    palm_geoms = {g for g in gripper_geoms if int(model.geom_bodyid[g]) == palm_bid}
    if not palm_geoms:
        raise ValueError(
            f"palm body {model.body(palm_bid).name!r} has no collision geoms; pass palm_body"
        )
    target_geoms = _subtree_collision_geoms(model, target_bid)
    if not target_geoms:
        raise ValueError(f"no collision geoms found under target body {target_body!r}")
    env_geoms = [
        g
        for g in range(model.ngeom)
        if (model.geom_contype[g] or model.geom_conaffinity[g])
        and g not in gripper_geoms
        and g not in arm_subtree
        and g not in target_geoms
    ]
    env_set = set(env_geoms)

    sort_scores = np.where(np.isfinite(scores_arr), scores_arr, -np.inf)
    order = np.argsort(-sort_scores, kind="mergesort")

    def _ik_ok(q: np.ndarray, res: float) -> bool:
        return bool(
            np.isfinite(q).all()
            and np.isfinite(res)
            and 0.0 <= res <= _IK_TOL
            and np.all(q >= lo - 1e-9)
            and np.all(q <= hi + 1e-9)
        )

    def _pose(q_arm: np.ndarray, fingers: np.ndarray) -> None:
        work.qpos[:] = q0
        work.qpos[arm.q] = q_arm
        work.qpos[fq] = fingers
        mujoco.mj_forward(model, work)

    def _solve_open(pose: np.ndarray, idx: int) -> tuple[np.ndarray | None, str | None]:
        if not (np.isfinite(pose).all() and np.isfinite(scores_arr[idx])):
            return None, "invalid"
        if widths_arr is not None and (
            not np.isfinite(widths_arr[idx]) or widths_arr[idx] < 0.0
        ):
            return None, "invalid"
        R = pose[:3, :3].astype(np.float64, copy=False)
        x = pose[:3, 3].astype(np.float64, copy=False)
        if np.linalg.norm(R.T @ R - np.eye(3)) > _ORTHO_TOL or np.linalg.det(R) < 0.0:
            return None, "invalid"
        first_reason: str | None = None
        for start in starts:
            q, res = arm.ik(x, R, start.copy())
            if not _ik_ok(q, res):
                first_reason = first_reason or "ik"
                continue
            _pose(q, open_q)
            reason = _open_collision_reason(
                model, work, gripper_geoms, pad_geoms, palm_geoms, target_geoms, env_geoms,
                env_margin=env_margin_m, palm_margin=palm_margin_m, check_margins=False,
            )
            if reason is None:
                return q, None
            if first_reason in (None, "ik"):
                first_reason = reason
        return None, first_reason or "ik"

    def _close_probe(q_arm: np.ndarray, T: np.ndarray) -> tuple[bool, str | None, float]:
        done = [False, False]
        pts_by_finger: list[list[np.ndarray]] = [[], []]
        fsets = (lp, rp)
        qs = open_q.copy()
        direction = np.sign(closed_q - open_q)
        step_vec = (
            direction * DEFAULT_CLOSE_STEP_M
            if is_slide
            else (closed_q - open_q) / _HINGE_CLOSE_STEPS
        )
        max_iters = (
            max(1, int(np.ceil(float(np.max(np.abs(closed_q - open_q))) / DEFAULT_CLOSE_STEP_M)))
            if is_slide
            else _HINGE_CLOSE_STEPS
        )
        work.qpos[:] = q0
        work.qpos[arm.q] = q_arm
        for _ in range(max_iters):
            for k in (0, 1):
                if not done[k]:
                    nxt = qs[k] + step_vec[k]
                    if (direction[k] >= 0 and nxt >= closed_q[k]) or (
                        direction[k] < 0 and nxt <= closed_q[k]
                    ):
                        nxt = closed_q[k]
                    qs[k] = nxt
            work.qpos[fq] = qs
            mujoco.mj_forward(model, work)
            hit = [False, False]
            for ci in range(work.ncon):
                c = work.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if c.dist < -_PEN_ENV_M and (
                    (g1 in gripper_geoms and g2 in env_set)
                    or (g2 in gripper_geoms and g1 in env_set)
                ):
                    return False, "close_env_collision", float("nan")
                if c.dist <= 0.0:
                    for k in (0, 1):
                        if not done[k] and (
                            (g1 in fsets[k] and g2 in target_geoms)
                            or (g2 in fsets[k] and g1 in target_geoms)
                        ):
                            hit[k] = True
                            pts_by_finger[k].append(c.pos.copy())
            done[0] = done[0] or hit[0]
            done[1] = done[1] or hit[1]
            if done[0] and done[1]:
                break
        if not (done[0] and done[1]) or not pts_by_finger[0] or not pts_by_finger[1]:
            return False, "close_not_bilateral", float("nan")
        R = T[:3, :3].astype(np.float64, copy=False)
        p = T[:3, 3].astype(np.float64, copy=False)
        fz = [
            float(np.mean([(R.T @ (pt - p))[2] for pt in pts_by_finger[k]]))
            for k in (0, 1)
        ]
        return True, None, 0.5 * (fz[0] + fz[1])

    def _seat_and_gate(
        pose_orig: np.ndarray, q_base: np.ndarray
    ) -> tuple[np.ndarray | None, float, float, str | None]:
        R = pose_orig[:3, :3].astype(np.float64, copy=False)
        p = pose_orig[:3, 3].astype(np.float64, copy=False)
        a = R[:, 2]
        cz = float((com - p) @ a)
        d_goal = float(np.clip(cz - target_z_m, 0.0, max_advance_m))

        d_ok = 0.0
        q_ok = q_base.copy()
        d = 0.0
        while d < d_goal - 1e-9:
            d_next = min(d + _ADVANCE_STEP_M, d_goal)
            q_seed = q0.copy()
            q_seed[arm.q] = q_ok
            q_seed[fq] = open_q
            q_next, res = arm.ik(p + d_next * a, R, q_seed)
            if not _ik_ok(q_next, res):
                break
            _pose(q_next, open_q)
            if (
                _open_collision_reason(
                    model, work, gripper_geoms, pad_geoms, palm_geoms, target_geoms, env_geoms,
                    env_margin=env_margin_m, palm_margin=palm_margin_m, check_margins=True,
                )
                is not None
            ):
                break
            d_ok, q_ok, d = d_next, q_next, d_next

        Ts = pose_orig.copy()
        Ts[:3, 3] = (p + d_ok * a).astype(pose_orig.dtype)
        ok, creason, pad_z = _close_probe(q_ok, Ts)
        if not ok:
            return None, 0.0, float("nan"), creason
        if pad_z > gate_pad_z_m:
            return None, 0.0, pad_z, "shallow_pad_z"
        return Ts, d_ok, pad_z, None

    kept: dict[int, tuple[int, np.ndarray, float, float]] = {}
    base_fallback: list[tuple[int, int]] = []
    rejected: Counter[str] = Counter()

    for rank, raw_idx in enumerate(order):
        idx = int(raw_idx)
        q_base, base_reason = _solve_open(poses_arr[idx], idx)
        if q_base is None:
            rejected["base:" + (base_reason or "invalid")] += 1
            continue
        if len(base_fallback) < cap:
            base_fallback.append((rank, idx))
        Ts, delta_m, pad_z, seat_reason = _seat_and_gate(poses_arr[idx], q_base)
        if Ts is None:
            rejected["seat:" + (seat_reason or "rejected")] += 1
            continue
        kept[rank] = (idx, Ts, delta_m, pad_z)
        if len(kept) == cap:
            break

    seated_count = len(kept)
    if seated_count >= min_survivors_before_topup:
        mode = "seated_filtered"
    elif base_fallback:
        for rank, idx in base_fallback:
            if len(kept) >= cap:
                break
            if rank not in kept:
                kept[rank] = (idx, poses_arr[idx].copy(), 0.0, float("nan"))
        mode = "seated_plus_topup" if seated_count > 0 else "fallback_unseated"
    else:
        mode = "empty"

    ordered = [kept[r] for r in sorted(kept)]
    orig_ids = np.asarray([x[0] for x in ordered], dtype=np.int64)
    return SeatedGrasps(
        poses=(
            np.stack([x[1] for x in ordered])
            if ordered
            else np.empty((0, 4, 4), dtype=poses_arr.dtype)
        ),
        scores=scores_arr[orig_ids],
        original_indices=orig_ids,
        seat_deltas_m=np.asarray([x[2] for x in ordered], dtype=np.float64),
        pad_z_m=np.asarray([x[3] for x in ordered], dtype=np.float64),
        mode=mode,
        rejected_counts=dict(rejected),
    )
