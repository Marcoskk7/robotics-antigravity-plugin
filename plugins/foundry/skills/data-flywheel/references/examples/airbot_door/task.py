"""Reference task: AIRBOT Play + G2 opens a Robosuite door.

The task builds its scene from the pinned Robosuite ``objects/door.xml`` asset
(fetched on demand by ``asset-intake``), mounts the door on a mocap anchor so
each seed can place it, and drives the arm through a deterministic expert:
side grasp of the handle bar, pull along the hinge arc, release and retreat.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
_SKILLS = _HERE.parents[3]
for _relative in ("airbot-play-g2/scripts", "data-flywheel/scripts", "asset-intake/scripts"):
    _path = str(_SKILLS / _relative)
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from airbot_robot import Robot, robot_spec  # noqa: E402
from airbot_mjcf import MANIFEST as AIRBOT_MANIFEST  # noqa: E402
from frozen_judge import load_frozen_judge  # noqa: E402
from robosuite_assets import ROBOSUITE_REVISION, fetch_robosuite_asset  # noqa: E402
from task import ExpertStep, Task  # noqa: E402

TABLE_Z = 0.0
ARENA_RELATIVE_PATH = "arenas/table_arena.xml"
# table_arena's table top sits at z=0.8 around the origin; shift the whole arena
# so the top is at TABLE_Z and the 0.8 m table spans x in [-0.04, 0.76].
ARENA_OFFSET = (0.36, 0.0, TABLE_Z - 0.8)
# Frame the default free camera (and MuJoCo Studio's initial view) on the
# robot + door workspace instead of the whole arena room.
VIEW_CENTER = (0.42, 0.0, 0.22)
VIEW_EXTENT = 0.75
DOOR_ANCHOR_Z = 0.30
DOOR_Z_RANGE = (0.29, 0.33)
DOOR_X_RANGE = (0.63, 0.69)
DOOR_Y_RANGE = (0.04, 0.16)
DOOR_YAW_RANGE = (-0.10, 0.10)
DOOR_RELATIVE_PATH = "objects/door.xml"
HINGE_RANGE_RAD = 0.4
PULL_TEST_RAD = 0.42
PULL_TARGET_RAD = 0.41
PULL_TARGET_RANGE_RAD = (0.32, 0.41)
INITIAL_ARM_OFFSET_RAD = 0.30
PARTIAL_OPEN_RAD = 0.15
PRE_GRASP_OFFSET_M = 0.06
RETREAT_OFFSET_M = 0.05
MISS_HANDLE_OFFSET_M = 0.06
CONTROL_DT = 0.02
STEPS = 560
FAILURE_TYPES = ("miss_handle", "never_close", "partial_open")
INSTRUCTION = "pull the door open by its handle"
CAMERAS = ("scene_cam", "wrist_cam")
# Fixed third-person camera: left-front-above, looking at [0.38, 0.05, 0.18].
SCENE_CAM_POS = (-0.45, -0.75, 0.95)
SCENE_CAM_XYAXES = (0.694, -0.72, 0.0, 0.3999, 0.3855, 0.8316)
SCENE_CAM_FOVY = 50.0
PHASE_DURATIONS = (
    ("approach_q", 2.0),
    ("insert", 1.0),
    ("close", 0.8),
    ("pull", 3.5),
    ("hold", 0.5),
    ("open", 0.8),
    ("retreat", 0.8),
    ("settle", 1.8),
)
_SIDE_ROTATION = np.column_stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
_ROOT_ANCHOR = (0.66, 0.10, 0.0)
_ROOT_ARM_SEED = np.array([0.4, -1.0, 0.7, -0.8, -0.6, -0.7])
_HOMOTOPY_STEPS = 20
_MAX_BRANCH_RESIDUAL = 0.05


@dataclass(frozen=True)
class DoorPlan:
    """Immutable expert plan; failure transforms replace fields, never mutate."""

    home_q: np.ndarray
    pre_q: np.ndarray
    pre_residual: float
    pre_pos: np.ndarray
    pre_rotation: np.ndarray
    handle_xyz: np.ndarray
    hinge_xy: np.ndarray
    anchor_rotation: np.ndarray
    pull_target_rad: float = PULL_TARGET_RAD
    outward_offset_m: float = 0.0
    close_gripper: bool = True


def smooth(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x ** 3 * (10 + x * (-15 + 6 * x))


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def handle_pose(plan: DoorPlan, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """World TCP target (position, rotation) while the door is at angle phi."""
    c, s = np.cos(phi), np.sin(phi)
    rel = plan.handle_xyz[:2] - plan.hinge_xy
    xy = plan.hinge_xy + np.array([[c, -s], [s, c]]) @ rel
    position = np.array([xy[0], xy[1], plan.handle_xyz[2]])
    rotation = plan.anchor_rotation @ rotation_z(phi) @ _SIDE_ROTATION
    if plan.outward_offset_m:
        outward = plan.anchor_rotation @ rotation_z(phi) @ np.array([-1.0, 0.0, 0.0])
        position = position + plan.outward_offset_m * outward
    return position, rotation


def resolve_door_xml(asset_xml: Path | None = None) -> Path:
    if asset_xml is not None:
        path = Path(asset_xml).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"door XML not found: {path}")
        return path
    path = fetch_robosuite_asset(DOOR_RELATIVE_PATH)
    if not path.is_file():
        raise RuntimeError(f"door asset fetch did not produce a file: {path}")
    return path


def _door_spec(asset_xml: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(asset_xml))
    hinges = [joint for joint in spec.joints if joint.name == "hinge"]
    if len(hinges) != 1:
        raise ValueError(f"expected one door hinge joint, found {len(hinges)}")
    # Robosuite door.xml omits <compiler angle="radian"/>, so MjSpec reads the
    # 0..0.4 range as degrees. Setting the attached value in degrees yields a
    # compiled 0..0.4 rad hinge range; build() verifies the compiled result.
    hinges[0].range = [0.0, float(np.degrees(HINGE_RANGE_RAD))]
    return spec


def airbot_revision() -> str:
    """AIRBOT asset revision as resolved by ``airbot_mjcf.resolve_airbot_xml``."""
    return os.environ.get("FOUNDRY_ASSET_REVISION") or json.loads(AIRBOT_MANIFEST.read_text())["revision"]


def asset_revisions() -> dict[str, str]:
    return {"airbot_play_g2": airbot_revision(), "robosuite": ROBOSUITE_REVISION}


def resolve_arena_xml() -> Path:
    path = fetch_robosuite_asset(ARENA_RELATIVE_PATH)
    if not path.is_file():
        raise RuntimeError(f"arena asset fetch did not produce a file: {path}")
    return path


def _build_model(asset_xml: Path) -> tuple[Any, Robot, dict[str, Any]]:
    spec = robot_spec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center = list(VIEW_CENTER)
    spec.stat.extent = VIEW_EXTENT
    arena_xml = resolve_arena_xml()
    arena_frame = spec.worldbody.add_frame(pos=list(ARENA_OFFSET))
    spec.attach(mujoco.MjSpec.from_file(str(arena_xml)), prefix="arena/", frame=arena_frame)
    spec.worldbody.add_camera(
        name="scene_cam",
        pos=list(SCENE_CAM_POS),
        xyaxes=list(SCENE_CAM_XYAXES),
        fovy=SCENE_CAM_FOVY,
    )
    anchor = spec.worldbody.add_body(name="door_anchor", mocap=True)
    spec.attach(_door_spec(asset_xml), prefix="asset/", frame=anchor.add_frame())
    model = spec.compile()
    _validate_scene_model(model)
    properties = {
        "door_xml": str(asset_xml),
        "arena_xml": str(arena_xml),
        "robosuite_revision": ROBOSUITE_REVISION,
        "door_relative_path": DOOR_RELATIVE_PATH,
        "arena_relative_path": ARENA_RELATIVE_PATH,
        "hinge_range_rad": [0.0, HINGE_RANGE_RAD],
        "door_anchor_z_m": DOOR_ANCHOR_Z,
        "model_xml": spec.to_xml(),
    }
    return model, Robot(model), properties


def _validate_scene_model(model: Any) -> None:
    hinge = model.joint("asset/hinge")
    if not np.allclose(model.jnt_range[hinge.id], [0.0, HINGE_RANGE_RAD], atol=1e-6):
        raise ValueError(
            f"compiled door hinge range is {model.jnt_range[hinge.id].tolist()}, "
            f"expected [0, {HINGE_RANGE_RAD}] rad"
        )
    if model.body_mocapid[model.body("door_anchor").id] < 0:
        raise ValueError("door_anchor must be a mocap body")
    for name in (
        "arena/table_collision", "arena/floor",
        "asset/handle", "asset/panel", "asset/handle_base",
    ):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) < 0:
            raise ValueError(f"scene model is missing geom {name!r}")


def _initialize_data(model: Any, robot: Robot, seed: int) -> tuple[Any, dict[str, Any]]:
    data = mujoco.MjData(model)
    robot.initialize(data)
    rng = np.random.default_rng(seed)
    x = float(rng.uniform(*DOOR_X_RANGE))
    y = float(rng.uniform(*DOOR_Y_RANGE))
    yaw = float(rng.uniform(*DOOR_YAW_RANGE))
    target_rad = float(
        np.random.default_rng([int(seed), 130363]).uniform(*PULL_TARGET_RANGE_RAD)
    )
    offset = np.random.default_rng([int(seed), 7919]).uniform(
        -INITIAL_ARM_OFFSET_RAD, INITIAL_ARM_OFFSET_RAD, size=6
    )
    z = float(np.random.default_rng([int(seed), 104729]).uniform(*DOOR_Z_RANGE))
    anchor_id = int(model.body_mocapid[model.body("door_anchor").id])
    data.mocap_pos[anchor_id] = [x, y, DOOR_ANCHOR_Z]
    data.mocap_quat[anchor_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    hinge = model.joint("asset/hinge")
    data.qpos[model.jnt_qposadr[hinge.id]] = 0.0
    mujoco.mj_forward(model, data)
    handle_id = model.geom("asset/handle").id
    nominal_handle_xyz = data.geom_xpos[handle_id].copy()
    start_q = _canonical_start_q(robot, data, np.array([x, y]), yaw, nominal_handle_xyz)
    arm_q = start_q + offset
    data.mocap_pos[anchor_id] = [x, y, z]
    data.qpos[robot.q] = arm_q
    data.ctrl[robot.arm_ctrl] = arm_q
    data.ctrl[robot.grip_ctrl] = robot.open_ctrl
    mujoco.mj_forward(model, data)
    handle_xyz = data.geom_xpos[handle_id].copy()
    handle_quat = np.zeros(4)
    mujoco.mju_mat2Quat(handle_quat, data.geom_xmat[handle_id].copy())
    scene = {
        "door_anchor_pose": np.r_[data.mocap_pos[anchor_id], data.mocap_quat[anchor_id]].tolist(),
        "door_anchor_xy_m": [x, y],
        "door_yaw_rad": yaw,
        "door_anchor_z_m": z,
        "hinge_xy_m": data.xanchor[hinge.id][:2].tolist(),
        "hinge_range_rad": [0.0, HINGE_RANGE_RAD],
        "handle_initial_xyz_m": handle_xyz.tolist(),
        "handle_initial_quaternion_wxyz": handle_quat.tolist(),
        "initial_arm_qpos": arm_q.tolist(),
        "initial_arm_offset": offset.tolist(),
        "pull_target_rad": target_rad,
        "table_z_m": TABLE_Z,
    }
    return data, scene


def _canonical_start_q(
    robot: Robot,
    data: Any,
    anchor_xy: np.ndarray,
    yaw: float,
    handle_xyz: np.ndarray,
) -> np.ndarray:
    local_handle_xy = rotation_z(-yaw)[:2, :2] @ (handle_xyz[:2] - anchor_xy)
    pre, rotation = _pre_pose_for_anchor(
        np.asarray(_ROOT_ANCHOR[:2], dtype=float),
        float(_ROOT_ANCHOR[2]),
        local_handle_xy,
        float(handle_xyz[2]),
    )
    state = data.qpos.copy()
    state[robot.q] = _ROOT_ARM_SEED
    q, residual = robot.ik(pre, rotation, state)
    if residual > 1e-3:
        raise RuntimeError(f"could not solve canonical door start IK: {residual}")
    return q


def _kinematic_arc_residual(robot: Robot, data: Any, plan: DoorPlan) -> tuple[float, bool]:
    prev = data.qpos.copy()
    prev[robot.q] = plan.pre_q
    max_residual = plan.pre_residual
    for sample in np.linspace(0.0, 1.0, 12):
        target = plan.pre_pos + (plan.handle_xyz - plan.pre_pos) * sample
        q, residual = robot.ik(target, plan.pre_rotation, prev)
        prev[robot.q] = q
        max_residual = max(max_residual, residual)
        if residual > _MAX_BRANCH_RESIDUAL:
            return max_residual, False
    for phi in np.linspace(0.0, PULL_TEST_RAD, 25):
        target, rotation = handle_pose(plan, float(phi))
        q, residual = robot.ik(target, rotation, prev)
        prev[robot.q] = q
        max_residual = max(max_residual, residual)
        if residual > _MAX_BRANCH_RESIDUAL:
            return max_residual, False
    return max_residual, True


def _pre_pose_for_anchor(
    anchor_xy: np.ndarray,
    yaw: float,
    local_handle_xy: np.ndarray,
    handle_z: float,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_z(yaw)
    handle_xy = anchor_xy + rotation[:2, :2] @ local_handle_xy
    outward = rotation @ np.array([-1.0, 0.0, 0.0])
    position = np.r_[handle_xy, handle_z] + PRE_GRASP_OFFSET_M * outward
    return position, rotation @ _SIDE_ROTATION


def _homotopy_pre_branch(
    robot: Robot,
    data: Any,
    plan: DoorPlan,
    anchor_xy: np.ndarray,
    yaw: float,
    local_handle_xy: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Track one continuous IK branch from a fixed root door pose."""
    root_pre, root_rot = _pre_pose_for_anchor(
        np.asarray(_ROOT_ANCHOR[:2], dtype=float),
        float(_ROOT_ANCHOR[2]),
        local_handle_xy,
        float(plan.handle_xyz[2]),
    )
    state = data.qpos.copy()
    state[robot.q] = _ROOT_ARM_SEED
    q, residual = robot.ik(root_pre, root_rot, state)
    if residual > 1e-3:
        raise RuntimeError(f"could not solve canonical root door pre-grasp IK: {residual}")
    start = np.asarray(_ROOT_ANCHOR, dtype=float)
    end = np.asarray([anchor_xy[0], anchor_xy[1], yaw], dtype=float)
    for index in range(1, _HOMOTOPY_STEPS + 1):
        pose = start + (end - start) * (index / _HOMOTOPY_STEPS)
        pre, rot = _pre_pose_for_anchor(
            pose[:2], float(pose[2]), local_handle_xy, float(plan.handle_xyz[2])
        )
        state[robot.q] = q
        q, residual = robot.ik(pre, rot, state)
    state[robot.q] = q
    return robot.ik(plan.pre_pos, plan.pre_rotation, state)


def _select_pre_branch(
    robot: Robot, data: Any, plan: DoorPlan, scene: dict[str, Any]
) -> tuple[np.ndarray, float]:
    anchor_xy = np.asarray(scene["door_anchor_xy_m"], dtype=float)
    yaw = float(scene["door_yaw_rad"])
    local_handle_xy = rotation_z(-yaw)[:2, :2] @ (
        plan.handle_xyz[:2] - anchor_xy
    )
    q, residual = _homotopy_pre_branch(robot, data, plan, anchor_xy, yaw, local_handle_xy)
    candidate = dataclasses.replace(plan, pre_q=q.copy(), pre_residual=float(residual))
    max_residual, valid = _kinematic_arc_residual(robot, data, candidate)
    if residual > 1e-3 or not valid:
        raise RuntimeError(
            f"door IK branch failed kinematic check (pre={residual:.6f}, arc={max_residual:.6f})"
        )
    return q.copy(), float(residual)


def build_plan(
    model: Any, data: Any, robot: Robot, scene: dict[str, Any]
) -> DoorPlan:
    home_q = data.qpos.copy()
    anchor_rotation = rotation_z(float(scene["door_yaw_rad"]))
    handle_xyz = np.asarray(scene["handle_initial_xyz_m"], dtype=float)
    hinge_xy = np.asarray(scene["hinge_xy_m"], dtype=float)
    outward = anchor_rotation @ np.array([-1.0, 0.0, 0.0])
    pre_pos = handle_xyz + PRE_GRASP_OFFSET_M * outward
    pre_rotation = anchor_rotation @ _SIDE_ROTATION
    plan = DoorPlan(
        home_q=home_q,
        pre_q=home_q[robot.q].copy(),
        pre_residual=0.0,
        pre_pos=pre_pos,
        pre_rotation=pre_rotation,
        handle_xyz=handle_xyz,
        hinge_xy=hinge_xy,
        anchor_rotation=anchor_rotation,
        pull_target_rad=float(scene.get("pull_target_rad", PULL_TARGET_RAD)),
    )
    pre_q, pre_residual = _select_pre_branch(robot, data, plan, scene)
    return dataclasses.replace(plan, pre_q=pre_q, pre_residual=pre_residual)


def transform(plan: DoorPlan, failure_type: str) -> DoorPlan:
    if failure_type not in FAILURE_TYPES:
        raise ValueError(f"unknown failure type: {failure_type}")
    if failure_type == "miss_handle":
        return dataclasses.replace(plan, outward_offset_m=MISS_HANDLE_OFFSET_M)
    if failure_type == "never_close":
        return dataclasses.replace(plan, close_gripper=False)
    return dataclasses.replace(plan, pull_target_rad=PARTIAL_OPEN_RAD)


def _command_step(
    name: str,
    target: np.ndarray,
    rotation: np.ndarray,
    grip: float,
    q: np.ndarray,
    residual: float,
    robot: Robot,
    model: Any,
) -> ExpertStep:
    ctrl = np.zeros(model.nu, dtype=float)
    ctrl[robot.arm_ctrl] = q
    ctrl[robot.grip_ctrl] = grip
    return ExpertStep(
        name=name,
        ctrl=ctrl,
        extra={"tcp_target_m": np.asarray(target, dtype=float), "ik_residual": residual},
    )


def _approach_steps(plan: DoorPlan, robot: Robot, model: Any) -> Iterable[ExpertStep]:
    count = round(PHASE_DURATIONS[0][1] / CONTROL_DT)
    start_q = plan.home_q[robot.q].copy()
    for index in range(count):
        blend = smooth((index + 1) / count)
        q = start_q + (plan.pre_q - start_q) * blend
        yield _command_step(
            "approach_q", plan.pre_pos, plan.pre_rotation, robot.open_ctrl,
            q, plan.pre_residual, robot, model,
        )


def _cartesian_phase(
    name: str,
    duration: float,
    target_fn: Any,
    rotation_fn: Any,
    grip_fn: Any,
    plan: DoorPlan,
    prev_q: list[np.ndarray],
    robot: Robot,
    model: Any,
) -> Iterable[ExpertStep]:
    count = round(duration / CONTROL_DT)
    for index in range(count):
        s = (index + 1) / count
        target, rotation = target_fn(s), rotation_fn(s)
        q, residual = robot.ik(target, rotation, prev_q[0])
        prev_q[0][robot.q] = q
        yield _command_step(
            name, target, rotation, grip_fn(s), q, residual, robot, model
        )


def _expert_steps(
    model: Any, data: Any, robot: Robot, plan: DoorPlan
) -> Iterable[ExpertStep]:
    yield from _approach_steps(plan, robot, model)
    prev_q = [data.qpos.copy()]
    prev_q[0][robot.q] = plan.pre_q
    grip_start = robot.open_ctrl
    grip_closed = robot.close_ctrl if plan.close_gripper else robot.open_ctrl
    grasp_target, grasp_rot = handle_pose(plan, 0.0)

    yield from _cartesian_phase(
        "insert", 1.0,
        lambda s: plan.pre_pos + (grasp_target - plan.pre_pos) * smooth(s),
        lambda s: grasp_rot,
        lambda s: grip_start,
        plan, prev_q, robot, model,
    )
    yield from _cartesian_phase(
        "close", 0.8,
        lambda s: grasp_target,
        lambda s: grasp_rot,
        lambda s: grip_start + (grip_closed - grip_start) * smooth(s),
        plan, prev_q, robot, model,
    )
    yield from _cartesian_phase(
        "pull", 3.5,
        lambda s: handle_pose(plan, smooth(s) * plan.pull_target_rad)[0],
        lambda s: handle_pose(plan, smooth(s) * plan.pull_target_rad)[1],
        lambda s: grip_closed,
        plan, prev_q, robot, model,
    )
    end_pos, end_rot = handle_pose(plan, plan.pull_target_rad)
    yield from _cartesian_phase(
        "hold", 0.5, lambda s: end_pos, lambda s: end_rot, lambda s: grip_closed,
        plan, prev_q, robot, model,
    )
    yield from _cartesian_phase(
        "open", 0.8, lambda s: end_pos, lambda s: end_rot,
        lambda s: grip_closed + (robot.open_ctrl - grip_closed) * smooth(s),
        plan, prev_q, robot, model,
    )
    outward = plan.anchor_rotation @ rotation_z(plan.pull_target_rad) @ np.array([-1.0, 0.0, 0.0])
    retreat_pos = end_pos + RETREAT_OFFSET_M * outward
    yield from _cartesian_phase(
        "retreat", 0.8,
        lambda s: end_pos + (retreat_pos - end_pos) * smooth(s),
        lambda s: end_rot, lambda s: robot.open_ctrl,
        plan, prev_q, robot, model,
    )
    yield from _cartesian_phase(
        "settle", 1.8, lambda s: retreat_pos, lambda s: end_rot,
        lambda s: robot.open_ctrl, plan, prev_q, robot, model,
    )


def _expert(
    model: Any,
    data: Any,
    robot: Robot,
    properties: dict[str, Any],
    scene: dict[str, Any],
    transform_fn: Any = None,
) -> Iterable[ExpertStep]:
    plan = build_plan(model, data, robot, scene)
    if transform_fn is not None:
        plan = transform_fn(plan)
    yield from _expert_steps(model, data, robot, plan)


def _door_geom_ids(model: Any) -> set[int]:
    return {
        index
        for index in range(model.ngeom)
        if model.geom(index).name.startswith("asset/")
    }


def _state(model: Any, data: Any, robot: Robot) -> dict[str, Any]:
    hinge = model.joint("asset/hinge")
    hinge_adr = model.jnt_qposadr[hinge.id]
    hinge_dof = model.jnt_dofadr[hinge.id]
    handle_id = model.geom("asset/handle").id
    handle_quat = np.zeros(4)
    mujoco.mju_mat2Quat(handle_quat, data.geom_xmat[handle_id].copy())
    tcp_quat = np.zeros(4)
    mujoco.mju_mat2Quat(tcp_quat, data.site_xmat[robot.tcp].copy())
    door_geoms = _door_geom_ids(model)
    counts = np.zeros(2, dtype=int)
    forces = np.zeros(2)
    all_pairs, distances, contact_forces, positions = [], [], [], []
    for contact_id, contact in enumerate(data.contact):
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, contact_id, force)
        pair = {int(contact.geom1), int(contact.geom2)}
        all_pairs.append([int(contact.geom1), int(contact.geom2)])
        distances.append(float(contact.dist))
        contact_forces.append(force)
        positions.append(contact.pos.copy())
        if pair & door_geoms:
            for side, pads in enumerate(robot.pads):
                if pair & set(pads):
                    counts[side] += 1
                    forces[side] += abs(force[0])
    return {
        "time_s": data.time,
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "door_angle_rad": float(data.qpos[hinge_adr]),
        "door_angular_velocity_rad_s": float(data.qvel[hinge_dof]),
        "handle_pose": np.r_[data.geom_xpos[handle_id], handle_quat],
        "tcp_pose": np.r_[data.site_xpos[robot.tcp], tcp_quat],
        "gripper_opening_m": robot.opening(data),
        "finger_door_contact_count": counts,
        "finger_door_normal_force_n": forces,
        "ncon": int(data.ncon),
        "pairs": all_pairs,
        "distances": distances,
        "forces": contact_forces,
        "positions": positions,
    }


def _pack(states: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    sparse = ("pairs", "distances", "forces", "positions")
    dense = {
        key: np.asarray([record[key] for record in states])
        for key in states[0]
        if key not in sparse
    }
    dense["contact_offsets"] = np.r_[0, np.cumsum([len(s["pairs"]) for s in states])]
    for key, width in (("pairs", 2), ("forces", 6), ("positions", 3)):
        dtype = int if key == "pairs" else float
        dense["contact_" + key] = np.asarray(
            [v for s in states for v in s[key]], dtype=dtype
        ).reshape(-1, width)
    dense["contact_distances_m"] = np.asarray(
        [v for s in states for v in s["distances"]]
    )
    return dense


def _facts(arrays: dict[str, np.ndarray], scene: dict[str, Any]) -> dict[str, Any]:
    angle = arrays["door_angle_rad"]
    angular_velocity = arrays["door_angular_velocity_rad_s"]
    tail = round(1.0 / CONTROL_DT)
    tail = min(tail, len(angle))
    reached = np.flatnonzero(angle >= 0.30)
    first_open_step = int(reached[0]) if len(reached) else None
    return {
        "final_door_angle_rad": float(angle[-1]),
        "max_door_angle_rad": float(angle.max()),
        "first_step_at_or_above_0p30_rad": first_open_step,
        "final_door_angular_velocity_rad_s": float(angular_velocity[-1]),
        "last_1s_max_abs_door_angular_velocity_rad_s": float(
            np.max(np.abs(angular_velocity[-tail:]))
        ),
        "final_handle_pose": arrays["handle_pose"][-1].tolist(),
        "final_tcp_pose": arrays["tcp_pose"][-1].tolist(),
        "final_gripper_opening_m": float(arrays["gripper_opening_m"][-1]),
        "last_1s_finger_door_contact_count_mean": arrays[
            "finger_door_contact_count"
        ][-tail:].mean(0).tolist(),
        "last_1s_finger_door_normal_force_mean_n": arrays[
            "finger_door_normal_force_n"
        ][-tail:].mean(0).tolist(),
        "final_ncon": int(arrays["ncon"][-1]),
        "door_anchor_xy_m": scene["door_anchor_xy_m"],
        "door_yaw_rad": scene["door_yaw_rad"],
    }


def _initial_arrays(data: Any, scene: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "door_anchor_xy_m": np.asarray(scene["door_anchor_xy_m"], dtype=float),
        "door_yaw_rad": np.asarray(scene["door_yaw_rad"], dtype=float),
        "door_anchor_pose": np.asarray(scene["door_anchor_pose"], dtype=float),
        "hinge_xy_m": np.asarray(scene["hinge_xy_m"], dtype=float),
        "handle_initial_xyz_m": np.asarray(scene["handle_initial_xyz_m"], dtype=float),
        "initial_arm_qpos": np.asarray(scene["initial_arm_qpos"], dtype=float),
        "pull_target_rad": np.asarray(scene["pull_target_rad"], dtype=float),
    }


def _manifest_extras(model: Any, robot: Robot) -> dict[str, Any]:
    return {
        "finger_contact_geometry_ids": robot.pads,
        "finger_contact_body_names": [
            model.body(model.geom_bodyid[pads[0]]).name for pads in robot.pads
        ],
        "door_geometry_names": sorted(
            model.geom(index).name for index in _door_geom_ids(model)
        ),
    }


def _make_scorer(judge_dir: Path):
    judge_fn, hashes = load_frozen_judge(judge_dir)

    def judge_scene(names: list[str], scene: dict[str, Any]):
        door = {i for i, name in enumerate(names) if name.startswith("asset/")}
        static = {i for i, name in enumerate(names) if name.startswith("arena/")}
        if len(door) != 5 or "arena/table_collision" not in names:
            raise ValueError("model geom ownership does not match this scene")
        return dict(
            scene,
            robot_geom_ids=set(range(len(names))) - door - static,
            door_geom_ids=door,
        )

    def score(arrays: dict[str, np.ndarray], names: list[str], scene: dict[str, Any]):
        verdict = judge_fn(arrays, judge_scene(names, scene))
        return {
            "success": verdict.success,
            "conditions": verdict.conditions,
            "values": verdict.values,
        }

    return score, hashes


def make_task(
    asset_xml: Path | None = None,
    judge_dir: Path | None = None,
    *,
    name: str = "airbot-door",
) -> Task:
    resolved = resolve_door_xml(asset_xml)
    judge_dir = Path(judge_dir) if judge_dir is not None else _HERE / "judge"

    def build():
        return _build_model(resolved)

    def initialize(model, robot, properties, seed):
        return _initialize_data(model, robot, seed)

    def expert(model, data, robot, properties, scene, transform_fn=None):
        return _expert(model, data, robot, properties, scene, transform_fn)

    return Task(
        name=name,
        instruction=INSTRUCTION,
        control_dt=CONTROL_DT,
        build=build,
        initialize=initialize,
        expert=expert,
        state=_state,
        pack=_pack,
        facts=_facts,
        initial_arrays=_initial_arrays,
        manifest_extras=_manifest_extras,
        cameras=CAMERAS,
        asset_revisions=asset_revisions(),
    )


def make_scorer(judge_dir: Path | None = None):
    judge_dir = Path(judge_dir) if judge_dir is not None else _HERE / "judge"
    return _make_scorer(judge_dir)


def indices(manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    joints = {j["name"]: j["qpos_address"] for j in manifest["qpos_joints"]}
    arm_q = np.array([joints[f"joint{i}"] for i in range(1, 7)])
    arm_ctrl = np.array(
        [manifest["actuator_names"].index(f"joint{i}") for i in range(1, 7)]
    )
    grip_ctrl = manifest["actuator_names"].index("gripper")
    return arm_q, arm_ctrl, grip_ctrl


def observation(
    door_anchor_pose: np.ndarray,
    door_yaw: float,
    initial_arm_qpos: np.ndarray,
    pull_target_rad: float,
    step: np.ndarray | int,
) -> np.ndarray:
    pose = np.asarray(door_anchor_pose, dtype=float)
    arm_q = np.asarray(initial_arm_qpos, dtype=float).reshape(6)
    static = np.concatenate(
        (pose[:3], [float(door_yaw)], arm_q, [float(pull_target_rad)])
    ).astype(np.float32)
    steps = np.asarray(step, dtype=float)
    result = np.empty(steps.shape + (12,), dtype=np.float32)
    result[..., :11] = static
    result[..., 11] = steps / STEPS
    return result


def observe(
    arrays: dict[str, np.ndarray],
    manifest: dict[str, Any],
    *,
    episode_time: bool = False,
    arm_indices: np.ndarray | None = None,
) -> np.ndarray:
    steps = len(arrays["ctrl"])
    step = np.arange(steps) if episode_time else np.zeros(steps)
    return observation(
        arrays["door_anchor_pose"],
        arrays["door_yaw_rad"],
        arrays["initial_arm_qpos"],
        arrays["pull_target_rad"],
        step,
    )


def actions(
    arrays: dict[str, np.ndarray], manifest: dict[str, Any], *, absolute: bool = False
) -> np.ndarray:
    arm_q, arm_ctrl, grip_ctrl = indices(manifest)
    arm = arrays["ctrl"][:, arm_ctrl]
    if not absolute:
        arm = arm - arrays["qpos"][:-1, arm_q]
    return np.concatenate((arm, arrays["ctrl"][:, grip_ctrl, None]), axis=1).astype(np.float32)


def state_observation(scene: dict[str, Any], step: int) -> np.ndarray:
    return observation(
        scene["door_anchor_pose"],
        scene["door_yaw_rad"],
        scene["initial_arm_qpos"],
        scene["pull_target_rad"],
        step,
    )
