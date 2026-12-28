"""Reference task: AIRBOT Play + G2 picks a SimReady can onto a target zone.

This is an example of the data-flywheel ``Task`` hooks, not a skill. It
composes ``airbot-play-g2`` (robot model/adapter) and ``asset-intake``
(physics gate) with a user-authored frozen judge under ``judge/``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
_SKILLS = _HERE.parents[3]
for _relative in (
    "airbot-play-g2/scripts",
    "data-flywheel/scripts",
    "asset-intake/scripts",
    "diversity/scripts",
):
    _path = str(_SKILLS / _relative)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import adatempo  # noqa: E402
import mimicgen  # noqa: E402
from airbot_robot import Robot, robot_spec  # noqa: E402
from airbot_mjcf import MANIFEST as AIRBOT_MANIFEST  # noqa: E402
from diversity import DIVERSITY_KEY  # noqa: E402
from frozen_judge import load_frozen_judge  # noqa: E402
from physics_gate import check as physics_gate  # noqa: E402
from task import ExpertStep, Task  # noqa: E402

TABLE_Z = 0.0
CAN_XY = ([0.25, 0.33], [0.04, 0.10])
TARGET_XY = ([0.27, 0.35], [-0.13, -0.07])
TARGET_RADIUS = 0.075
CONTROL_DT = 0.02
STEPS = 740
CAN_MASS_RANGE = (0.035, 0.043)
# Default judge geometry for the reference can (the frozen judge takes the
# geometry through scene, so other assets pass their own values).
JUDGE_CAN_RADIUS_M = 0.02995
JUDGE_CAN_HEIGHT_M = 0.122
FAILURE_TYPES = ("outside_target", "never_close", "never_release")
INSTRUCTION = "pick up the can and place it upright on the green target"
CAMERAS = ("scene_cam", "wrist_cam")
# GraspGenX-schedule constants (probe-gated: fixed orientation until settle).
GRASPGENX_LIFT_HEIGHT_M = 0.10
GRASPGENX_PLACE_Z_OFFSET_M = 0.002
# Fixed third-person camera: front-left-above, looking at [0.20, 0.0, 0.08].
SCENE_CAM_POS = (0.05, -0.80, 0.65)
SCENE_CAM_XYAXES = (0.9829, -0.1843, 0.0, 0.1057, 0.5638, 0.8191)
SCENE_CAM_FOVY = 50.0


def smooth(x: float) -> float:
    x = np.clip(x, 0, 1)
    return float(x ** 3 * (10 + x * (-15 + 6 * x)))


def plan(initial_tcp, can_xy, target_xy, can_height, table_z, open_ctrl, close_ctrl):
    grasp_z = table_z + can_height * 0.65
    high_z = grasp_z + 0.10
    above = np.r_[can_xy, high_z]
    grasp = np.r_[can_xy, grasp_z]
    transfer = np.r_[target_xy, high_z]
    place = np.r_[target_xy, grasp_z + 0.002]
    return [
        ("approach", 2.0, initial_tcp, above, open_ctrl, open_ctrl),
        ("descend", 1.8, above, grasp, open_ctrl, open_ctrl),
        ("close", 1.2, grasp, grasp, open_ctrl, close_ctrl),
        ("lift", 1.8, grasp, above, close_ctrl, close_ctrl),
        ("transfer", 2.4, above, transfer, close_ctrl, close_ctrl),
        ("lower", 1.8, transfer, place, close_ctrl, close_ctrl),
        ("release", 1.0, place, place, close_ctrl, open_ctrl),
        ("retreat", 1.8, place, transfer, open_ctrl, open_ctrl),
        ("settle", 1.0, transfer, transfer, open_ctrl, open_ctrl),
    ]


def _phase_steps(schedule):
    for phase, (name, duration, start, end, g0, g1) in enumerate(schedule):
        count = round(duration / CONTROL_DT)
        for i in range(count):
            blend = smooth((i + 1) / count)
            yield phase, name, start + (end - start) * blend, g0 + (g1 - g0) * blend, blend


def commands(schedule):
    for phase, name, target, grip, _blend in _phase_steps(schedule):
        yield phase, name, target, grip


def graspgenx_schedule(schedule, variant, can_xy, target_xy):
    """Rebuild the nine-phase schedule around a GraspGenX TCP grasp pose.

    Phase durations and gripper commands come from the nominal ``schedule``
    (``plan()``); only positions change: pre-grasp is ``tcp - offset *
    approach``, lift is vertical +0.10 m, transfer sits 0.10 m above the place
    point, and place carries the TCP-to-can XY eccentricity with
    ``z = tcp_z + 0.002``.
    """
    pose = np.asarray(variant["tcp_pose"], dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"graspgenx variant tcp_pose must be 4x4, got {pose.shape}")
    approach = np.asarray(variant.get("approach", pose[:3, 2]), dtype=np.float64)
    if approach.shape != (3,):
        raise ValueError(f"graspgenx variant approach must be 3-vector, got {approach.shape}")
    norm = float(np.linalg.norm(approach))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("graspgenx variant approach must be a finite non-zero vector")
    approach = approach / norm
    offset = float(variant.get("pregrasp_offset_m", 0.10))
    tcp = pose[:3, 3].copy()
    pregrasp = tcp - offset * approach
    can = np.asarray(can_xy, dtype=np.float64)
    target = np.asarray(target_xy, dtype=np.float64)
    place = np.array(
        [
            target[0] + (tcp[0] - can[0]),
            target[1] + (tcp[1] - can[1]),
            tcp[2] + GRASPGENX_PLACE_Z_OFFSET_M,
        ]
    )
    lift = tcp + np.array([0.0, 0.0, GRASPGENX_LIFT_HEIGHT_M])
    transfer = place + np.array([0.0, 0.0, GRASPGENX_LIFT_HEIGHT_M])
    endpoints = {
        "approach": (np.array(schedule[0][2], dtype=np.float64), pregrasp),
        "descend": (pregrasp, tcp),
        "close": (tcp, tcp),
        "lift": (tcp, lift),
        "transfer": (lift, transfer),
        "lower": (transfer, place),
        "release": (place, place),
        "retreat": (place, transfer),
        "settle": (transfer, transfer),
    }
    if tuple(item[0] for item in schedule) != tuple(endpoints):
        raise ValueError(
            f"graspgenx_schedule expects nominal phases {tuple(endpoints)}, "
            f"got {tuple(item[0] for item in schedule)}"
        )
    rebuilt = []
    for name, duration, _start, _end, g0, g1 in schedule:
        start, end = endpoints[name]
        rebuilt.append((name, duration, start, end, g0, g1))
    return rebuilt


def transform(schedule, failure_type):
    """Deterministic expert perturbances used to generate failed demonstrations."""
    if failure_type not in FAILURE_TYPES:
        raise ValueError(failure_type)
    changed = []
    place = schedule[5][3].copy()
    for name, duration, start, end, g0, g1 in schedule:
        start, end = start.copy(), end.copy()
        if failure_type == "outside_target":
            if name in ("lower", "release", "retreat", "settle"):
                start[1] -= 0.10
            if name in ("transfer", "lower", "release", "retreat", "settle"):
                end[1] -= 0.10
        elif failure_type == "never_close":
            g0 = g1 = schedule[0][4]
        elif failure_type == "never_release" and name in ("release", "retreat", "settle"):
            start = end = place.copy()
            g0 = g1 = schedule[4][4]
        changed.append((name, duration, start, end, g0, g1))
    return changed


def state(model, data, robot):
    can = model.body("asset/can").id
    can_geoms = {model.geom("asset/can_collision").id}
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
        if pair & can_geoms:
            for side, pads in enumerate(robot.pads):
                if pair & set(pads):
                    counts[side] += 1
                    forces[side] += abs(force[0])
    tcp_quat = np.zeros(4)
    mujoco.mju_mat2Quat(tcp_quat, data.site_xmat[robot.tcp])
    return {
        "time_s": data.time,
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "can_pose": np.r_[data.xpos[can], data.xquat[can]],
        "can_velocity": data.cvel[can].copy(),
        "tcp_pose": np.r_[data.site_xpos[robot.tcp], tcp_quat],
        "gripper_opening_m": robot.opening(data),
        "finger_contact_count": counts,
        "finger_normal_force_n": forces,
        "ncon": int(data.ncon),
        "pairs": all_pairs,
        "distances": distances,
        "forces": contact_forces,
        "positions": positions,
    }


def pack(states):
    dense = {
        key: np.asarray([record[key] for record in states])
        for key in states[0]
        if key not in ("pairs", "distances", "forces", "positions")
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


def facts(arrays, scene):
    can = arrays["can_pose"][:, :3]
    tail = round(1.0 / CONTROL_DT)
    lift_end = np.flatnonzero(arrays["phase_name"] == "lift")[-1] + 1
    transfer_end = np.flatnonzero(arrays["phase_name"] == "transfer")[-1] + 1
    counts = arrays["finger_contact_count"]
    lift_states = np.flatnonzero(arrays["phase_name"] == "lift") + 1
    transfer_states = np.flatnonzero(arrays["phase_name"] == "transfer") + 1
    target_xy = np.asarray(scene["target_xy_m"])
    return {
        "lift_finger_contact_count_mean": counts[lift_states].mean(0).tolist(),
        "lift_both_fingers_contact_fraction": float(np.all(counts[lift_states] > 0, axis=1).mean()),
        "transfer_both_fingers_contact_fraction": float(np.all(counts[transfer_states] > 0, axis=1).mean()),
        "final_can_center_z_m": float(can[-1, 2]),
        "final_can_center_height_above_table_m": float(can[-1, 2] - scene["table_z_m"]),
        "final_can_target_xy_distance_m": float(np.linalg.norm(can[-1, :2] - target_xy)),
        "final_can_position_m": can[-1].tolist(),
        "final_can_quaternion_wxyz": arrays["can_pose"][-1, 3:].tolist(),
        "final_can_velocity": arrays["can_velocity"][-1].tolist(),
        "max_can_center_z_m": float(can[:, 2].max()),
        "lift_end_can_center_z_m": float(can[lift_end, 2]),
        "transfer_end_can_target_xy_distance_m": float(np.linalg.norm(can[transfer_end, :2] - target_xy)),
        "last_1s_finger_contact_count_mean": counts[-tail:].mean(0).tolist(),
        "last_1s_both_fingers_contact_fraction": float(np.all(counts[-tail:] > 0, axis=1).mean()),
        "last_1s_finger_normal_force_mean_n": arrays["finger_normal_force_n"][-tail:].mean(0).tolist(),
        "final_gripper_opening_m": float(arrays["gripper_opening_m"][-1]),
        "final_ncon": int(arrays["ncon"][-1]),
    }


def airbot_revision() -> str:
    """AIRBOT asset revision as resolved by ``airbot_mjcf.resolve_airbot_xml``."""
    return os.environ.get("FOUNDRY_ASSET_REVISION") or json.loads(AIRBOT_MANIFEST.read_text())["revision"]


def asset_revisions(properties_revision: str) -> dict[str, str]:
    return {"airbot_play_g2": airbot_revision(), "simready_can": properties_revision}


def _validate_judge_dimensions(
    judge_radius_m: float | None, judge_height_m: float | None
) -> None:
    for name, value in (("judge_radius_m", judge_radius_m), ("judge_height_m", judge_height_m)):
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be a positive number, got {value!r}")
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be a positive number, got {value!r}")


def make_task(
    asset_dir: Path,
    judge_dir: Path | None = None,
    *,
    name: str = "airbot-can",
    mass_range: tuple[float, float] | None = CAN_MASS_RANGE,
    instruction: str = INSTRUCTION,
    judge_radius_m: float | None = None,
    judge_height_m: float | None = None,
) -> Task:
    """Build the AIRBOT pick-and-place task hooks.

    ``asset_dir`` is a SimReady asset MJCF folder produced by asset-intake
    (``model.xml``/``can.xml`` and ``properties.json``).  Defaults reproduce
    the reference can task; generic assets pass ``mass_range=None``, their own
    ``instruction`` and the judge geometry (``judge_radius_m``,
    ``judge_height_m``).
    """
    asset_dir = Path(asset_dir)
    judge_dir = Path(judge_dir) if judge_dir is not None else _HERE / "judge"
    _validate_judge_dimensions(judge_radius_m, judge_height_m)

    def build():
        spec = robot_spec()
        spec.option.timestep = 0.002
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        gate_model = spec.compile()
        gate_robot = Robot(gate_model)
        gate_data = mujoco.MjData(gate_model)
        gate_robot.initialize(gate_data)
        properties = json.loads((asset_dir / "properties.json").read_text())
        gate = physics_gate(properties, gate_robot.opening(gate_data), mass_range=mass_range)
        if not gate["admitted"]:
            raise ValueError(f"asset failed the physics gate: {gate}")
        spec.worldbody.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.3, 0, TABLE_Z - 0.02],
            size=[0.3, 0.4, 0.02],
            rgba=[0.68, 0.64, 0.57, 1],
            friction=[0.7, 0.005, 0.0001],
        )
        spec.worldbody.add_light(name="d1_light", pos=[0.5, 0, 1.8], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
        spec.worldbody.add_camera(
            name="scene_cam",
            pos=list(SCENE_CAM_POS),
            xyaxes=list(SCENE_CAM_XYAXES),
            fovy=SCENE_CAM_FOVY,
        )
        target = spec.worldbody.add_body(name="target", mocap=True)
        target.add_geom(
            name="target_zone",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[TARGET_RADIUS, 0.0005, 0],
            rgba=[0.15, 0.55, 0.35, 0.65],
            contype=0,
            conaffinity=0,
        )
        can_xml = asset_dir / "can.xml"
        if not can_xml.is_file():
            can_xml = asset_dir / "model.xml"
        can_spec = mujoco.MjSpec.from_file(str(can_xml))
        spec.attach(can_spec, prefix="asset/", frame=spec.worldbody.add_frame())
        model = spec.compile()
        return model, Robot(model), dict(properties, model_xml=spec.to_xml())

    def initialize(model, robot, properties, seed):
        data = mujoco.MjData(model)
        robot.initialize(data)
        rng = np.random.default_rng(seed)
        xy = np.array([rng.uniform(*bounds) for bounds in CAN_XY])
        yaw = rng.uniform(-np.pi, np.pi)
        target_xy = np.array([rng.uniform(*bounds) for bounds in TARGET_XY])
        adr = model.jnt_qposadr[model.joint("asset/can_free").id]
        data.qpos[adr : adr + 7] = [
            *xy,
            TABLE_Z + properties["bbox_size_m"][2] / 2 + 0.001,
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2),
        ]
        data.mocap_pos[0] = [*target_xy, TABLE_Z + 0.0005]
        mujoco.mj_forward(model, data)
        return data, {
            "can_xy_m": xy.tolist(),
            "can_yaw_rad": float(yaw),
            "target_xy_m": target_xy.tolist(),
            "target_radius_m": TARGET_RADIUS,
            "table_z_m": TABLE_Z,
        }

    def expert(model, data, robot, properties, scene, transform_fn=None):
        schedule = plan(
            data.site_xpos[robot.tcp].copy(),
            scene["can_xy_m"],
            scene["target_xy_m"],
            properties["bbox_size_m"][2],
            scene["table_z_m"],
            robot.open_ctrl,
            robot.close_ctrl,
        )
        grasp_rotation = None
        if transform_fn is not None:
            schedule = transform_fn(schedule)
        else:
            diversity = scene.get(DIVERSITY_KEY)
            if diversity:
                grasp_variant = diversity.get("graspgenx")
                if grasp_variant is not None:
                    schedule = graspgenx_schedule(
                        schedule,
                        grasp_variant,
                        scene["can_xy_m"],
                        scene["target_xy_m"],
                    )
                    pose = np.asarray(grasp_variant["tcp_pose"], dtype=np.float64)
                    if pose.shape != (4, 4):
                        raise ValueError(
                            f"graspgenx variant tcp_pose must be 4x4, got {pose.shape}"
                        )
                    grasp_rotation = pose[:3, :3].copy()
                if diversity.get("mimicgen") is not None:
                    schedule = mimicgen.transform(
                        schedule, diversity["mimicgen"], control_dt=CONTROL_DT
                    )
                if diversity.get("adatempo") is not None:
                    schedule = adatempo.retime(
                        schedule, diversity["adatempo"], control_dt=CONTROL_DT
                    )
        previous_q = data.qpos.copy()
        if grasp_rotation is None:
            for _, step_name, target, grip in commands(schedule):
                q, residual = robot.ik(target, robot.rotation, previous_q)
                previous_q[robot.q] = q
                ctrl = np.zeros(model.nu)
                ctrl[robot.arm_ctrl] = q
                ctrl[robot.grip_ctrl] = grip
                yield ExpertStep(
                    name=step_name,
                    ctrl=ctrl,
                    extra={"tcp_target_m": target, "ik_residual": residual},
                )
            return
        # Only the graspgenx path needs the client-backed rotation helper; a
        # baseline import stays free of the graspgenx-grasp client deps.
        from graspgenx import slerp_rotation

        for _, step_name, target, grip, blend in _phase_steps(schedule):
            if step_name == "approach":
                rotation = slerp_rotation(robot.rotation, grasp_rotation, blend)
            else:
                rotation = grasp_rotation
            q, residual = robot.ik(target, rotation, previous_q)
            previous_q[robot.q] = q
            ctrl = np.zeros(model.nu)
            ctrl[robot.arm_ctrl] = q
            ctrl[robot.grip_ctrl] = grip
            yield ExpertStep(
                name=step_name,
                ctrl=ctrl,
                extra={"tcp_target_m": target, "ik_residual": residual},
            )

    def initial_arrays(data, scene):
        return {
            "target_xy_m": np.asarray(scene["target_xy_m"]),
            "initial_mocap_pos": data.mocap_pos.copy(),
            "initial_mocap_quat": data.mocap_quat.copy(),
        }

    def manifest_extras(model, robot):
        return {
            "finger_contact_geometry_ids": robot.pads,
            "finger_contact_body_names": [
                model.body(model.geom_bodyid[pads[0]]).name for pads in robot.pads
            ],
        }

    def make_scorer():
        return load_frozen_judge(judge_dir)

    revision = json.loads((asset_dir / "properties.json").read_text())["revision"]
    return Task(
        name=name,
        instruction=instruction,
        control_dt=CONTROL_DT,
        build=build,
        initialize=initialize,
        expert=expert,
        state=state,
        pack=pack,
        facts=facts,
        initial_arrays=initial_arrays,
        manifest_extras=manifest_extras,
        cameras=CAMERAS,
        asset_revisions=asset_revisions(revision),
    )


def make_scorer(
    judge_dir: Path | None = None,
    *,
    judge_radius_m: float | None = None,
    judge_height_m: float | None = None,
):
    """Return ``(score, frozen_hashes)`` loading the user-authored frozen judge."""
    judge_dir = Path(judge_dir) if judge_dir is not None else _HERE / "judge"
    _validate_judge_dimensions(judge_radius_m, judge_height_m)
    can_radius_m = JUDGE_CAN_RADIUS_M if judge_radius_m is None else float(judge_radius_m)
    can_height_m = JUDGE_CAN_HEIGHT_M if judge_height_m is None else float(judge_height_m)
    judge_fn, hashes = load_frozen_judge(judge_dir)

    def judge_scene(names, scene):
        cans = {i for i, name_ in enumerate(names) if name_.startswith("asset/can_")}
        static = {i for i, name_ in enumerate(names) if name_ in ("table", "target_zone")}
        if len(cans) != 2 or len(static) != 2:
            raise ValueError("model geom ownership does not match this scene")
        return dict(
            scene,
            can_radius_m=can_radius_m,
            can_height_m=can_height_m,
            robot_geom_ids=set(range(len(names))) - cans - static,
            can_geom_ids=cans,
        )

    def score(arrays, names, scene):
        verdict = judge_fn(arrays, judge_scene(names, scene))
        return {
            "success": verdict.success,
            "conditions": verdict.conditions,
            "values": verdict.values,
        }

    return score, hashes


def indices(manifest):
    joints = {j["name"]: j["qpos_address"] for j in manifest["qpos_joints"]}
    arm_q = np.array([joints[f"joint{i}"] for i in range(1, 7)])
    arm_ctrl = np.array([manifest["actuator_names"].index(f"joint{i}") for i in range(1, 7)])
    grip_ctrl = manifest["actuator_names"].index("gripper")
    return arm_q, arm_ctrl, grip_ctrl


def observation(qpos, opening, can_pose, target, arm_q, step=None):
    pose = np.array(can_pose, copy=True)
    pose[..., 3:] *= np.where(pose[..., 3:4] < 0, -1, 1)
    parts = [
        np.asarray(qpos)[..., arm_q],
        np.asarray(opening)[..., None],
        pose,
        np.broadcast_to(target, pose.shape[:-1] + (2,)),
    ]
    if step is not None:
        parts.append(np.broadcast_to(np.asarray(step) / STEPS, pose.shape[:-1])[..., None])
    return np.concatenate(parts, axis=-1).astype(np.float32)


def observe(arrays, manifest, *, episode_time=False, arm_indices=None):
    arm_q = arm_indices if arm_indices is not None else indices(manifest)[0]
    steps = len(arrays["ctrl"])
    return observation(
        arrays["qpos"][:-1],
        arrays["gripper_opening_m"][:-1],
        arrays["can_pose"][:-1],
        arrays["target_xy_m"],
        arm_q,
        step=np.arange(steps) if episode_time else None,
    )


def actions(arrays, manifest, *, absolute=False):
    arm_q, arm_ctrl, grip_ctrl = indices(manifest)
    arm = arrays["ctrl"][:, arm_ctrl]
    if not absolute:
        arm = arm - arrays["qpos"][:-1, arm_q]
    return np.concatenate((arm, arrays["ctrl"][:, grip_ctrl, None]), axis=1).astype(np.float32)
