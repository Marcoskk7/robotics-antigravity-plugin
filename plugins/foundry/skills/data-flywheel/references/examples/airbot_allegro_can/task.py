"""Example task: AIRBOT Play + Wonik Allegro v3 right hand picks the SimReady can.

A trimmed data-flywheel example: it only provides the ``Task`` hooks (no
closed-loop runner). It composes the AIRBOT Play arm from ``airbot-play-g2``
with the unmodified Menagerie ``wonik_allegro/right_hand.xml`` vendored under
``assets/wonik_allegro`` (G2 gripper removed at load time via MjSpec; nothing
on disk is modified), and reuses the frozen ``airbot_can`` judge read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
_SKILLS = _HERE.parents[3]
_REPO = _SKILLS.parents[2]
for _relative in ("airbot-play-g2/scripts", "data-flywheel/scripts"):
    _path = str(_SKILLS / _relative)
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from airbot_mjcf import MANIFEST as AIRBOT_MANIFEST, resolve_airbot_xml  # noqa: E402
from frozen_judge import load_frozen_judge  # noqa: E402
from task import ExpertStep, Task  # noqa: E402

SIM_DT = 0.002
CONTROL_DT = 0.02
TABLE_Z = 0.0
CAN_XY = ([0.25, 0.33], [0.04, 0.10])
TARGET_XY = ([0.27, 0.35], [-0.13, -0.07])
TARGET_RADIUS = 0.075
INSTRUCTION = "pick up the can and place it upright on the green target"
CAMERAS = ("scene_cam", "wrist_cam")
# Same fixed third-person camera as airbot_can.
SCENE_CAM_POS = (0.05, -0.80, 0.65)
SCENE_CAM_XYAXES = (0.9829, -0.1843, 0.0, 0.1057, 0.5638, 0.8191)
SCENE_CAM_FOVY = 50.0
CAN_RADIUS_JUDGE = 0.02995
CAN_HEIGHT_JUDGE = 0.122

# Allegro mount relative to eef_connect_base_link (the G2 flange): hand origin
# 0.095 m along eef x, so the back of the palm sits on the flange.
HAND_MOUNT_POS = (0.095, 0.0, 0.0)
# Grasp site = can center when held, in eef frame: (0, 0.012, 0.043) in hand frame.
GRASP_SITE_IN_EEF = (0.095, 0.012, 0.043)
# Handshake grasp orientation in world: fingers point -Y, index up (+Z), palm +X.
R_HANDSHAKE = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

HAND_JOINTS = [
    "/ffj0", "/ffj1", "/ffj2", "/ffj3", "/mfj0", "/mfj1", "/mfj2", "/mfj3",
    "/rfj0", "/rfj1", "/rfj2", "/rfj3", "/thj0", "/thj1", "/thj2", "/thj3",
]
HAND_ACTUATORS = [
    "/ffa0", "/ffa1", "/ffa2", "/ffa3", "/mfa0", "/mfa1", "/mfa2", "/mfa3",
    "/rfa0", "/rfa1", "/rfa2", "/rfa3", "/tha0", "/tha1", "/tha2", "/tha3",
]


def hand_pose(flex, thumb) -> np.ndarray:
    j1, j2, j3 = flex
    return np.array([0, j1, j2, j3] * 3 + list(thumb), dtype=float)


OPEN_POSE = hand_pose((0.45, 0.35, 0.2), (0.6, 0.2, 0.2, 0.2))
CLOSE_POSE = hand_pose((1.2, 1.15, 1.0), (1.2, 0.3, 0.4, 0.3))
HOME_POS = np.array([0.25, 0.07, 0.32])
LIFT_HEIGHT = 0.10
PREGRASP_BACK = 0.03  # hand backed off along -palm normal (world -X) before insert


def resolve_allegro_xml() -> Path:
    """Return the vendored right-hand MJCF after checking provenance hashes."""
    root = _REPO / "assets" / "wonik_allegro"
    manifest = json.loads((root / "provenance.json").read_text())
    for relative, expected in manifest["files"].items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Allegro asset file missing or hash mismatch: {path}")
    return root / manifest["model"]


class Robot:
    """AIRBOT Play six-axis arm with the Allegro v3 right hand (no G2)."""

    def __init__(self, model):
        self.model = model
        self.scratch = mujoco.MjData(model)
        joints = [model.joint(f"joint{i}").id for i in range(1, 7)]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.arm_ctrl = np.array([model.actuator(f"joint{i}").id for i in range(1, 7)])
        self.hand_ctrl = np.array([model.actuator(name).id for name in HAND_ACTUATORS])
        self.hand_q = np.array([model.jnt_qposadr[model.joint(name).id] for name in HAND_JOINTS])
        self.tcp = model.site("grasp").id
        self.rotation = R_HANDSHAKE
        self.limits = np.column_stack(
            [model.jnt_range[joints, 0] + 0.01, model.jnt_range[joints, 1] - 0.01]
        )
        self.open_ctrl = OPEN_POSE
        self.close_ctrl = CLOSE_POSE
        self.can_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("asset/can_")}
        self.robot_geoms = set(range(model.ngeom)) - self.can_geoms - {
            model.geom("table").id, model.geom("target_zone").id,
        }
        self.home_q, _ = self.ik(HOME_POS, self.rotation, np.zeros(6), iters=300)

    def initialize(self, data):
        data.qpos[self.q] = self.home_q
        data.qpos[self.hand_q] = self.open_ctrl
        data.ctrl[self.arm_ctrl] = self.home_q
        data.ctrl[self.hand_ctrl] = self.open_ctrl
        mujoco.mj_forward(self.model, data)

    def ik(self, position, rotation, start, iters=100):
        d = self.scratch
        d.qpos[self.q] = start
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, np.asarray(rotation, dtype=float).ravel())
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            current_quat, local_error = np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(current_quat, d.site_xmat[self.tcp])
            mujoco.mju_subQuat(local_error, target_quat, current_quat)
            orient = d.site_xmat[self.tcp].reshape(3, 3) @ local_error
            residual = np.r_[position - d.site_xpos[self.tcp], orient]
            if np.linalg.norm(residual) < 1e-5:
                break
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp)
            jac = np.vstack((jacp[:, self.v], jacr[:, self.v]))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-4, residual)
            d.qpos[self.q] = np.clip(
                d.qpos[self.q] + np.clip(delta, -0.12, 0.12), self.limits[:, 0], self.limits[:, 1]
            )
        return d.qpos[self.q].copy(), float(np.linalg.norm(residual))


def smooth(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (10 + x * (-15 + 6 * x))


def build_scene(arm_xml: Path, hand_xml: Path, can_dir: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(arm_xml))
    spec.option.timestep = SIM_DT
    spec.delete(spec.actuator("gripper"))
    spec.delete(spec.equalities[0])
    spec.delete(spec.excludes[0])
    spec.delete(spec.body("g2_base_link"))
    eef = spec.body("eef_connect_base_link")
    eef.add_site(name="grasp", pos=list(GRASP_SITE_IN_EEF), size=[0.004] * 3, rgba=[1, 0, 0, 1])
    spec.attach(mujoco.MjSpec.from_file(str(hand_xml)), frame=eef.add_frame(pos=list(HAND_MOUNT_POS)))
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
    can_xml = can_dir / "can.xml"
    if not can_xml.is_file():
        can_xml = can_dir / "model.xml"
    spec.attach(mujoco.MjSpec.from_file(str(can_xml)), prefix="asset/", frame=spec.worldbody.add_frame())
    return spec


def plan(can_xy, target_xy, can_height):
    can_z = TABLE_Z + can_height / 2 + 0.001
    back = np.array([-PREGRASP_BACK, 0.0, 0.0])
    aboved = np.array([*can_xy, can_z + LIFT_HEIGHT]) + back
    pre = np.array([*can_xy, can_z]) + back
    grasp = np.array([*can_xy, can_z])
    lift = np.array([*can_xy, can_z + LIFT_HEIGHT])
    over = np.array([*target_xy, can_z + LIFT_HEIGHT])
    place = np.array([*target_xy, can_z + 0.002])
    away = np.array([*target_xy, can_z + 0.002 + LIFT_HEIGHT])
    return [
        ("approach", 2.0, HOME_POS.copy(), aboved, OPEN_POSE, OPEN_POSE),
        ("descend", 1.2, aboved, pre, OPEN_POSE, OPEN_POSE),
        ("insert", 1.2, pre, grasp, OPEN_POSE, OPEN_POSE),
        ("close", 1.2, grasp, grasp, OPEN_POSE, CLOSE_POSE),
        ("close_hold", 0.3, grasp, grasp, CLOSE_POSE, CLOSE_POSE),
        ("lift", 1.8, grasp, lift, CLOSE_POSE, CLOSE_POSE),
        ("lift_hold", 0.3, lift, lift, CLOSE_POSE, CLOSE_POSE),
        ("transfer", 2.4, lift, over, CLOSE_POSE, CLOSE_POSE),
        ("lower", 1.8, over, place, CLOSE_POSE, CLOSE_POSE),
        ("release", 1.0, place, place, CLOSE_POSE, OPEN_POSE),
        ("release_hold", 0.5, place, place, OPEN_POSE, OPEN_POSE),
        ("retreat", 1.8, place, away, OPEN_POSE, OPEN_POSE),
        ("settle", 1.0, away, away, OPEN_POSE, OPEN_POSE),
    ]


def state(model, data, robot):
    pairs, distances, forces, positions = [], [], [], []
    hand_count, hand_force = 0, 0.0
    force6 = np.zeros(6)
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        mujoco.mj_contactForce(model, data, contact_id, force6)
        pair = {int(contact.geom1), int(contact.geom2)}
        pairs.append([int(contact.geom1), int(contact.geom2)])
        distances.append(float(contact.dist))
        forces.append(force6.copy())
        positions.append(contact.pos.copy())
        if (pair & robot.can_geoms) and (pair & robot.robot_geoms):
            hand_count += 1
            hand_force += abs(float(force6[0]))
    tcp_quat = np.zeros(4)
    mujoco.mju_mat2Quat(tcp_quat, data.site_xmat[robot.tcp])
    return {
        "time_s": data.time,
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "can_pose": np.r_[data.xpos[model.body("asset/can").id], data.xquat[model.body("asset/can").id]],
        "can_velocity": data.cvel[model.body("asset/can").id].copy(),
        "tcp_pose": np.r_[data.site_xpos[robot.tcp], tcp_quat],
        "hand_contact_count": hand_count,
        "hand_normal_force_n": hand_force,
        "ncon": int(data.ncon),
        "pairs": pairs,
        "distances": distances,
        "forces": forces,
        "positions": positions,
    }


def pack(states):
    dense = {
        key: np.asarray([record[key] for record in states])
        for key in (
            "time_s", "qpos", "qvel", "can_pose", "can_velocity", "tcp_pose",
            "hand_contact_count", "hand_normal_force_n", "ncon",
        )
    }
    dense["contact_offsets"] = np.r_[0, np.cumsum([len(s["pairs"]) for s in states])].astype(np.int64)
    for key, width in (("pairs", 2), ("forces", 6), ("positions", 3)):
        dtype = int if key == "pairs" else float
        dense["contact_" + key] = np.asarray(
            [v for s in states for v in s[key]], dtype=dtype
        ).reshape(-1, width)
    dense["contact_distances_m"] = np.asarray([v for s in states for v in s["distances"]])
    return dense


def facts(arrays, scene):
    can = arrays["can_pose"][:, :3]
    target_xy = np.asarray(scene["target_xy_m"])
    lift_states = np.flatnonzero(arrays["phase_name"] == "lift") + 1
    counts = arrays["hand_contact_count"]
    return {
        "lift_hand_contact_count_mean": float(counts[lift_states].mean()),
        "lift_hand_contact_fraction": float((counts[lift_states] > 0).mean()),
        "final_can_center_height_above_table_m": float(can[-1, 2] - scene["table_z_m"]),
        "final_can_target_xy_distance_m": float(np.linalg.norm(can[-1, :2] - target_xy)),
        "final_can_position_m": can[-1].tolist(),
        "max_can_center_z_m": float(can[:, 2].max()),
        "last_1s_hand_contact_count_mean": float(counts[-round(1.0 / CONTROL_DT):].mean()),
    }


def asset_revisions(can_revision: str) -> dict[str, str]:
    """Pinned sources checked before every replay (AIRBOT, vendored Allegro, can)."""
    airbot = os.environ.get("FOUNDRY_ASSET_REVISION") or json.loads(AIRBOT_MANIFEST.read_text())["revision"]
    allegro = json.loads((_REPO / "assets" / "wonik_allegro" / "provenance.json").read_text())["commit"]
    return {"airbot_play_g2": airbot, "wonik_allegro": allegro, "simready_can": can_revision}


def make_task(
    can_dir: Path,
    *,
    name: str = "airbot-allegro-can",
) -> Task:
    """Build the AIRBOT Play + Allegro v3 can task hooks.

    ``can_dir`` is the SimReady can MJCF folder produced by ``asset-intake``
    (``model.xml``/``can.xml`` and ``properties.json``); scoring is separate
    via ``make_scorer()``.
    """
    can_dir = Path(can_dir)

    def build():
        spec = build_scene(resolve_airbot_xml("single"), resolve_allegro_xml(), can_dir)
        model = spec.compile()
        properties = json.loads((can_dir / "properties.json").read_text())
        return model, Robot(model), dict(properties, model_xml=spec.to_xml())

    def initialize(model, robot, properties, seed):
        data = mujoco.MjData(model)
        rng = np.random.default_rng(seed)
        xy = np.array([rng.uniform(*bounds) for bounds in CAN_XY])
        yaw = rng.uniform(-np.pi, np.pi)
        target_xy = np.array([rng.uniform(*bounds) for bounds in TARGET_XY])
        can_height = properties["bbox_size_m"][2]
        adr = model.jnt_qposadr[model.joint("asset/can_free").id]
        data.qpos[adr : adr + 7] = [
            *xy,
            TABLE_Z + can_height / 2 + 0.001,
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2),
        ]
        data.mocap_pos[0] = [*target_xy, TABLE_Z + 0.0005]
        robot.initialize(data)
        return data, {
            "can_xy_m": xy.tolist(),
            "can_yaw_rad": float(yaw),
            "target_xy_m": target_xy.tolist(),
            "target_radius_m": TARGET_RADIUS,
            "table_z_m": TABLE_Z,
            "can_height_m": float(can_height),
        }

    def expert(model, data, robot, properties, scene):
        q_arm = data.qpos[robot.q].copy()
        for phase, duration, start, end, h0, h1 in plan(
            scene["can_xy_m"], scene["target_xy_m"], scene["can_height_m"]
        ):
            count = round(duration / CONTROL_DT)
            for i in range(count):
                blend = smooth((i + 1) / count)
                target = start + (end - start) * blend
                q_arm, residual = robot.ik(target, robot.rotation, q_arm)
                ctrl = np.zeros(model.nu)
                ctrl[robot.arm_ctrl] = q_arm
                ctrl[robot.hand_ctrl] = h0 + (h1 - h0) * blend
                yield ExpertStep(
                    name=phase,
                    ctrl=ctrl,
                    extra={"tcp_target_m": target, "ik_residual": residual},
                )

    def initial_arrays(data, scene):
        return {
            "target_xy_m": np.asarray(scene["target_xy_m"]),
            "initial_mocap_pos": data.mocap_pos.copy(),
            "initial_mocap_quat": data.mocap_quat.copy(),
        }

    revision = json.loads((can_dir / "properties.json").read_text())["revision"]
    return Task(
        name=name,
        instruction=INSTRUCTION,
        control_dt=CONTROL_DT,
        build=build,
        initialize=initialize,
        expert=expert,
        state=state,
        pack=pack,
        facts=facts,
        initial_arrays=initial_arrays,
        cameras=CAMERAS,
        asset_revisions=asset_revisions(revision),
    )


def _resolve_judge_dir(judge_dir: Path | None) -> Path:
    if judge_dir is not None:
        return Path(judge_dir)
    return _HERE.parent / "airbot_can" / "judge"


def make_scorer(judge_dir: Path | None = None):
    """Return ``(score, frozen_hashes)`` loading the frozen airbot_can judge."""
    judge_dir = _resolve_judge_dir(judge_dir)
    judge_fn, hashes = load_frozen_judge(judge_dir)

    def judge_scene(names, scene):
        cans = {i for i, name_ in enumerate(names) if name_.startswith("asset/can_")}
        static = {i for i, name_ in enumerate(names) if name_ in ("table", "target_zone")}
        if len(cans) != 2 or len(static) != 2:
            raise ValueError("model geom ownership does not match this scene")
        return dict(
            scene,
            can_radius_m=CAN_RADIUS_JUDGE,
            can_height_m=CAN_HEIGHT_JUDGE,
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
