"""Cube-grasp probe for AIRBOT Play + G2.

Reproduces the S0 expert motion. Its geometric ``held`` flag is only a probe
check for comparing runs, not a task success judge.
"""

import mujoco
import numpy as np

from airbot_mjcf import resolve_airbot_xml

ROBOT_XML = resolve_airbot_xml()
CUBE_HALF = 0.02
CUBE_MASS = 0.05
GRIP_OPEN = 0.07
GRIP_CLOSE = 0.0
LIFT = 0.10
CARRY = 0.20
ARM_JOINTS = 6


def build_model(cube_half=CUBE_HALF, cube_mass=CUBE_MASS):
    """Add only the S0 scene; collisions, TCP, ready pose, tuned contact are in the XML."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    world = spec.worldbody
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                   rgba=[0.6, 0.55, 0.5, 1])
    world.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_camera(name="side", pos=[0.75, -0.75, 0.55], xyaxes=[0.707, 0.707, 0, -0.3, 0.3, 0.9])
    cube = world.add_body(name="cube", pos=[0.3, 0, cube_half])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[cube_half] * 3,
                  mass=cube_mass, rgba=[0.9, 0.3, 0.2, 1],
                  condim=4, friction=[1.0, 0.005, 0.0001])
    return spec.compile()


def target_rotation(yaw: float) -> np.ndarray:
    """TCP frame: z points down (approach), y is the finger opening direction."""
    z = np.array([0.0, 0.0, -1.0])
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def solve_ik(m, d_ik, q_init, pos, rot, iters=300, damping=1e-3):
    site = m.site("tcp").id
    d_ik.qpos[:ARM_JOINTS] = q_init
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    target_quat = np.zeros(4)
    mujoco.mju_mat2Quat(target_quat, rot.flatten())
    for _ in range(iters):
        mujoco.mj_kinematics(m, d_ik)
        mujoco.mj_comPos(m, d_ik)
        err_p = pos - d_ik.site_xpos[site]
        cur_quat = np.zeros(4)
        mujoco.mju_mat2Quat(cur_quat, d_ik.site_xmat[site])
        err_local = np.zeros(3)
        mujoco.mju_subQuat(err_local, target_quat, cur_quat)
        err_r = d_ik.site_xmat[site].reshape(3, 3) @ err_local  # local -> world frame
        err = np.concatenate([err_p, err_r])
        if np.linalg.norm(err_p) < 1e-4 and np.linalg.norm(err_r) < 1e-3:
            break
        mujoco.mj_jacSite(m, d_ik, jacp, jacr, site)
        jac = np.vstack([jacp, jacr])[:, :ARM_JOINTS]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
        q = d_ik.qpos[:ARM_JOINTS] + dq
        lo, hi = m.jnt_range[:ARM_JOINTS, 0], m.jnt_range[:ARM_JOINTS, 1]
        d_ik.qpos[:ARM_JOINTS] = np.clip(q, lo, hi)
    return d_ik.qpos[:ARM_JOINTS].copy(), float(np.linalg.norm(err_p))


class Runner:
    def __init__(self, m, d, speed=1, recorder=None):
        self.m, self.d = m, d
        self.d_ik = mujoco.MjData(m)
        self.speed, self.recorder = speed, recorder
        self.q = np.zeros(ARM_JOINTS)
        self.grip = GRIP_OPEN
        self.max_ik_err = 0.0

    def step(self, n):
        for _ in range(n):
            self.d.ctrl[:ARM_JOINTS] = self.q
            self.d.ctrl[ARM_JOINTS] = self.grip
            mujoco.mj_step(self.m, self.d)
            if self.recorder is not None:
                self.recorder.append(self.d)

    def move(self, pos, rot, duration=1.0):
        site = self.m.site("tcp").id
        start = self.d.site_xpos[site].copy()
        steps = 25
        for k in range(1, steps + 1):
            p = start + (pos - start) * k / steps
            self.q, err = solve_ik(self.m, self.d_ik, self.q, p, rot)
            self.max_ik_err = max(self.max_ik_err, err)
            self.step(int(duration / self.speed / self.m.opt.timestep / steps))
        self.step(150)

    def gripper(self, width, duration=0.6):
        self.grip = width
        self.step(int(duration / self.speed / self.m.opt.timestep))


def run_seed(m, seed, speed=1, recorder=None):
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    cube_half = float(m.geom("cube_geom").size[0])
    cube_xy = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.08, 0.08)])
    cube_yaw = rng.uniform(-np.pi / 4, np.pi / 4)
    qadr = m.jnt_qposadr[m.joint("cube_free").id]
    d.qpos[qadr:qadr + 3] = [*cube_xy, cube_half]
    d.qpos[qadr + 3:qadr + 7] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
    mujoco.mj_forward(m, d)

    if recorder is not None:
        recorder.start(d)
    r = Runner(m, d, speed, recorder)
    r.q = d.qpos[:ARM_JOINTS].copy()
    rot = target_rotation(cube_yaw)
    grasp = np.array([*cube_xy, cube_half])
    above = grasp + [0, 0, LIFT]

    r.move(above, rot, 1.5)
    r.gripper(GRIP_OPEN)
    r.move(grasp, rot, 1.0)
    r.gripper(GRIP_CLOSE, 0.8)
    width_closed = float(2 * d.joint("g2_left_joint").qpos[0])
    r.move(above, rot, 1.0)
    carry_dir = -np.sign(cube_xy[1]) if abs(cube_xy[1]) > 1e-3 else 1.0
    r.move(above + [0, carry_dir * CARRY, 0], rot, 1.5)
    r.step(int(1.0 / m.opt.timestep))

    cube_pos = d.body("cube").xpos.copy()
    tcp = d.site("tcp").xpos.copy()
    dist = float(np.linalg.norm(cube_pos - tcp))
    # 探针检查，非判定器：逐字沿用 S0 的几何对照检查。
    held = bool(cube_pos[2] > cube_half + 0.08 and dist < 0.03)
    result = {
        "seed": seed, "cube_xy": cube_xy.round(4).tolist(), "cube_yaw_deg": round(float(np.degrees(cube_yaw)), 1),
        "held": held, "cube_z": round(float(cube_pos[2]), 4), "cube_tcp_dist": round(dist, 4),
        "width_after_close": round(width_closed, 4), "max_ik_err_m": round(r.max_ik_err, 5),
    }
    return result
