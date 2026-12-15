"""Cube-grasp probe for xArm6 + UFACTORY xArm Gripper (single or dual arm).

Its geometric ``held`` flag is only a probe check for comparing runs, not a
task success judge.
"""

import mujoco
import numpy as np

from xarm_robot import Robot, robot_spec

CUBE_HALF = 0.02
CUBE_MASS = 0.05
GRIP_OPEN = 0.0
GRIP_CLOSE = 255.0
LIFT = 0.10
CARRY = 0.20
# TCP site 在指尖外端，闭合后垫块中心在 TCP 上方约 1.7 cm；下探 1 cm
# 让垫块罩住方块中部，同时留出桌面间隙并抵消约 5 mm 重力下垂。
GRASP_DROP = 0.01
TABLE_TOP_DUAL = 0.706
ARM_JOINTS = 6


def target_rotation(yaw: float) -> np.ndarray:
    """TCP frame: z points down (approach), y is the finger opening direction."""
    z = np.array([0.0, 0.0, -1.0])
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _add_cube(world, name, pos, cube_half, cube_mass):
    cube = world.add_body(name=name, pos=pos)
    cube.add_freejoint(name=f"{name}_free")
    cube.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[cube_half] * 3,
                  mass=cube_mass, rgba=[0.9, 0.3, 0.2, 1],
                  condim=4, friction=[1.0, 0.005, 0.0001])


def build_model(variant: str = "single", cube_half=CUBE_HALF, cube_mass=CUBE_MASS):
    """Add only the probe scene; robot collisions, TCP and ready pose are in the XML."""
    spec = robot_spec(variant)
    world = spec.worldbody
    if variant == "single":
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                       rgba=[0.6, 0.55, 0.5, 1])
        world.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        world.add_camera(name="side", pos=[0.75, -0.75, 0.55], xyaxes=[0.707, 0.707, 0, -0.3, 0.3, 0.9])
        _add_cube(world, "cube", [0.30, 0.0, cube_half], cube_half, cube_mass)
    elif variant == "dual":
        # 双臂模型的桌面与支架已在 XML 里，桌面碰撞面顶为 z=0.706。
        world.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        world.add_camera(name="side", pos=[0.75, -0.75, 1.3], xyaxes=[0.707, 0.707, 0, -0.3, 0.3, 0.9])
        for side, sign in (("left", 1.0), ("right", -1.0)):
            _add_cube(world, f"{side}_cube", [0.18, sign * 0.16, TABLE_TOP_DUAL + cube_half],
                      cube_half, cube_mass)
    else:
        raise ValueError(f"Unknown xArm variant {variant!r}")
    return spec.compile()


class Runner:
    """Scripted joint-position controller for one or more arms stepped together."""

    def __init__(self, arms, data, speed=1):
        self.arms = dict(arms)
        self.m = next(iter(arms.values())).model
        self.d = data
        self.speed = speed
        self.q = {name: data.qpos[arm.q].copy() for name, arm in self.arms.items()}
        self.grip = {name: arm.open_ctrl for name, arm in self.arms.items()}
        self.max_ik_err = {name: 0.0 for name in self.arms}

    def step(self, n):
        for _ in range(n):
            for name, arm in self.arms.items():
                self.d.ctrl[arm.arm_ctrl] = self.q[name]
                self.d.ctrl[arm.grip_ctrl] = self.grip[name]
            mujoco.mj_step(self.m, self.d)

    def move(self, targets, rot, duration=1.0):
        starts = {name: self.d.site_xpos[arm.tcp].copy()
                  for name, arm in self.arms.items() if name in targets}
        steps = 25
        n = int(duration / self.speed / self.m.opt.timestep / steps)
        for k in range(1, steps + 1):
            for name, pos in targets.items():
                arm = self.arms[name]
                p = starts[name] + (pos - starts[name]) * k / steps
                self.q[name], err = arm.ik(p, rot, self.d.qpos)
                self.max_ik_err[name] = max(self.max_ik_err[name], err)
            self.step(n)
        self.step(150)

    def gripper(self, ctrl, duration=0.6):
        for name, value in ctrl.items():
            self.grip[name] = value
        self.step(int(duration / self.speed / self.m.opt.timestep))


def _place_cube(m, d, body_name, xy, z, yaw):
    qadr = m.jnt_qposadr[m.joint(f"{body_name}_free").id]
    d.qpos[qadr:qadr + 3] = [*xy, z]
    d.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]


def _check(m, d, arm, body_name, cube_half, base_z):
    cube_pos = d.xpos[m.body(body_name).id].copy()
    tcp = d.site_xpos[arm.tcp].copy()
    dist = float(np.linalg.norm(cube_pos - tcp))
    # 探针检查，非判定器：几何对照。
    held = bool(cube_pos[2] > base_z + cube_half + 0.08 and dist < 0.03)
    return {"held": held, "cube_z": round(float(cube_pos[2]), 4), "cube_tcp_dist": round(dist, 4)}


def _run_sequence(m, seed, variant, speed=1):
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("ready").id)
    robot = Robot(m)
    plans = {}
    if variant == "single":
        arm = robot.arm()
        cube_half = float(m.geom("cube_geom").size[0])
        xy = np.array([rng.uniform(0.25, 0.35), rng.uniform(-0.08, 0.08)])
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        _place_cube(m, d, "cube", xy, cube_half, yaw)
        plans["single"] = (arm, xy, yaw, 0.0)
    else:
        cube_half = float(m.geom("left_cube_geom").size[0])
        for side, sign in (("left", 1.0), ("right", -1.0)):
            xy = np.array([rng.uniform(0.17, 0.23), sign * rng.uniform(0.12, 0.20)])
            yaw = rng.uniform(-np.pi / 4, np.pi / 4)
            _place_cube(m, d, f"{side}_cube", xy, TABLE_TOP_DUAL + cube_half, yaw)
            plans[side] = (robot.arms[side], xy, yaw, TABLE_TOP_DUAL)
    mujoco.mj_forward(m, d)

    runner = Runner({name: plan[0] for name, plan in plans.items()}, d, speed)
    rot = {name: target_rotation(plan[2]) for name, plan in plans.items()}
    grasp = {name: np.array([*plan[1], plan[3] + cube_half - GRASP_DROP]) for name, plan in plans.items()}
    above = {name: p + [0, 0, LIFT] for name, p in grasp.items()}
    carry = {}
    for name, p in above.items():
        if variant == "dual":
            sign = 1.0 if name == "left" else -1.0
        else:
            y = plans[name][1][1]
            sign = -np.sign(y) if abs(y) > 1e-3 else 1.0
        carry[name] = p + [0, sign * CARRY, 0]

    for name in plans:
        runner.move({name: above[name]}, rot[name], 1.5)
    runner.gripper({name: GRIP_OPEN for name in plans})
    for name in plans:
        runner.move({name: grasp[name]}, rot[name], 1.0)
    runner.gripper({name: GRIP_CLOSE for name in plans}, 0.8)
    closed = {name: plan[0].opening(d) for name, plan in plans.items()}
    for name in plans:
        runner.move({name: above[name]}, rot[name], 1.0)
    for name in plans:
        runner.move({name: carry[name]}, rot[name], 1.5)
    runner.step(int(1.0 / m.opt.timestep))

    result = {"seed": seed}
    for name, (arm, xy, yaw, base_z) in plans.items():
        entry = {
            "cube_xy": xy.round(4).tolist(), "cube_yaw_deg": round(float(np.degrees(yaw)), 1),
            **_check(m, d, arm, "cube" if variant == "single" else f"{name}_cube", cube_half, base_z),
            "width_after_close": round(closed[name], 4),
            "max_ik_err_m": round(runner.max_ik_err[name], 5),
        }
        if variant == "single":
            result.update(entry)
        else:
            result[name] = entry
    return result


def run_seed(m, seed, speed=1, recorder=None):
    return _run_sequence(m, seed, "single", speed)


def run_dual_seed(m, seed, speed=1, recorder=None):
    return _run_sequence(m, seed, "dual", speed)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run the xArm6 cube-grasp probe (not a judge).")
    parser.add_argument("--variant", choices=("single", "dual"), default="single")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    model = build_model(args.variant)
    run = run_seed if args.variant == "single" else run_dual_seed
    for s in args.seeds:
        print(json.dumps(run(model, s)))
