"""xArm6 + UFACTORY xArm Gripper adapter, single-arm or dual-arm."""

import mujoco
import numpy as np

from xarm_mjcf import resolve_xarm_xml


def robot_spec(variant: str = "single"):
    return mujoco.MjSpec.from_file(str(resolve_xarm_xml(variant)))


class Arm:
    """One xArm6 arm with the UFACTORY two-finger gripper."""

    def __init__(self, model, prefix: str = ""):
        self.model = model
        self.prefix = prefix
        arm_joints = [model.joint(f'{prefix}joint{i}').id for i in range(1, 7)]
        self.q = model.jnt_qposadr[arm_joints]
        self.v = model.jnt_dofadr[arm_joints]
        self.arm_ctrl = np.array([model.actuator(f'{prefix}joint{i}').id for i in range(1, 7)])
        self.grip_ctrl = model.actuator(f'{prefix}gripper').id
        self.finger_q = np.array([model.jnt_qposadr[model.joint(f'{prefix}{side}_driver_joint').id]
                                  for side in ('left', 'right')])
        self.tcp = model.site(f'{prefix}tcp').id
        self.pads = [[g for g in range(model.ngeom)
                      if model.geom_bodyid[g] == model.body(f'{prefix}{side}_finger').id
                      and model.geom_contype[g]] for side in ('left', 'right')]
        self.limits = model.actuator_ctrlrange[self.arm_ctrl] + [0.01, -0.01]
        # Menagerie 的 UFACTORY 夹爪执行器 ctrl 0=张开，255=闭合。
        self.open_ctrl = float(model.actuator_ctrlrange[self.grip_ctrl, 0])
        self.close_ctrl = float(model.actuator_ctrlrange[self.grip_ctrl, 1])
        # TCP 与夹爪基座同帧；Z 是接近轴，Y 是两指开合方向。
        self.rotation = np.diag([-1.0, 1.0, -1.0])
        self.scratch = mujoco.MjData(model)
        self.home_q = model.key('ready').qpos[self.q].copy()
        self.scratch.qpos[self.q] = self.home_q
        self.scratch.qpos[self.finger_q] = 0.0
        mujoco.mj_forward(model, self.scratch)
        self.joint_limit_opening_m = self.opening(self.scratch)

    def initialize(self, data):
        data.qpos[self.q] = self.home_q
        data.ctrl[self.arm_ctrl] = data.qpos[self.q]
        data.qpos[self.finger_q] = 0.0
        data.ctrl[self.grip_ctrl] = self.open_ctrl
        mujoco.mj_forward(self.model, data)

    def opening(self, data):
        # 碰撞垫块（长方体）沿 TCP Y 投影响应的内表面净间距，不含指尖外形。
        axis = data.site_xmat[self.tcp].reshape(3, 3)[:, 1]
        extents = []
        for pads in self.pads:
            lo, hi = np.inf, -np.inf
            for g in pads:
                center = data.geom_xpos[g] @ axis
                rot = data.geom_xmat[g].reshape(3, 3)
                half = float(np.abs(rot.T @ axis) @ self.model.geom_size[g])
                lo = min(lo, center - half)
                hi = max(hi, center + half)
            extents.append((lo, hi))
        extents.sort(key=lambda e: (e[0] + e[1]) / 2)
        return float(extents[1][0] - extents[0][1])

    def ik(self, position, rotation, start):
        d = self.scratch
        d.qpos[:] = start
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, rotation.ravel())
        for _ in range(100):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            current_quat, local_error = np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(current_quat, d.site_xmat[self.tcp])
            mujoco.mju_subQuat(local_error, target_quat, current_quat)
            orient = d.site_xmat[self.tcp].reshape(3, 3) @ local_error
            residual = np.r_[position - d.site_xpos[self.tcp], orient]
            if np.linalg.norm(residual) < 1e-5:
                break  # 仅 IK 数值收敛条件，不是任务判定。
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp)
            jac = np.vstack((jacp[:, self.v], jacr[:, self.v]))
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-4, residual)
            d.qpos[self.q] = np.clip(d.qpos[self.q] + np.clip(delta, -0.12, 0.12),
                                    self.limits[:, 0], self.limits[:, 1])
        return d.qpos[self.q].copy(), float(np.linalg.norm(residual))


class Robot:
    def __init__(self, model):
        self.model = model
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint1') >= 0:
            self.variant = 'single'
            self.arms = {'single': Arm(model, '')}
        else:
            self.variant = 'dual'
            self.arms = {'left': Arm(model, 'left_'), 'right': Arm(model, 'right_')}

    def arm(self, name=None):
        if name is not None:
            return self.arms[name]
        if len(self.arms) != 1:
            raise ValueError(f'dual-arm model: pick an arm from {sorted(self.arms)}')
        return next(iter(self.arms.values()))

    def initialize(self, data):
        for arm in self.arms.values():
            arm.initialize(data)
