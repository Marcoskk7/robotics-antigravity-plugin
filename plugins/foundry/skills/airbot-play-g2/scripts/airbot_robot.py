"""AIRBOT Play six-axis arm + G2 two-finger gripper adapter."""

import mujoco
import numpy as np

from airbot_mjcf import resolve_airbot_xml


def robot_spec():
    return mujoco.MjSpec.from_file(str(resolve_airbot_xml()))


class Robot:
    def __init__(self, model):
        self.model = model
        joints = [model.joint(f'joint{i}').id for i in range(1, 7)]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.arm_ctrl = np.array([model.actuator(f'joint{i}').id for i in range(1, 7)])
        self.grip_ctrl = model.actuator('gripper').id
        self.finger_q = np.array([model.jnt_qposadr[model.joint(f'g2_{side}_joint').id]
                                  for side in ('left', 'right')])
        self.tcp = model.site('tcp').id
        self.pads = [[g for g in range(model.ngeom)
                      if model.geom_bodyid[g] == model.body(f'g2_{side}_link').id
                      and model.geom_contype[g]] for side in ('left', 'right')]
        self.limits = model.actuator_ctrlrange[self.arm_ctrl] + [0.01, -0.01]
        self.open_ctrl = float(model.actuator_ctrlrange[self.grip_ctrl, 1])
        self.close_ctrl = float(model.actuator_ctrlrange[self.grip_ctrl, 0])
        # TCP 与夹爪基座同帧；X 是 G2 闭合轴，Z 是接近轴。
        self.rotation = np.diag([-1.0, 1.0, -1.0])
        self.scratch = mujoco.MjData(model)
        self.scratch.qpos[self.q] = model.key('ready').qpos[self.q]
        self.scratch.qpos[self.finger_q] = self.open_ctrl / 2
        # 安全初始 TCP 在罐顶上方，避免随机罐与 ready 指尖的初始重叠。
        self.home_q, _ = self.ik(np.array([0.30, 0.0, 0.179]), self.rotation, self.scratch.qpos.copy())
        for adr, side in zip(self.finger_q, ('left', 'right')):
            self.scratch.qpos[adr] = model.joint(f'g2_{side}_joint').range[1]
        mujoco.mj_forward(model, self.scratch)
        self.joint_limit_opening_m = self.opening(self.scratch)

    def initialize(self, data):
        data.qpos[self.q] = self.home_q
        data.ctrl[self.arm_ctrl] = data.qpos[self.q]
        data.qpos[self.finger_q] = self.open_ctrl / 2
        data.ctrl[self.grip_ctrl] = self.open_ctrl
        mujoco.mj_forward(self.model, data)

    def opening(self, data):
        # 碰撞网格沿 TCP X 投影的内表面净间距，不把关节行程当净开口。
        axis = data.site_xmat[self.tcp].reshape(3, 3)[:, 0]
        surfaces = []
        for pads in self.pads:
            g = pads[0]
            mesh = self.model.geom_dataid[g]
            adr, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            vertices = self.model.mesh_vert[adr:adr + count]
            projection = (vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]) @ axis
            surfaces.append((projection.min(), projection.max(), data.geom_xpos[g] @ axis))
        surfaces.sort(key=lambda s: s[2])
        return float(surfaces[1][0] - surfaces[0][1])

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
