"""Regression tests for the xArm6 + UFACTORY gripper asset and adapter (no task judgment)."""

import unittest

import mujoco
import numpy as np

from grasp_probe import build_model, run_dual_seed, run_seed
from xarm_mjcf import resolve_xarm_xml
from xarm_robot import Robot, robot_spec


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.single = mujoco.MjModel.from_xml_path(str(resolve_xarm_xml("single")))
        cls.dual = mujoco.MjModel.from_xml_path(str(resolve_xarm_xml("dual")))

    def test_single_asset(self):
        m = self.single
        self.assertEqual(m.opt.cone, mujoco.mjtCone.mjCONE_ELLIPTIC)
        self.assertEqual(m.opt.impratio, 10)
        self.assertEqual((m.nq, m.nv, m.nu, m.njnt, m.neq, m.ntendon, m.nexclude),
                         (12, 12, 7, 12, 3, 1, 8))
        tcp = m.site("tcp").id
        self.assertEqual(m.site_bodyid[tcp], m.body("xarm_gripper_base_link").id)
        np.testing.assert_array_equal(m.site_pos[tcp], [0, 0, 0.172])
        for i in range(1, 7):
            self.assertEqual(m.joint(f"joint{i}").id, i - 1)
        np.testing.assert_allclose(m.actuator("joint2").ctrlrange, [-2.059, 2.0944])
        np.testing.assert_allclose(m.actuator("joint5").ctrlrange, [-1.69297, 3.14159265])
        np.testing.assert_allclose(m.actuator("gripper").ctrlrange, [0, 255])
        np.testing.assert_allclose(m.actuator_forcerange[m.actuator("gripper").id], [-50, 50])
        for side in ("left", "right"):
            for part in ("driver", "finger", "inner_knuckle"):
                joint = m.joint(f"{side}_{part}_joint")
                np.testing.assert_allclose(joint.range, [0, 0.85])
            for pad in ("1", "2"):
                geom = m.geom(f"{side}_finger_pad_{pad}")
                self.assertEqual(geom.type, mujoco.mjtGeom.mjGEOM_BOX)
                self.assertEqual(geom.priority, 1)
        self.assertEqual(m.geom("left_finger_pad_1").friction[0], 0.7)
        self.assertEqual(m.geom("right_finger_pad_2").friction[0], 0.6)
        ready = m.key("ready").qpos
        np.testing.assert_allclose(ready[:6], [0.0, -0.63153, -0.83315, 0.0, 1.46468, -3.141598])
        np.testing.assert_array_equal(ready[6:], np.zeros(6))

    def test_dual_asset(self):
        m = self.dual
        self.assertEqual((m.nq, m.nv, m.nu, m.njnt, m.neq, m.ntendon, m.nexclude),
                         (24, 24, 14, 24, 6, 2, 16))
        for side in ("left", "right"):
            tcp = m.site(f"{side}_tcp").id
            self.assertEqual(m.site_bodyid[tcp], m.body(f"{side}_xarm_gripper_base_link").id)
            np.testing.assert_array_equal(m.site_pos[tcp], [0, 0, 0.172])
            np.testing.assert_allclose(m.actuator(f"{side}_gripper").ctrlrange, [0, 255])
            for i in range(1, 7):
                m.joint(f"{side}_joint{i}")
        data = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, data, 0)
        mujoco.mj_forward(m, data)
        np.testing.assert_allclose(data.site_xpos[m.site("left_tcp").id], [0.18, 0.16, 0.86], atol=1e-4)
        np.testing.assert_allclose(data.site_xpos[m.site("right_tcp").id], [0.18, -0.16, 0.86], atol=1e-4)
        table = m.body("base_link").id
        tops = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == table and m.geom_contype[g]:
                mesh = m.geom_dataid[g]
                adr, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
                verts = m.mesh_vert[adr:adr + count]
                rot = data.geom_xmat[g].reshape(3, 3)
                tops.append(float((verts @ rot.T + data.geom_xpos[g])[:, 2].max()))
        self.assertAlmostEqual(max(tops), 0.706, places=3)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            resolve_xarm_xml("triple")


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.single_model = robot_spec("single").compile()
        cls.dual_model = robot_spec("dual").compile()

    def test_single_adapter(self):
        robot = Robot(self.single_model)
        self.assertEqual(robot.variant, "single")
        arm = robot.arm()
        self.assertIs(arm, robot.arms["single"])
        self.assertEqual(arm.arm_ctrl.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(arm.grip_ctrl, 6)
        self.assertEqual((arm.open_ctrl, arm.close_ctrl), (0.0, 255.0))
        self.assertEqual([[self.single_model.geom(g).name for g in side] for side in arm.pads],
                         [["left_finger_pad_1", "left_finger_pad_2"],
                          ["right_finger_pad_1", "right_finger_pad_2"]])
        self.assertAlmostEqual(arm.joint_limit_opening_m, 0.0889, places=3)
        data = mujoco.MjData(self.single_model)
        arm.initialize(data)
        np.testing.assert_allclose(data.site_xpos[arm.tcp], [0.30, 0.0, 0.30], atol=1e-4)
        target = np.array([0.32, 0.05, 0.15])
        q, err = arm.ik(target, arm.rotation, data.qpos)
        self.assertLess(err, 1e-4)
        data.qpos[arm.q] = q
        mujoco.mj_forward(self.single_model, data)
        np.testing.assert_allclose(data.site_xpos[arm.tcp], target, atol=1e-4)

    def test_dual_adapter(self):
        robot = Robot(self.dual_model)
        self.assertEqual(robot.variant, "dual")
        self.assertEqual(sorted(robot.arms), ["left", "right"])
        with self.assertRaises(ValueError):
            robot.arm()
        left, right = robot.arms["left"], robot.arms["right"]
        self.assertEqual(left.arm_ctrl.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(left.grip_ctrl, 6)
        self.assertEqual(right.arm_ctrl.tolist(), [7, 8, 9, 10, 11, 12])
        self.assertEqual(right.grip_ctrl, 13)
        self.assertEqual([[self.dual_model.geom(g).name for g in side] for side in right.pads],
                         [["right_left_finger_pad_1", "right_left_finger_pad_2"],
                          ["right_right_finger_pad_1", "right_right_finger_pad_2"]])
        data = mujoco.MjData(self.dual_model)
        robot.initialize(data)
        np.testing.assert_allclose(data.site_xpos[left.tcp], [0.18, 0.16, 0.86], atol=1e-4)
        np.testing.assert_allclose(data.site_xpos[right.tcp], [0.18, -0.16, 0.86], atol=1e-4)
        self.assertAlmostEqual(left.opening(data), right.joint_limit_opening_m, places=4)


class ProbeTests(unittest.TestCase):
    def test_single_probe(self):
        model = build_model("single")
        self.assertEqual(model.geom("cube_geom").condim, 4)
        self.assertEqual(model.nq, 12 + 7)
        result = run_seed(model, 0)
        self.assertTrue(result["held"])

    def test_dual_probe(self):
        model = build_model("dual")
        self.assertEqual(model.nq, 24 + 2 * 7)
        result = run_dual_seed(model, 0)
        self.assertTrue(result["left"]["held"])
        self.assertTrue(result["right"]["held"])


if __name__ == "__main__":
    unittest.main()
