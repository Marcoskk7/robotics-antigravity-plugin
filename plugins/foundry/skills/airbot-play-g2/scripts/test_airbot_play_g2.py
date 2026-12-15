"""Regression tests for the AIRBOT Play + G2 MJCF wrapper (no task judgment)."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from airbot_mjcf import resolve_airbot_xml
from airbot_robot import Robot, robot_spec
from grasp_probe import ROBOT_XML, build_model, run_dual_seed, run_seed


class WrapperTests(unittest.TestCase):
    def test_four_fixes(self):
        model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        self.assertEqual(model.opt.cone, mujoco.mjtCone.mjCONE_ELLIPTIC)
        self.assertEqual(model.opt.impratio, 10)
        bodies = {model.body(name).id for name in ("g2_base_link", "g2_left_link", "g2_right_link")}
        enabled = []
        for geom in range(model.ngeom):
            if model.geom_group[geom] == 3 and model.geom_bodyid[geom] in bodies:
                enabled.append(geom)
                self.assertEqual(model.geom_contype[geom], 1)
                self.assertEqual(model.geom_conaffinity[geom], 1)
                self.assertEqual(model.geom_condim[geom], 4)
                np.testing.assert_array_equal(model.geom_friction[geom], [1, .005, .0001])
            else:
                self.assertEqual(model.geom_contype[geom], 0)
                self.assertEqual(model.geom_conaffinity[geom], 0)
        self.assertEqual(len(enabled), 3)
        self.assertEqual(model.nexclude, 1)
        exclude = ET.parse(ROBOT_XML).find("contact/exclude")
        self.assertEqual(exclude.attrib, {"body1": "g2_left_link", "body2": "g2_right_link"})
        tcp = model.site("tcp").id
        self.assertEqual(model.site_bodyid[tcp], model.body("g2_base_link").id)
        np.testing.assert_array_equal(model.site_pos[tcp], [0, 0, .145])
        np.testing.assert_array_equal(model.key("ready").qpos,
                                      [0, -1.22, 1.15, 1.57, -1.49, 0, .035, .035])
        scene = build_model()
        self.assertEqual(scene.geom("cube_geom").condim, 4)
        np.testing.assert_array_equal(scene.key("ready").qpos[:8], model.key("ready").qpos)

    def test_dual_fixes(self):
        xml_path = resolve_airbot_xml("dual")
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.assertEqual(model.opt.cone, mujoco.mjtCone.mjCONE_ELLIPTIC)
        self.assertEqual(model.opt.impratio, 10)
        self.assertEqual((model.nq, model.nv, model.nu, model.njnt, model.neq, model.nexclude,
                          model.nsite, model.nkey), (16, 16, 14, 16, 2, 4, 2, 1))
        bodies = {model.body(f"{side}_g2_{part}_link").id
                  for side in ("left", "right") for part in ("base", "left", "right")}
        enabled = []
        for geom in range(model.ngeom):
            if model.geom_group[geom] == 3 and model.geom_bodyid[geom] in bodies:
                enabled.append(geom)
                self.assertEqual(model.geom_contype[geom], 1)
                self.assertEqual(model.geom_conaffinity[geom], 1)
                self.assertEqual(model.geom_condim[geom], 4)
                np.testing.assert_array_equal(model.geom_friction[geom], [1, .005, .0001])
            elif model.geom_group[geom] == 3:
                # 源双臂模型本来就启用臂体/相机碰撞，保持启用。
                self.assertEqual(model.geom_contype[geom], 1)
                self.assertEqual(model.geom_conaffinity[geom], 1)
        self.assertEqual(len(enabled), 6)
        root = ET.parse(xml_path).getroot()
        excludes = {(e.attrib["body1"], e.attrib["body2"]) for e in root.findall("contact/exclude")}
        self.assertEqual(excludes, {
            ("left_base_link", "left_link1"), ("left_g2_left_link", "left_g2_right_link"),
            ("right_base_link", "right_link1"), ("right_g2_left_link", "right_g2_right_link"),
        })
        equalities = [(e.attrib["joint1"], e.attrib["joint2"]) for e in root.findall("equality/joint")]
        self.assertEqual(equalities, [("left_g2_right_joint", "left_g2_left_joint"),
                                      ("right_g2_right_joint", "right_g2_left_joint")])
        for side in ("left", "right"):
            tcp = model.site(f"{side}_tcp").id
            self.assertEqual(model.site_bodyid[tcp], model.body(f"{side}_g2_base_link").id)
            np.testing.assert_array_equal(model.site_pos[tcp], [0, 0, .145])
            np.testing.assert_allclose(model.actuator(f"{side}_gripper").ctrlrange, [0, 0.072])
        np.testing.assert_array_equal(
            model.key("ready").qpos,
            np.tile([0, -1.22, 1.15, 1.57, -1.49, 0, .035, .035], 2))
        scene = build_model(variant="dual")
        self.assertEqual(scene.nq, 16 + 2 * 7)
        self.assertEqual(scene.geom("left_cube_geom").condim, 4)
        np.testing.assert_array_equal(scene.key("ready").qpos[:16], model.key("ready").qpos)

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            resolve_airbot_xml("triple")
        with self.assertRaises(ValueError):
            build_model(variant="triple")


class AdapterTests(unittest.TestCase):
    def test_single_legacy_interface(self):
        model = robot_spec().compile()
        robot = Robot(model)
        self.assertEqual(robot.variant, "single")
        self.assertIs(robot.arm(), robot.arms["single"])
        self.assertEqual(robot.tcp, model.site("tcp").id)
        self.assertEqual(robot.grip_ctrl, 6)
        np.testing.assert_array_equal(robot.q, robot.arms["single"].q)
        self.assertEqual((robot.open_ctrl, robot.close_ctrl), (0.072, 0.0))
        np.testing.assert_array_equal(robot.rotation, np.diag([-1.0, 1.0, -1.0]))
        data = mujoco.MjData(model)
        robot.initialize(data)
        np.testing.assert_allclose(data.site_xpos[robot.tcp], [0.30, 0.0, 0.179], atol=1e-4)
        self.assertAlmostEqual(robot.opening(data), 0.072, places=4)

    def test_dual_adapter(self):
        model = robot_spec("dual").compile()
        robot = Robot(model)
        self.assertEqual(robot.variant, "dual")
        self.assertEqual(sorted(robot.arms), ["left", "right"])
        with self.assertRaises(ValueError):
            robot.arm()
        left, right = robot.arm("left"), robot.arm("right")
        self.assertIs(left, robot.arms["left"])
        self.assertEqual(left.arm_ctrl.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(left.grip_ctrl, 6)
        self.assertEqual(right.arm_ctrl.tolist(), [7, 8, 9, 10, 11, 12])
        self.assertEqual(right.grip_ctrl, 13)
        self.assertEqual((left.open_ctrl, right.close_ctrl), (0.072, 0.0))
        self.assertEqual([len(pads) for pads in left.pads], [1, 1])
        self.assertEqual([len(pads) for pads in right.pads], [1, 1])
        data = mujoco.MjData(model)
        robot.initialize(data)
        np.testing.assert_allclose(data.site_xpos[left.tcp], [0.3017, 0.2783, 0.1267], atol=1e-3)
        np.testing.assert_allclose(data.site_xpos[right.tcp], [0.3017, -0.2787, 0.1267], atol=1e-3)
        self.assertAlmostEqual(left.opening(data), 0.072, places=3)
        for arm, target in ((left, [0.30, 0.30, 0.12]), (right, [0.30, -0.30, 0.12])):
            q, err = arm.ik(np.array(target), arm.rotation, data.qpos)
            self.assertLess(err, 1e-4)
            data.qpos[arm.q] = q
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(data.site_xpos[arm.tcp], target, atol=1e-4)


class ProbeTests(unittest.TestCase):
    def test_single_probe(self):
        result = run_seed(build_model(), 0)
        self.assertTrue(result["held"])

    def test_dual_probe(self):
        result = run_dual_seed(build_model(variant="dual"), 0)
        self.assertTrue(result["left"]["held"])
        self.assertTrue(result["right"]["held"])


if __name__ == "__main__":
    unittest.main()
