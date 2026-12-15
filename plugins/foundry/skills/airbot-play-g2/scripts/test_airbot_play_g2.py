"""Regression tests for the AIRBOT Play + G2 MJCF wrapper (no task judgment)."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from grasp_probe import ROBOT_XML, build_model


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


if __name__ == "__main__":
    unittest.main()
