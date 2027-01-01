import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from pxr import Usd, UsdPhysics
import trimesh

from asset_loop import mass, mj_test, quality, runner, usd_export


def edge(parent, child, **kwargs):
    result = dict(name=parent + child, parent=parent, child=child, type="slide",
                  origin=[0, 0, 0], axis=[1, 0, 0], range=[0, .1])
    return {**result, **kwargs}


class ArticulatedTests(unittest.TestCase):
    def test_tree(self):
        a, b = edge("a", "b"), edge("b", "c")
        self.assertEqual(quality.kinematics("abc", [b, a])[1], [a | dict(damping=0., frictionloss=0.),
                                                               b | dict(damping=0., frictionloss=0.)])
        for edges in ([a], [a, edge("b", "a")], [a, edge("a", "d")],
                      [a, edge("c", "b")], [a, b, edge("c", "a")]):
            with self.assertRaises(ValueError):
                quality.kinematics("abc", edges)
        for kw in (dict(axis=[2, 0, 0]), dict(range=[0, 0]), dict(origin=[0, np.nan, 1]),
                   dict(type="ball"), dict(damping=-1), dict(name="ab")):
            with self.assertRaises(ValueError):
                quality.kinematics("abc", [a, edge("b", "c", **kw)])

    def test_link_mass(self):
        parts = {k: trimesh.creation.box() for k in "abc"}
        parts["b"].apply_translation([.5, 0, 0])
        links, total = mass.integrate_links(parts, {k: dict(density=1) for k in parts},
                                           {"a": ["a", "b"], "c": ["c"]})
        self.assertAlmostEqual(links["a"]["mass"], 1.5)
        self.assertAlmostEqual(total["mass"], 2.5)
        np.testing.assert_allclose(total["center_mass"], [.15, 0, 0])

    def test_dual(self):
        for name, schema in (("drawer", UsdPhysics.PrismaticJoint),
                             ("hinged_box", UsdPhysics.RevoluteJoint)):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
                root = Path(tmp)
                runner.run("dual", Path("examples", name + ".py"), 1, root, 311, "export")
                row = json.loads((root / "results.json").read_text())[0]
                self.assertTrue(row["passed"], row.get("error", row.get("joint_sweep")))
                self.assertTrue(row["joint_sweep"]["pass_"])
                model = mujoco.MjModel.from_xml_path(str(root / row["asset"]))
                self.assertEqual((model.nbody, model.njnt), (3, 1))
                joint = row["joints"][0]
                np.testing.assert_allclose(model.jnt_range[0], joint["range"])
                np.testing.assert_allclose(model.jnt_axis[0], joint["axis"])
                self.assertAlmostEqual(model.body_mass.sum(), row["mass_kg"])
                path = root / row["usd"]["path"]
                self.assertTrue(usd_export.validate(path)["pass_"])
                stage = Usd.Stage.Open(str(path))
                obj = schema.Get(stage, "/Asset/Joints/joint_0")
                self.assertTrue(obj)
                expected = joint["range"][1]
                if name == "hinged_box":
                    expected = np.degrees(expected)
                self.assertAlmostEqual(obj.GetUpperLimitAttr().Get(), expected, places=4)
                obj.GetBody1Rel().ClearTargets(True)
                broken = root / "unbound.usda"
                stage.GetRootLayer().Export(str(broken))
                self.assertFalse(usd_export.validate(broken)["pass_"])
                del obj, stage

    def test_obstructed_slide(self):
        xml = """<mujoco><worldbody><body>
          <geom type="box" size=".01 .04 .04" pos=".06 0 0"/>
          <body><joint type="slide" axis="0 1 0" limited="true" range="0 .01"/>
          <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
          <body><joint type="slide" axis="1 0 0" limited="true" range="0 .12"/>
          <geom type="box" size=".01 .01 .01"/></body></body></body></worldbody></mujoco>"""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            path = Path(tmp) / "blocked.xml"
            path.write_text(xml)
            self.assertFalse(mj_test.joint_sweep(path)["pass_"])
