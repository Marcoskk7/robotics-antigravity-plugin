import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from asset_loop.sdk import box, geometry
from asset_loop.sdk.parameters import (ActiveWhen, Derived, GeneratorSpec, RelativeUniformFloat,
                                       UniformChoice, UniformFloat, UniformInt)
from asset_loop.runner import run
from asset_loop.quality import collision_hulls
from examples.bin_spec import GENERATOR_SPEC as spec


class EngineTests(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(spec.sample(123), spec.sample(123))
        p = spec.sample_quantiles(dict(width=0, depth=1, ply_mm=1, material=0))
        self.assertAlmostEqual(p["depth"], .108)
        self.assertEqual(p["wall"], .009)
        q = spec.from_plan(12, {"material": "plastic", "depth": .6, "ply_mm": 7})
        self.assertNotIn("ply_mm", q)
        self.assertAlmostEqual(q["depth"], q["width"]*.6)
        self.assertTrue(spec.population([p, q])["both materials"])
        self.assertFalse(spec.population([p])["both materials"])
        for bad in ({"wall": 1}, {"material": "plastic", "ply_mm": 8},
                    {"width": float("nan")}, {"depth": 2}, {"xyz": 2}):
            with self.assertRaises(ValueError):
                spec.sample(4, bad)

    def test_invalid_specs(self):
        for factors in ([RelativeUniformFloat("b", "a", .5, .9)],
                        [UniformInt("a", 1, 3), UniformChoice("a", [1])],
                        [UniformFloat("a", 1, 3, ActiveWhen("b", [True]))]):
            with self.assertRaises(ValueError):
                GeneratorSpec(factors)
        impossible = GeneratorSpec([UniformInt("n", 1, 2)], {"never": lambda p: False})
        with self.assertRaisesRegex(ValueError, "never"):
            impossible.sample(23)
        with self.assertRaises(ValueError):
            GeneratorSpec([Derived("bad", lambda p: float("inf"))]).sample(0)

    def test_box_route(self):
        body = geometry.hollow_box((.12, .09, .04), .004, .006)
        expected = .128*.098*.046 - .12*.09*.04
        self.assertAlmostEqual(body.volume, expected, places=9)
        target = box((1, 1, 1), (3, 2, 1))
        moved = geometry.align_centers(body, target)
        np.testing.assert_allclose(moved.bounds.mean(0), (3, 2, 1))
        routes = {}
        hulls = collision_hulls({"tray": moved}, routes=routes)
        self.assertEqual(routes["tray"], {"method": "articraft_box", "hulls": 5})
        np.testing.assert_allclose(np.vstack([h.bounds for _, h in hulls]).min(0), moved.bounds[0])

    def test_spec_runner(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            result = run("geometry_only", Path("examples/bin_spec.py"), 4, root, 11, "eval",
                         sampling="boundary", mode="enhanced")
            self.assertEqual(result["passed"], 4)
            self.assertIn("population_checks", result)
            axes = result["coverage"]["parameters"]["passed"]["parameters"]
            self.assertEqual(axes["depth"]["below"], 0)
            work = json.loads((root/"review.json").read_text())
            self.assertEqual([w["role"] for w in work["work_orders"]],
                             ["coverage_critic", "geometry_validator"])

    @unittest.skipUnless(importlib.util.find_spec("fcl"), "Install qc extra")
    def test_articulated_sdk(self):
        from examples.drawer import build
        from asset_loop.sdk.assembly import diagnose
        ir = build(311)
        checks = diagnose(ir["parts"], ir["links"], ir["joints"], max_pose_samples=3)["checks"]
        self.assertTrue(all("findings" in v for v in checks.values()), checks)

    def test_joint_mount(self):
        from asset_loop.sdk.assembly import check_relationships
        parts = {"base": box((1, 1, 1)), "lid": box((1, 1, 1), (0, 0, 1))}
        owners = {k: k for k in parts}
        joint = dict(name="pivot", parent="base", child="lid", origin=[0, 0, .5])
        rule = dict(type="joint_mount", parent="base", child="lid", joint="pivot", tolerance_m=.001)
        self.assertTrue(check_relationships(parts, owners, [joint], [rule])[0]["pass_"])
        joint["origin"][2] = 2
        self.assertFalse(check_relationships(parts, owners, [joint], [rule])[0]["pass_"])

    @unittest.skipUnless(importlib.util.find_spec("fcl"), "Install qc extra")
    def test_support(self):
        from asset_loop.sdk.assembly import check_relationships
        parts = {"base": box((1, 1, 1)), "lid": box((1, 1, 1), (0, 0, 1))}
        rule = dict(type="support_contact", parent="base", child="lid", tolerance_m=.001)
        self.assertTrue(check_relationships(parts, {}, [], [rule])[0]["pass_"])
        parts["lid"].apply_translation([2, 0, 0])
        self.assertFalse(check_relationships(parts, {}, [], [rule])[0]["pass_"])
