import json
import math
from pathlib import Path
import tempfile
import unittest

from asset_loop.components import check
from asset_loop.runner import run
from asset_loop.sdk.geometry import adaptive_curve, circle_segments, lathe
from examples import range_oven


class DesignTests(unittest.TestCase):
    def test_precision(self):
        n = circle_segments(.045)
        self.assertLessEqual(.045 * (1 - math.cos(math.pi/n)), .00002)
        self.assertEqual(circle_segments(2), 192)
        profile = [(0, 0), (.04, 0), (.04, .08), (0, .08)]
        self.assertGreater(len(lathe(profile).faces), len(lathe(profile, segments=32).faces))
        curve = adaptive_curve(lambda t: (t, t*t), maximum=24)
        self.assertTrue(13 < len(curve) <= 25)
        self.assertEqual(len(adaptive_curve(lambda t: (t, t))), 13)
        with self.assertRaises(ValueError):
            circle_segments(float("nan"))

    def test_linked_counts(self):
        counts = set()
        for seed in range(8):
            a = range_oven.build(seed)
            parts, params = a["parts"], a["metadata"]["parameters"]
            counts.add(params["burner_count"])
            self.assertTrue(check(range_oven.COMPONENT_PLAN, parts, params)["passed"])
            del parts["knob_0"]
            self.assertEqual(check(range_oven.COMPONENT_PLAN, parts, params)["missing"][0]["group"], "knobs")
        self.assertEqual(counts, {4, 5})

    def test_conditions(self):
        plan = {"base": dict(names=["base"]), "lid": dict(names=["lid"], mount="base",
                active_when={"closed": [True]}), "trim": dict(pattern="trim.*", optional=True, count="n")}
        self.assertTrue(check(plan, ["base"], {"closed": False})["passed"])
        self.assertFalse(check(plan, ["base", "lid"], {"closed": False})["passed"])
        self.assertFalse(check(plan, ["base"], {})["passed"])
        plan["base"]["mount"] = "lid"
        self.assertIn("cycle", str(check(plan, ["base"], {})["errors"]))

    def test_plan_gate_and_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "gen.py"
            source.write_text(Path("examples/bin_spec.py").read_text() +
                              '\nCOMPONENT_PLAN["handle"] = {"names": ["handle"]}\n')
            feedback = run("geometry_only", source, 1, root, 311, "eval", mode="enhanced")
            self.assertEqual(feedback["passed"], 0)
            self.assertEqual(feedback["checks"]["geometry"], 1)
            self.assertEqual(feedback["checks"]["component_plan"], 0)
            review = json.loads((root / "review.json").read_text())
            self.assertTrue(review["representatives"][0]["component_plan"]["missing"])
            self.assertIn("faceting", str(review["work_orders"]))
