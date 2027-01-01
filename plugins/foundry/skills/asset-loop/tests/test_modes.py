import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from asset_loop.coverage import report
from asset_loop.sdk import sample_params
from asset_loop.review import prepare
from examples.variant_tool import PARAMETER_SPACE


class ReviewTests(unittest.TestCase):
    def invoke(self, command, *args):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            out = Path(tmp)
            (out / "reject.py").write_text("def check(sample):\n    sample.row.clear()\n    return dict(pass_=False)\n")
            proc = subprocess.run([sys.executable, "-m", "asset_loop", command, "--generator",
                                   "examples/variant_tool.py", "--count", "2", "--out", str(out / "run"),
                                   *[str(out / "reject.py") if a == "reject" else a for a in args]],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            files = {p.stem: json.loads(p.read_text()) for p in (out / "run").glob("*.json")}
            return json.loads(proc.stdout), files

    def test_standard(self):
        cli, files = self.invoke("eval", "--backend", "geometry_only")
        self.assertEqual(cli["mode"], "standard")
        review = files["review"]
        self.assertEqual([w["owner"] for w in review["work_orders"]], ["host"])
        self.assertFalse(review["visual_evidence"])
        self.assertEqual(files["feedback"]["coverage"]["parameters"]["attempted"]["with_parameters"], 2)

    def test_enhanced(self):
        cli, files = self.invoke("eval", "--backend", "geometry_only", "--mode", "enhanced",
                                 "--category-probes", "examples/category_probes/tool.py", "--task-probes", "reject")
        self.assertEqual(cli["passed"], 2, cli)
        self.assertEqual(cli["task_checks"]["passed"], 0)
        self.assertEqual(cli["category_checks"]["passed"], 2)
        self.assertEqual(files["review"]["status"], "pending")
        self.assertEqual([w["id"] for w in files["review"]["work_orders"]], ["coverage", "visual"])

    def test_category_blocks_export(self):
        cli, files = self.invoke("export", "--backend", "isaac_usd", "--mode", "enhanced",
                                 "--category-probes", "reject")
        self.assertEqual(cli["generic_passed"], 2, cli)
        self.assertEqual(cli["passed"], 0)
        self.assertEqual(files["manifest"]["assets"], [])
        self.assertEqual(files["manifest"]["mode"], "enhanced")
        self.assertNotIn("review", files)

    def test_coverage(self):
        rows = [dict(metadata=dict(parameters=sample_params(PARAMETER_SPACE, 1, {"style": style})),
                     passed=i == 0) for i, style in enumerate(["open_jaw", "box_ring"])]
        stats = report(rows, PARAMETER_SPACE)["parameters"]
        self.assertEqual(stats["attempted"]["parameters"]["style"]["missing_options"], [])
        self.assertEqual(stats["passed"]["parameters"]["style"]["missing_options"], ["box_ring"])
        self.assertEqual(sum(stats["passed"]["parameters"]["ratio"]["bins"]), 1)
        with self.assertRaises(ValueError):
            sample_params(PARAMETER_SPACE, 1, {"ratio": 12})

    def test_failures_leave_room_for_unseen_variants(self):
        rows = [dict(id=str(i), seed=i, passed=i == 9, finishes={"shaft": {}},
                     metadata={"parameters": {"style": "box_ring" if i == 9 else "open_jaw"}})
                for i in range(10)]
        rows[-1]["views"] = {"top": "frames/top.png"}
        review = prepare("enhanced", {"coverage": report(rows, PARAMETER_SPACE)}, rows)
        self.assertTrue(review["visual_evidence"])
        self.assertIn(9, [r["seed"] for r in review["representatives"]])

    def test_legacy_and_invalid_space(self):
        rows = [dict(meshes={"head": "head.obj"}, links=None, passed=True)]
        self.assertTrue(report(rows)["legacy"])
        stats = report(rows, {"absolute": {"length": [3, 0]}})
        self.assertTrue(stats["space_errors"])
        self.assertEqual(stats["structural"]["passed"]["count"], 1)
        with self.assertRaises(ValueError):
            sample_params({"discrete": {"n": [1, 2]}}, 1, {"n": True})
