import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TaskTests(unittest.TestCase):
    def invoke(self, command, code=None):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            out = Path(tmp) / "out"
            args = [sys.executable, "-m", "asset_loop", command, "--generator", "examples/hammer.py",
                    "--backend", "geometry_only" if command == "eval" else "dual",
                    "--count", "1", "--out", str(out)]
            if code:
                path = Path(tmp) / "probe.py"
                path.write_text("def check(sample):\n    " + code, encoding="utf8")
                args.extend(["--task-probes", str(path)])
            proc = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            summary = json.loads(proc.stdout)
            row = json.loads((out / "results.json").read_text())[0]
            report = json.loads((out / "feedback.json").read_text())
            self.assertTrue(row["passed"])
            self.assertEqual(summary["passed"], 1)
            self.assertNotIn("task_checks", report["checks"])
            if command == "export":
                assets = json.loads((out / "manifest.json").read_text())["assets"]
                self.assertEqual(len(assets), 1)
                if code:
                    self.assertIs(assets[0]["task_passed"], all(
                        entry["pass_"] for entry in row["task_checks"].values()))
                else:
                    self.assertNotIn("task_passed", assets[0])
            return row, report

    def test_default_skip(self):
        for item in self.invoke("eval"):
            self.assertNotIn("task_checks", item)

    def test_single(self):
        row, report = self.invoke("eval", "return dict(pass_=True, n=len(sample.parts))")
        self.assertEqual(row["task_checks"]["task"]["n"], 3)
        self.assertEqual(report["task_checks"]["passed"], 1)

    def test_manifest_optional(self):
        self.invoke("export")
        self.invoke("export", "return dict(pass_=True)")

    def test_export_failure_separate(self):
        row, report = self.invoke("export", "sample.row.clear(); return dict(a=dict(pass_=True), b=dict(pass_=False, reason='too long'))")
        self.assertEqual(report["task_checks"]["passed"], 0)
        self.assertEqual(report["task_checks"]["failures"][0]["task_checks"]["b"]["reason"], "too long")

    def test_invalid_result_is_diagnostic(self):
        for code in ("return dict(pass_=1)", "raise ValueError('broken')"):
            row, _ = self.invoke("eval", code)
            self.assertFalse(row["task_checks"]["probe_error"]["pass_"])
