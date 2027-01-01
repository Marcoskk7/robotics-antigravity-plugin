import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
MUG = MODULE_ROOT / "examples" / "mug.py"
TIMEOUT = 600


def run_cli(*args):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-m", "asset_loop", *map(str, args)],
        cwd=str(MODULE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=TIMEOUT,
    )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"stdout is not a single JSON document: {exc}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc, payload


def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return True
        return any(find_key(value, key) for value in obj.values())
    if isinstance(obj, list):
        return any(find_key(value, key) for value in obj)
    return False


def usd_paths(obj):
    found = []
    if isinstance(obj, dict):
        usd = obj.get("usd")
        if isinstance(usd, dict) and "path" in usd:
            found.append(usd["path"])
        for value in obj.values():
            found.extend(usd_paths(value))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(usd_paths(value))
    return found


def files_with_suffix(directory, suffixes):
    return [p for p in Path(directory).rglob("*") if p.is_file() and p.suffix.lower() in suffixes]


_INSPECT_CACHE = {}


def inspect_payload():
    if "payload" not in _INSPECT_CACHE:
        _INSPECT_CACHE["payload"] = run_cli("inspect")[1]
    return _INSPECT_CACHE["payload"]


def dependency_available(*names):
    deps = inspect_payload().get("dependencies", {})
    for key, value in deps.items():
        if any(name in key.lower() for name in names):
            if isinstance(value, dict):
                value = value.get("available", value.get("ok", False))
            if value:
                return True
    return False


class InspectTests(unittest.TestCase):
    def test_fetch_refs(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from asset_loop.cli import main

        info = {"url": "https://upload.wikimedia.org/photo.jpg",
                "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}}}
        page = {"title": "Cup", "imageinfo": [info]}
        api = json.dumps({"query": {"pages": {"1": page}}}).encode()
        stdout = StringIO()
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp, redirect_stdout(stdout), \
                patch("asset_loop.research.fetch", side_effect=[api, bytes.fromhex("ffd8ff")]):
            code = main(["fetch-refs", "--category", "mug", "--queries", "glass,clay",
                         "--count", "1", "--out", str(Path(tmp) / "refs")])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            index = json.loads(Path(payload["index_path"]).read_text(encoding="utf8"))
            self.assertEqual(index["records"][0]["license"], "CC BY 4.0")
            self.assertEqual(payload["files"], ["ref_000.jpg"])
            self.assertTrue((Path(tmp) / "refs" / payload["files"][0]).is_file())


    def test_reference_filters_and_query_delay(self):
        from unittest.mock import patch
        from asset_loop.research import collect

        def response(*titles):
            pages = {}
            for i, title in enumerate(titles):
                info = {"url": f"https://upload.wikimedia.org/{i}.jpg",
                        "extmetadata": {"LicenseShortName": {"value": "CC0"}}}
                pages[str(i)] = {"title": title, "imageinfo": [info]}
            return json.dumps({"query": {"pages": pages}}).encode()

        replies = [response("Cup ICON", "Logo.png", "SYmbol"), response("Mug"), bytes.fromhex("ffd8ff")]
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp, (
            patch("asset_loop.research.fetch", side_effect=replies)
        ) as fetch, patch("asset_loop.research.time.sleep") as sleep:
            rows = collect(["first", "second", "unused"], Path(tmp) / "refs", count=1)
            self.assertEqual([r["title"] for r in rows], ["Mug"])
            self.assertEqual(fetch.call_count, 3)
            sleep.assert_called_once_with(0.5)

    def test_inspect(self):
        proc, payload = run_cli("inspect")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(payload.get("ok"))
        backends = payload.get("backends")
        self.assertIsInstance(backends, list)
        for name in ("geometry_only", "mujoco", "isaac_usd", "dual"):
            self.assertEqual(name in backends, not payload["missing"][name])
        deps = payload.get("dependencies")
        self.assertIsInstance(deps, dict)
        self.assertTrue(deps)
        for value in deps.values():
            if isinstance(value, dict):
                self.assertTrue(any(isinstance(v, bool) for v in value.values()))
            else:
                self.assertIsInstance(value, bool)
        self.assertTrue(find_key(payload, "MUJOCO_GL"))


class EvalRouteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=MODULE_ROOT)
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_eval(self, backend=None, generator=MUG):
        out = self.tmp / f"eval_{backend or 'default'}"
        args = ["eval", "--generator", generator, "--count", 1, "--out", out]
        if backend is not None:
            args += ["--backend", backend]
        proc, payload = run_cli(*args)
        self.assertEqual(proc.returncode, 0, f"{payload}\n{proc.stderr}")
        self.assertTrue(payload.get("ok"), payload)
        self.assertEqual(payload.get("backend"), backend or "dual")
        self.assertEqual(payload.get("total"), 1)
        self.assertEqual(payload.get("passed"), 1, (out / "results.json").read_text())
        self.assertIn("checks", payload)
        self.assertIn("top_failures", payload)
        self.assertIsInstance(payload["top_failures"], list)
        feedback_path = Path(payload["feedback_path"])
        if not feedback_path.is_absolute():
            feedback_path = out / feedback_path if not (MODULE_ROOT / feedback_path).exists() else MODULE_ROOT / feedback_path
        self.assertTrue(feedback_path.is_file())
        self.assertTrue((out / "feedback.json").is_file())
        json.loads((out / "feedback.json").read_text(encoding="utf-8"))
        results = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)
        record = results[0]
        for key in ("id", "seed", "passed"):
            self.assertIn(key, record)
        self.assertEqual(record["seed"], 311)
        self.assertIsInstance(record["passed"], bool)
        return out, payload, results

    def assert_overview(self, out, payload, expected):
        if expected:
            self.assertTrue((out / "overview.jpg").is_file())
            self.assertTrue(payload.get("overview_path"))
        else:
            self.assertFalse((out / "overview.jpg").exists())
            self.assertFalse(payload.get("overview_path"))

    def test_geometry_only(self):
        out, payload, _ = self.run_eval("geometry_only")
        self.assert_overview(out, payload, False)
        self.assertEqual(files_with_suffix(out, {".xml"}), [])
        self.assertEqual(files_with_suffix(out, {".usd", ".usda", ".usdc"}), [])

    def test_mujoco(self):
        if not dependency_available("mujoco"):
            self.skipTest("mujoco unavailable")
        out, payload, _ = self.run_eval("mujoco")
        self.assert_overview(out, payload, True)
        self.assertTrue(files_with_suffix(out, {".xml"}))

    def test_isaac_usd(self):
        if not dependency_available("pxr", "usd"):
            self.skipTest("usd unavailable")
        out, payload, _ = self.run_eval("isaac_usd")
        self.assert_overview(out, payload, False)
        self.assertEqual(files_with_suffix(out, {".xml"}), [])
        self.assertTrue(files_with_suffix(out, {".usd", ".usda", ".usdc"}))

    def test_dual_default(self):
        if not (dependency_available("mujoco") and dependency_available("pxr", "usd")):
            self.skipTest("mujoco or usd unavailable")
        out, payload, results = self.run_eval(None)
        self.assert_overview(out, payload, True)
        self.assertTrue(files_with_suffix(out, {".xml"}))
        self.assertTrue(files_with_suffix(out, {".usd", ".usda", ".usdc"}))
        paths = usd_paths(results[0])
        self.assertTrue(paths)
        for rel in paths:
            self.assertFalse(Path(rel).is_absolute(), rel)
            self.assertTrue((out / rel).exists(), rel)

    def test_three_material_multiview(self):
        import mujoco
        from pxr import Usd, UsdPhysics
        out = self.tmp / "hammer"
        proc, payload = run_cli("eval", "--generator", MUG.with_name("hammer.py"),
                                "--probes", "part_attachment", "--multiview", "--count", 1, "--out", out)
        self.assertEqual(proc.returncode, 0, payload)
        self.assertEqual(payload["passed"], 1)
        row = json.loads((out / "results.json").read_text())[0]
        self.assertEqual(set(row["views"]), {"front", "back", "top"})
        self.assertTrue(all((out / p).is_file() for p in row["views"].values()))
        model = mujoco.MjModel.from_xml_path(str(out / row["asset"]))
        self.assertEqual(model.nsite, 3)
        self.assertEqual(len(set(model.geom_friction[model.geom_group == 3, 0])), 3)
        stage = Usd.Stage.Open(str(out / row["usd"]["path"]))
        mats = [UsdPhysics.MaterialAPI(p) for p in stage.Traverse() if p.HasAPI(UsdPhysics.MaterialAPI)]
        self.assertEqual(len({m.GetDensityAttr().Get() for m in mats}), 3)

    def test_noisy_generator_stdout_is_json(self):
        noisy = self.tmp / "noisy_mug.py"
        noisy.write_text(
            textwrap.dedent(
                f"""
                import runpy
                print("noise at import")
                globals().update({{k: v for k, v in runpy.run_path({str(MUG)!r}).items() if not k.startswith("__")}})
                assert "mujoco" not in __import__("sys").modules
                assert "pxr" not in __import__("sys").modules
                print("more noise")
                """
            ),
            encoding="utf-8",
        )
        out, _, rows = self.run_eval("geometry_only", generator=noisy)
        for path in rows[0]["meshes"].values():
            self.assertTrue((out / path).is_file())


class ExportTests(unittest.TestCase):
    def test_export(self):
        backend = None
        if dependency_available("mujoco") and dependency_available("pxr", "usd"):
            backend = "dual"
        elif dependency_available("mujoco"):
            backend = "mujoco"
        elif dependency_available("pxr", "usd"):
            backend = "isaac_usd"
        else:
            self.skipTest("no export backend available")
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp:
            out = Path(tmp) / "export"
            proc, payload = run_cli("export", "--generator", MUG, "--backend", backend, "--count", 1, "--out", out)
            self.assertEqual(proc.returncode, 0, f"{payload}\n{proc.stderr}")
            self.assertTrue(payload.get("ok"), payload)
            self.assertTrue((out / "manifest.json").is_file())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["assets"]), 1)
            self.assertFalse((out / "overview.jpg").exists())
            self.assertEqual(files_with_suffix(out, {".jpg", ".jpeg", ".png"}), [])


class StructuredErrorTests(unittest.TestCase):
    def assert_error(self, proc, payload):
        self.assertNotEqual(proc.returncode, 0)
        self.assertIs(payload.get("ok"), False)
        self.assertIsInstance(payload.get("error_type"), str)
        self.assertTrue(payload["error_type"])
        self.assertIsInstance(payload.get("message"), str)

    def test_missing_generator(self):
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp:
            proc, payload = run_cli(
                "eval", "--generator", Path(tmp) / "missing.py", "--backend", "geometry_only",
                "--count", 1, "--out", Path(tmp) / "out",
            )
            self.assert_error(proc, payload)

    def test_export_geometry_only_rejected(self):
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp:
            proc, payload = run_cli(
                "export", "--generator", MUG, "--backend", "geometry_only",
                "--count", 1, "--out", Path(tmp) / "out",
            )
            self.assert_error(proc, payload)

    def test_broken_generator(self):
        with tempfile.TemporaryDirectory(dir=MODULE_ROOT) as tmp:
            broken = Path(tmp) / "broken.py"
            broken.write_text("print('noise')\nraise RuntimeError('boom')\n", encoding="utf-8")
            proc, payload = run_cli(
                "eval", "--generator", broken, "--backend", "geometry_only",
                "--count", 1, "--out", Path(tmp) / "out",
            )
            self.assert_error(proc, payload)


if __name__ == "__main__":
    unittest.main()
