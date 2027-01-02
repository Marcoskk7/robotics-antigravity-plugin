import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from asset_loop import evidence, sampling
from asset_loop.sdk import geometry as g, probes, ring
from examples.variant_tool import PARAMETER_SPACE


class AlignmentTests(unittest.TestCase):
    def test_recover_open_sdk_boolean_surface(self):
        import manifold3d
        native = manifold3d.Manifold.cube((1, 2, 3))
        raw = native.to_mesh()
        surface = SimpleNamespace(vertices=raw.vert_properties[:, :3],
                                  faces=raw.tri_verts[:-1])
        with self.assertRaises(ValueError):
            g.solid(surface)
        surface._manifold_source = native
        self.assertAlmostEqual(g.solid(surface).volume, 6)

    def test_solid_operations(self):
        a = g.rounded_box((2, 2, 1), .2)
        b = g.ellipsoid((.3, .4, 1))
        v = g.intersection(a, b).volume
        self.assertAlmostEqual(g.union(a, b).volume, a.volume + b.volume - v, places=5)
        self.assertAlmostEqual(g.difference(a, b).volume, a.volume - v, places=5)
        self.assertAlmostEqual(probes.overlap_volume(a, b), v, places=5)
        self.assertTrue(probes.contains(a, (0, 0, 0)))
        self.assertFalse(probes.contains(a, (2, 0, 0)))
        self.assertEqual(len(probes.ray_hits(a, (-2, 0, 0), (1, 0, 0))), 2)

    def test_curves(self):
        outline = g.rounded_rect_profile(1, 1, .1)
        layers = [[(x, y, z) for x, y in outline] for z in [0, 1]]
        for shape in (g.loft(layers), g.extrude(outline, 1), g.shell([(1, 0), (1, 2)], [(.9, 0), (.9, 2)]),
                      g.lathe([(0, 0), (1, 0), (1, 1), (0, 1)]),
                      g.sweep(outline, [(0, 0, 0), (0, 1, 0)]),
                      g.tube([(0, 0, 0), (0, 1, 0), (1, 2, 0)], .1)):
            self.assertTrue(shape.is_volume)

    def test_clearance(self):
        sample = SimpleNamespace(parts={"ring": ring(.5, 1, .2)}, hulls=[])
        self.assertTrue(probes.through_clearance(sample, [0]*3, [0,0,1], .3)["pass_"])
        sample.hulls = [("cap", g.ellipsoid((.6, .6, .2)))]
        self.assertFalse(probes.through_clearance(sample, [0]*3, [0,0,1], .3)["pass_"])

    def test_strategies(self):
        for strategy in sampling.STRATEGIES:
            plans = sampling.make_plan(PARAMETER_SPACE, strategy, 24, 20)
            self.assertEqual(len(plans), 24)
            self.assertEqual(plans, sampling.make_plan(PARAMETER_SPACE, strategy, 24, 20))
            if strategy == "pairwise":
                self.assertEqual(sampling.pair_stats(PARAMETER_SPACE, plans)["ratio"], 1)
            if strategy == "boundary":
                self.assertEqual([r["length"] for r in plans[:2]], [.15, .30])
            if strategy == "stratified":
                self.assertEqual(sum(p["style"] == "box_ring" for p in plans), 12)

    def test_reference_status(self):
        plan = evidence.load("examples/reference-plan.demo.json")
        row = dict(metadata={"parameters":{"style":"open_jaw"}}, meshes={"jaw":"obj"}, passed=False)
        status = evidence.compare(plan, [row])["statuses"]
        self.assertEqual(status["unsupported"], ["adjustable"])
        self.assertEqual(status["filtered"], ["jaw"])
        self.assertEqual(status["unsampled"], ["ring"])

    def test_duplicate_scale_and_structure(self):
        from asset_loop import diversity
        def descriptor(scale, parts=1):
            sample = SimpleNamespace(parts={str(i): g.rounded_box((scale,scale,scale), .1*scale)
                                            for i in range(parts)}, joints=[], links={}, finishes={})
            return diversity.describe(sample)
        rows = [("one", descriptor(1)), ("two", descriptor(1)), ("big", descriptor(2)),
                ("different", descriptor(1, 2))]
        summary = diversity.report(rows)
        self.assertEqual(summary["duplicate_ids"], ["one", "two"])
        self.assertEqual(summary["scale_only_variants"], 1)
        self.assertEqual(summary["near_duplicate_rate"], .5)

    def test_cli(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            cmd = [sys.executable, "-m", "asset_loop", "eval", "--backend", "geometry_only",
                   "--generator", "examples/variant_tool.py", "--out", tmp, "--count", "4",
                   "--sampling", "stratified", "--diversity", "--reference-plan", "examples/reference-plan.demo.json"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["passed"], 4)
            feedback = json.loads((Path(tmp)/"feedback.json").read_text())
            self.assertEqual(feedback["diversity"]["compared_pairs"], 6)
            self.assertEqual(feedback["reference_coverage"]["statuses"]["observed"], ["jaw","ring"])
            self.assertTrue(feedback["planned_pairs"]["covered"])
