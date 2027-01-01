import sys
import types
import unittest
from unittest import mock

import numpy as np
import trimesh

from asset_loop import primitive_collision, quality
from asset_loop.sdk import geometry

PROFILE = [(0, 0), (.05, 0), (.05, .1), (.045, .1), (.045, .005), (0, .005)]
PATH = [(0, 0, 0), (.03, 0, .02), (.04, 0, .05), (.03, 0, .08), (0, 0, .1)]
CIRCLE = [(.006 * np.cos(t), .006 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]


def fake_coacd(run):
    return types.SimpleNamespace(set_log_level=lambda *_: None, Mesh=lambda v, f: (v, f),
                                 run_coacd=mock.Mock(side_effect=run))


def signature(mesh):
    return mesh.vertices.copy(), mesh.faces.copy()


class PrimitiveCollisionTest(unittest.TestCase):
    def setUp(self):
        self.vessels = [geometry.lathe(PROFILE), geometry.shell(
            [(0, 0), (.05, 0), (.05, .1)], [(0, .005), (.045, .005), (.045, .1)])]
        self.handles = [geometry.tube(PATH, .006), geometry.sweep(CIRCLE, PATH)]

    def check_chunks(self, mesh, limit):
        plan = primitive_collision.plan(mesh)
        self.assertIsNotNone(plan)
        chunks = plan.chunks(limit)
        self.assertIsInstance(chunks, list)
        self.assertTrue(1 <= len(chunks) <= limit)
        for chunk in chunks:
            chunk = np.asarray(chunk)
            self.assertEqual(chunk.ndim, 2)
            self.assertEqual(chunk.shape[1], 3)
            self.assertGreaterEqual(len(chunk), 4)
            self.assertTrue(np.isfinite(chunk).all())
            self.assertTrue((chunk >= mesh.bounds[0] - 1e-6).all() and (chunk <= mesh.bounds[1] + 1e-6).all())
        return chunks

    def test_vessels_and_handles_are_tagged(self):
        for mesh in self.vessels + self.handles:
            for limit in (8, 16, 25):
                self.check_chunks(mesh, limit)

    def test_open_floor_and_rim(self):
        for segments in (12, 32, 40):
            mesh = geometry.lathe(PROFILE, segments=segments)
            routes = {}
            hulls = quality.collision_hulls({"v": mesh}, routes=routes)
            self.assertEqual(routes["v"]["method"], "lathe")
            self.assertAlmostEqual(hulls[0][1].bounds[1, 2], .005)
            for _, wall in hulls[1:]:
                self.assertAlmostEqual(wall.bounds[0, 2], .005)
                self.assertAlmostEqual(wall.bounds[1, 2], .1)
                radial = wall.vertices[:, :2]
                direction = radial.mean(0)
                self.assertGreater((radial @ direction).min() / np.linalg.norm(direction), .040)
            self.assertIsNone(primitive_collision.plan(mesh.copy().apply_scale(1.2)))

    def test_unknown_mesh_has_no_plan(self):
        self.assertIsNone(primitive_collision.plan(trimesh.creation.icosphere()))

    def test_translation_copy_keeps_plan(self):
        offset = np.array([1., 2., 3.])
        for mesh in self.vessels + self.handles:
            moved = geometry.attach(mesh, (0, 0, 0), offset)
            base = np.vstack(self.check_chunks(mesh, 8))
            shifted = np.vstack(self.check_chunks(moved, 8))
            np.testing.assert_allclose(shifted.min(0), base.min(0) + offset, atol=1e-6)
            np.testing.assert_allclose(shifted.max(0), base.max(0) + offset, atol=1e-6)

    def test_edit_makes_plan_stale_and_falls_back(self):
        edited = self.vessels[0].copy()
        edited.vertices[:, 0] += .002 * np.sin(edited.vertices[:, 2] * 50)
        self.assertIsNone(primitive_collision.plan(edited))
        coacd = fake_coacd(lambda source, **_: [(trimesh.convex.convex_hull(source[0]).vertices, None)])
        with mock.patch.dict(sys.modules, coacd=coacd):
            hulls = quality.collision_hulls(dict(body=edited))
        self.assertTrue(coacd.run_coacd.called)
        self.assertTrue(hulls)

    def test_auto_route_skips_coacd_within_budget(self):
        boxes = {f"box{i}": trimesh.creation.box((.01, .01, .01)).apply_translation((i, 0, 0)) for i in range(6)}
        cases = [dict(body=self.vessels[0], handle=self.handles[0]),
                 dict(body=self.vessels[1], handle=self.handles[1], **boxes)]
        for parts in cases:
            before = {k: signature(m) for k, m in parts.items()}
            coacd = fake_coacd(RuntimeError("CoACD must not run"))
            with mock.patch.dict(sys.modules, coacd=coacd):
                hulls = quality.collision_hulls(parts)
            coacd.run_coacd.assert_not_called()
            self.assertLessEqual(len(hulls), 32)
            self.assertEqual({name for name, _ in hulls}, set(parts))
            for _, hull in hulls:
                self.assertTrue(hull.is_volume)
                self.assertLessEqual(len(hull.vertices), 32)
            for name, (vertices, faces) in before.items():
                np.testing.assert_array_equal(parts[name].vertices, vertices)
                np.testing.assert_array_equal(parts[name].faces, faces)
                if name in ("body", "handle"):
                    self.assertIsNotNone(primitive_collision.plan(parts[name]))


if __name__ == "__main__":
    unittest.main()