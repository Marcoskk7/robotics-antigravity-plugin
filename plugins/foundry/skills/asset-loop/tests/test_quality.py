import unittest

import trimesh

from asset_loop import probes, quality, mass


class MassTests(unittest.TestCase):
    def test_union_does_not_double_count_overlap(self):
        a = trimesh.creation.box()
        b = a.copy().apply_translation([.5, 0, 0])
        props = mass.integrate({"a": a, "b": b}, {k: {"density_kg_m3": 2.} for k in "ab"})
        self.assertAlmostEqual(props["volume"], 1.5, places=6)
        self.assertAlmostEqual(props["mass"], 3., places=6)

    def test_solid_box_is_not_an_open_vessel(self):
        self.assertFalse(probes.check_cavity(trimesh.creation.box())["pass_"])

    def test_site_axes(self):
        for site in ({"pos": [0, 1]}, {"pos": [0, 0, float("nan")]},
                     {"pos": [0, 0, 0], "xyaxes": [1, 0, 0, 1, 0, 0]}):
            with self.assertRaises(ValueError):
                quality.validate_sites({"tool": site})

    def test_convex_budget(self):
        hulls = quality.collision_hulls({"ball": trimesh.creation.icosphere()})
        self.assertLessEqual(len(hulls[0][1].vertices), 32)

    def test_many_parts_share_contact_budget(self):
        parts = {f"box {i}": trimesh.creation.box().apply_translation([i, 0, 0])
                 for i in range(33)}
        f = dict(density_kg_m3=1000, friction=[.6, .005, .0001], solref=[.01, 1],
                 solimp=[.95, .99, .001, .5, 2])
        hulls = quality.collision_hulls(parts, {k: f for k in parts})
        self.assertEqual(len(hulls), 1)
        self.assertAlmostEqual(hulls[0][1].volume, 33.)

    def test_custom_probes_add_checks(self):
        from types import SimpleNamespace
        sample = SimpleNamespace(parts={"solid": trimesh.creation.box()}, profile="rigid_general",
                                 probes=("cavity:solid",), model=None, hulls=None)
        self.assertFalse(probes.evaluate(sample)["pass_"])
