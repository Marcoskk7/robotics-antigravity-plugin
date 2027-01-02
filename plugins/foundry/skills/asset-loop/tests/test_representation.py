import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from asset_loop.backends.base import Sample
from asset_loop.backends.geometry_backend import GeometryBackend
from asset_loop.sdk import assemblies, box, finish
from asset_loop.quality import load_ir


def fixture():
    parts = {"case": box((.1, .1, .1)), "core": box((.02, .02, .02)),
             "label": box((.03, .01, .0004), (0, 0, .0501))}
    return dict(parts=parts, finishes={p: finish("plastic", density_kg_m3=2000 if p == "core" else 1000)
                                      for p in parts},
                roles={"label": "decoration", "core": "accessory"}, collision_parent={"core": "case"})


def sample(ir, path=None):
    return Sample(SimpleNamespace(build=lambda seed: ir), path, "geometry_only",
                  {"seed": 7, "group": "assets", "id": "example"}, False)


class RepresentationTests(unittest.TestCase):
    def test_visual_mass_collision(self):
        with TemporaryDirectory() as tmp:
            s = sample(fixture(), Path(tmp))
            GeometryBackend().evaluate(s)
            self.assertEqual(len(s.row["meshes"]), 3)
            self.assertEqual(list(s.collision_parts), ["case"])
            self.assertEqual(list(s.mass_parts), ["core", "case"])
            self.assertAlmostEqual(s.props["mass"], 1.008, places=5)
            self.assertTrue(s.row["mass_properties_valid"]["pass_"])

    def test_unsafe_exclusions(self):
        for key, displacement in (("core", .045), ("label", .01)):
            ir = fixture()
            ir["parts"][key].apply_translation([0, 0, displacement])
            with self.assertRaises(ValueError):
                load_ir(sample(ir))
        for change in ("density", "thickness", "contact", "site"):
            ir = fixture()
            if change == "density":
                ir["finishes"]["label"]["density_kg_m3"] = 200000
            elif change == "thickness":
                ir["parts"]["label"] = box((.01, .01, .01))
            elif change == "contact":
                ir["finishes"]["core"]["friction"][0] = 3
            else:
                ir["sites"] = {"pick": {"part": "label", "pos": [0, 0, 0]}}
            with self.assertRaises(ValueError):
                load_ir(sample(ir))

    def test_kits(self):
        for fn in (assemblies.handle_with_mounts, assemblies.wheel_assembly, assemblies.telescopic_rail,
                   assemblies.framed_panel, assemblies.drawer_assembly, assemblies.control_panel,
                   assemblies.support_feet):
            parts = fn()
            self.assertTrue(parts and all(m.is_volume for m in parts.values()), fn.__name__)

    def test_link_mass(self):
        ir = fixture()
        ir["parts"]["lid"] = box((.1, .1, .01), (0, 0, .056))
        ir["finishes"]["lid"] = finish("plastic")
        ir.update(links={"case": ["case", "label", "core"], "lid": ["lid"]},
                  joints=[dict(name="lift", parent="case", child="lid", type="slide",
                               axis=[0, 0, 1], origin=[0, 0, 0], range=[0, .01])])
        s = sample(ir)
        load_ir(s)
        self.assertAlmostEqual(s.link_props["case"]["mass"], 1.008, places=5)
        ir["collision_parent"]["core"] = "lid"
        with self.assertRaisesRegex(ValueError, "share its link"):
            load_ir(sample(ir))

    def test_first_visual_can_be_a_label(self):
        ir = fixture()
        ir["parts"] = dict(reversed(list(ir["parts"].items())))
        s = sample(ir)
        load_ir(s)
        self.assertEqual(set(s.link_props), {"case"})
        self.assertAlmostEqual(s.props["mass"], 1.008, places=5)
