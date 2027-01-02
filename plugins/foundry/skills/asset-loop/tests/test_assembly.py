import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from pxr import Usd, UsdShade

from asset_loop import assembly, probes, usd_export
from asset_loop.backends.base import Sample
from asset_loop.backends.geometry_backend import GeometryBackend
from examples import mug


class AssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        row = dict(group="assets", id="test", seed=311)
        sample = cls.sample = Sample(mug, cls.root, "dual", row, False, "handled_vessel")
        GeometryBackend().evaluate(sample)
        cls.parts = tuple(sample.parts.values())
        cls.usd_parts = {sample.meta["part_ids"][k]: v for k, v in sample.parts.items()}
        cls.finishes = {sample.meta["part_ids"][k]: v for k, v in sample.finishes.items()}
        cls.count = len(sample.hulls)
        cls.asset, cls.scene = assembly.split_asset(sample)

    def test_fixed_asset_and_semantics(self):
        model = mujoco.MjModel.from_xml_path(str(self.asset))
        self.assertEqual((model.njnt, model.ncam, model.nlight), (0, 0, 0))
        self.assertIsNone(ET.parse(self.asset).find("option"))
        self.assertTrue(1 <= self.count <= 32)
        meta = json.loads(self.asset.with_name("metadata.json").read_text())
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(len(meta["sites"]), 4)
        for site in meta["sites"].values():
            np.testing.assert_allclose(data.site(site["name"]).xpos, site["pos"], atol=1e-8)

    def test_mjspec_attach(self):
        parent = mujoco.MjSpec()
        children = []
        for i in range(2):
            child = mujoco.MjSpec.from_file(str(self.asset))
            children.append(child)
            child.meshdir = str(self.asset.parent)
            child.worldbody.first_body().add_freejoint()
            frame = parent.worldbody.add_frame(pos=[0, i * .2, 0])
            parent.attach(child, prefix=f"cup{i}_", frame=frame)
        model = parent.compile()
        self.assertEqual((model.nbody, model.njnt, model.nsite), (3, 2, 8))

    def test_two_instances_collide(self):
        width = float(self.parts[0].extents[1])
        path = assembly.build_scene(self.asset, self.root / "pair.xml", [
            dict(prefix="left_", pos=(0, 0, .1), free=True),
            dict(prefix="right_", pos=(0, width - .002, .1), free=True)])
        model = mujoco.MjModel.from_xml_path(str(path))
        self.assertEqual(model.njnt, 2)
        ids = np.flatnonzero(model.geom_group == 3)
        self.assertEqual(len(ids), 2 * self.count)
        self.assertTrue(np.all(model.geom_condim[ids] == 6))
        self.assertEqual(model.geom("floor").condim[0], 3)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertTrue(any(c.dim == 6 and set(model.geom_bodyid[c.geom]) == {1, 2}
                            for c in data.contact))

    def test_blocked_opening(self):
        tree = ET.parse(self.scene)
        center = self.parts[1].centroid
        ET.SubElement(tree.find("worldbody/body"), "geom", type="box",
                      pos=assembly.fmt(center), size=".06 .01 .06", group="3", mass="0")
        path = self.scene.with_name("blocked.xml")
        tree.write(path)
        model = mujoco.MjModel.from_xml_path(str(path))
        alpha = model.geom_rgba.copy()
        from dataclasses import replace
        self.assertFalse(probes.evaluate(replace(self.sample, model=model))["results"]["through_hole"]["pass_"])
        np.testing.assert_array_equal(model.geom_rgba, alpha)

    def test_outer_grasp_and_axes(self):
        bars = [trimesh.creation.box(extents=[.004, .006, .10]) for _ in range(2)]
        for bar, x in zip(bars, (.04, .08)):
            bar.apply_translation([x, 0, 0])
        point = assembly.outer_grasp(trimesh.util.concatenate(bars), np.zeros(3),
                                     np.array([1., 0., 0.]))
        np.testing.assert_allclose(point, [.08, 0., 0.])
        meta = json.loads(self.asset.with_name("metadata.json").read_text())
        model = mujoco.MjModel.from_xml_path(str(self.asset))
        site = model.site(meta["sites"]["handle_grasp_axis"]["name"])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, site.quat)
        np.testing.assert_allclose(rotation.reshape(3, 3).T[:2].ravel(),
                                   meta["handle_grasp_axes"], atol=1e-7)

    def test_prefixed_usd(self):
        import shutil
        folder = self.root / "relocated"
        shutil.copytree(self.asset.parent, folder, ignore=shutil.ignore_patterns("*.usdc"))
        asset = folder / "asset.xml"
        tree = ET.parse(asset)
        for i, geom in enumerate(tree.findall("worldbody/body/geom")):
            geom.set("name", f"part-{i}")
        tree.write(asset)
        model = mujoco.MjModel.from_xml_path(str(asset))
        path, count = usd_export.export(asset, model, self.usd_parts, self.finishes)
        self.assertEqual(count, self.count)
        self.assertTrue(usd_export.validate(path)["pass_"])

    def test_pbr_round_trip(self):
        model = mujoco.MjModel.from_xml_path(str(self.scene))
        path, n = usd_export.export(self.scene, model, self.usd_parts, self.finishes)
        self.assertEqual(n, self.count)
        stage = Usd.Stage.Open(str(path))
        for part in self.usd_parts:
            mat = model.material(part + "_finish").id
            shader = UsdShade.Shader.Get(stage, f"/Asset/Looks/{part}/Surface")
            for key in ("metallic", "roughness"):
                self.assertAlmostEqual(shader.GetInput(key).Get(), getattr(model, "mat_" + key)[mat])
