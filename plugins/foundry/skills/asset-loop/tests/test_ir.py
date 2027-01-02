import unittest

import numpy as np
import trimesh

from asset_loop.mass import integrate, principal
from asset_loop.probes import check_part_attachment


def box(extents, center, rotation=None):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    if rotation is not None:
        transform = np.eye(4)
        transform[:3, :3] = rotation
        mesh.apply_transform(transform)
    return mesh


def box_inertia(mass, extents):
    a, b, c = extents
    return np.diag([b * b + c * c, a * a + c * c, a * a + b * b]) * mass / 12.0


def shifted(inertia, mass, offset):
    offset = np.asarray(offset, float)
    return inertia + mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


def rotation_matrix():
    return trimesh.transformations.rotation_matrix(0.7, [1.0, 2.0, 3.0])[:3, :3]


class MassTests(unittest.TestCase):
    rho_a = 1000.0
    rho_b = 3000.0
    ext_a = (2.0, 1.0, 0.5)
    ext_b = (1.0, 1.0, 0.5)
    ctr_b = (1.0, 0.0, 0.0)

    def analytic(self):
        mass_a = self.rho_a * np.prod(self.ext_a)
        ext_excl = (0.5, 1.0, 0.5)
        ctr_excl = np.array([1.25, 0.0, 0.0])
        mass_b = self.rho_b * np.prod(ext_excl)
        mass = mass_a + mass_b
        com = (mass_a * np.zeros(3) + mass_b * ctr_excl) / mass
        inertia = shifted(box_inertia(mass_a, self.ext_a), mass_a, -com)
        inertia = inertia + shifted(box_inertia(mass_b, ext_excl), mass_b, ctr_excl - com)
        volume = np.prod(self.ext_a) + np.prod(ext_excl)
        return mass, com, inertia, volume

    def assemble(self, rotation=None):
        parts = {
            "body": box(self.ext_a, (0.0, 0.0, 0.0), rotation),
            "cap": box(self.ext_b, self.ctr_b, rotation),
        }
        finishes = {"body": {"density_kg_m3": self.rho_a}, "cap": {"density_kg_m3": self.rho_b}}
        return parts, finishes

    def test_overlap_owned_by_earlier_part(self):
        mass, com, inertia, volume = self.analytic()
        props = integrate(*self.assemble())
        np.testing.assert_allclose(props["mass"], mass, rtol=2e-3)
        np.testing.assert_allclose(props["volume"], volume, rtol=2e-3)
        np.testing.assert_allclose(props["center_mass"], com, rtol=2e-3, atol=1e-3)
        np.testing.assert_allclose(props["inertia"], inertia, rtol=5e-3, atol=1e-2 * np.abs(inertia).max())

    def test_order_matters(self):
        parts, finishes = self.assemble()
        swapped = {"cap": parts["cap"], "body": parts["body"]}
        mass_swapped = self.rho_b * np.prod(self.ext_b) + self.rho_a * 1.5 * 1.0 * 0.5
        props = integrate(swapped, finishes)
        np.testing.assert_allclose(props["mass"], mass_swapped, rtol=2e-3)

    def test_rotated_full_inertia_and_principal(self):
        rotation = rotation_matrix()
        mass, com, inertia, _ = self.analytic()
        expected = rotation @ inertia @ rotation.T
        props = integrate(*self.assemble(rotation))
        np.testing.assert_allclose(props["mass"], mass, rtol=2e-3)
        np.testing.assert_allclose(props["center_mass"], rotation @ com, atol=2e-3)
        tol = 1e-2 * np.abs(expected).max()
        np.testing.assert_allclose(props["inertia"], expected, atol=tol)
        self.assertGreater(np.abs(props["inertia"] - np.diag(np.diag(props["inertia"]))).max(), tol)

        moments, axes = principal(props)
        moments = np.asarray(moments, float)
        from scipy.spatial.transform import Rotation
        axes = Rotation.from_quat(np.roll(axes, -1)).as_matrix()
        analytic_moments = np.sort(np.diag(inertia))
        self.assertTrue(np.all(np.diff(analytic_moments) > 0.05 * analytic_moments.max()))
        np.testing.assert_allclose(np.sort(moments), analytic_moments, rtol=1e-2)
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(axes), 1.0, places=5)
        np.testing.assert_allclose(axes @ np.diag(moments) @ axes.T, props["inertia"], atol=tol)
        alignment = np.abs(axes.T @ rotation)
        np.testing.assert_allclose(np.sort(alignment.max(axis=1)), np.ones(3), atol=1e-2)
        np.testing.assert_allclose(alignment.sum(axis=0), np.ones(3), atol=5e-2)


class AttachmentTests(unittest.TestCase):
    def test_floating_boxes_fail(self):
        parts = {
            "base": box((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
            "float": box((1.0, 1.0, 1.0), (0.0, 0.0, 1.2)),
        }
        self.assertFalse(check_part_attachment(parts)["pass_"])

    def test_contacting_boxes_pass(self):
        parts = {
            "base": box((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
            "top": box((0.5, 0.5, 0.5), (0.0, 0.0, 0.75)),
        }
        self.assertTrue(check_part_attachment(parts)["pass_"])

    def test_overlapping_boxes_pass(self):
        parts = {
            "base": box((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
            "side": box((1.0, 1.0, 1.0), (0.9, 0.0, 0.0)),
        }
        self.assertTrue(check_part_attachment(parts)["pass_"])

    def test_one_floating_among_attached_fails(self):
        parts = {
            "base": box((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
            "top": box((0.5, 0.5, 0.5), (0.0, 0.0, 0.75)),
            "float": box((0.5, 0.5, 0.5), (3.0, 0.0, 0.0)),
        }
        self.assertFalse(check_part_attachment(parts)["pass_"])


if __name__ == "__main__":
    unittest.main()
