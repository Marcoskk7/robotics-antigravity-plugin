"""Offline tests for the SimReady USD -> MJCF converter.

Each test authors a tiny SimReady-shaped package with usd-core (no network):
``<root>/.metadata/com.nvidia.simready.root_usds.json`` pointing at
``simready_usd/asset.usd``, one rigid-body Xform holding a unit-cube mesh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simready_assets import convert_simready_to_mjcf  # noqa: E402

CUBE_POINTS = [(x, y, z) for z in (0, 0.1) for y in (-0.05, 0.05) for x in (-0.05, 0.05)]
CUBE_FACES = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
INERTIA = (2e-4, 2e-4, 3e-4)


def _add_mesh(stage: Usd.Stage, path: str, offset: float = 0.0) -> Usd.Prim:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(x + offset, y, z) for x, y, z in CUBE_POINTS])
    mesh.CreateFaceVertexCountsAttr([4] * len(CUBE_FACES))
    mesh.CreateFaceVertexIndicesAttr([i for face in CUBE_FACES for i in face])
    return mesh.GetPrim()


def _set_mass(prim: Usd.Prim, mass: float) -> None:
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.05))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA))
    api.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))


def make_package(
    tmp_path: Path,
    *,
    body_mass: float | None = None,
    mesh_mass: float | None = None,
    extra_mesh: bool = False,
    body_mass_api_unauthored: bool = False,
    body_translate: tuple[float, float, float] | None = None,
) -> Path:
    root = tmp_path / "pkg"
    usd_dir = root / "simready_usd"
    usd_dir.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(usd_dir / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/RootNode").GetPrim())
    body = UsdGeom.Xform.Define(stage, "/RootNode/Geometry/obj_00").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    if body_translate is not None:
        UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(*body_translate))
    if body_mass_api_unauthored:
        UsdPhysics.MassAPI.Apply(body)
    mesh = _add_mesh(stage, "/RootNode/Geometry/obj_00/mesh_00")
    if body_mass is not None:
        _set_mass(body, body_mass)
    if mesh_mass is not None:
        _set_mass(mesh, mesh_mass)
    if extra_mesh:
        _add_mesh(stage, "/RootNode/Geometry/obj_00/mesh_01", offset=0.2)
    stage.GetRootLayer().Save()
    (root / ".metadata").mkdir()
    (root / ".metadata/com.nvidia.simready.root_usds.json").write_text(
        json.dumps({"format_version": "1.0", "entries": ["simready_usd/asset.usd"]})
    )
    return root


def _load_body_mass(out_dir: Path) -> float:
    model = mujoco.MjModel.from_xml_path(str(out_dir / "model.xml"))
    return float(model.body_mass[model.body("obj").id])


def test_body_level_mass(tmp_path):
    report = convert_simready_to_mjcf(make_package(tmp_path, body_mass=0.25), tmp_path / "out", body_name="obj")
    props = json.loads((tmp_path / "out/properties.json").read_text())
    assert report["physics_mass"] == pytest.approx(0.25)
    assert props["mass_source_prim"] == "/RootNode/Geometry/obj_00"
    assert props["rigid_body_prim"] == "/RootNode/Geometry/obj_00"
    assert _load_body_mass(tmp_path / "out") == pytest.approx(0.25)


def test_mesh_level_mass_fallback(tmp_path):
    report = convert_simready_to_mjcf(make_package(tmp_path, mesh_mass=0.16), tmp_path / "out", body_name="obj")
    props = json.loads((tmp_path / "out/properties.json").read_text())
    assert report["physics_mass"] == pytest.approx(0.16)
    assert props["mass_source_prim"] == "/RootNode/Geometry/obj_00/mesh_00"
    assert props["rigid_body_prim"] == "/RootNode/Geometry/obj_00"
    np.testing.assert_allclose(props["inertia_kg_m2"], INERTIA, rtol=1e-6)
    assert _load_body_mass(tmp_path / "out") == pytest.approx(0.16)


def test_body_mass_wins_over_mesh_mass(tmp_path):
    package = make_package(tmp_path, body_mass=0.25, mesh_mass=0.99)
    report = convert_simready_to_mjcf(package, tmp_path / "out", body_name="obj")
    assert report["physics_mass"] == pytest.approx(0.25)


def test_no_mass_anywhere_raises(tmp_path):
    with pytest.raises(ValueError, match="no authored physics:mass"):
        convert_simready_to_mjcf(make_package(tmp_path), tmp_path / "out", body_name="obj")


def test_unauthored_body_mass_api_falls_back_to_mesh(tmp_path):
    # MassAPI applied without physics:mass resolves to the schema fallback 0.0.
    package = make_package(tmp_path, mesh_mass=0.16, body_mass_api_unauthored=True)
    report = convert_simready_to_mjcf(package, tmp_path / "out", body_name="obj")
    assert report["physics_mass"] == pytest.approx(0.16)


def test_unauthored_mass_everywhere_raises(tmp_path):
    with pytest.raises(ValueError, match="no authored physics:mass"):
        convert_simready_to_mjcf(
            make_package(tmp_path, body_mass_api_unauthored=True), tmp_path / "out", body_name="obj"
        )


def test_translated_body_keeps_com_on_geometry(tmp_path):
    # Mesh-level CoM (0, 0, 0.05) is the cube center; after centering it must be ~0.
    package = make_package(tmp_path, mesh_mass=0.16, body_translate=(0.3, -0.2, 0.7))
    report = convert_simready_to_mjcf(package, tmp_path / "out", body_name="obj")
    np.testing.assert_allclose(report["physics_com"], [0, 0, 0], atol=1e-6)


def test_multiple_meshes_raise(tmp_path):
    package = make_package(tmp_path, body_mass=0.25, extra_mesh=True)
    with pytest.raises(RuntimeError, match="mesh_00.*mesh_01"):
        convert_simready_to_mjcf(package, tmp_path / "out", body_name="obj")


def test_accepts_simready_usd_subdir(tmp_path):
    package = make_package(tmp_path, body_mass=0.25)
    report = convert_simready_to_mjcf(package / "simready_usd", tmp_path / "out", body_name="obj")
    assert report["physics_mass"] == pytest.approx(0.25)
    assert report["source_usd"] == str(package)
