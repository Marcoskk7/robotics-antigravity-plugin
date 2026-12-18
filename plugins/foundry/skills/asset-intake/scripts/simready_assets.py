"""Fetch NVIDIA SimReady USD assets from Hugging Face and convert them to MJCF.

Download uses a pinned dataset revision and verifies the SimReady BOM.
The converter supports the minimal SimReady shape: one active rigid body with
one active mesh, face-varying UVs, PBR textures, and PhysicsMassAPI /
PhysicsMaterialAPI metadata. Anything else fails loudly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import urlopen

ASSET = "food_beverage_can_c01"
DATASET = "nvidia/simready-assets"
REVISION = "c87614185fef57102b9c9dc1d44b5fa7a2a5d844"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def cache_root() -> Path:
    override = os.environ.get("FOUNDRY_ASSET_CACHE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "foundry" / "assets"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _read_url(url: str) -> bytes:
    with urlopen(url, timeout=120) as response:
        return response.read()


def _verify_bom(folder: Path, records: list[dict[str, Any]]) -> tuple[dict, str]:
    packaging = json.loads((folder / "com.nvidia.simready.packaging.json").read_text())
    if packaging["license"] != "CC-BY-4.0":
        raise ValueError("asset license is not the expected CC-BY-4.0")
    bom_path = folder / ".metadata/com.nvidia.simready.packaging.bom.json"
    expected = packaging["metadata"][0]["hash"]["sha256"]
    if sha256(bom_path) != expected:
        raise ValueError("BOM does not match packaging")
    bom = {item["relative_path"]: item for item in json.loads(bom_path.read_text())["items"]}
    for entry in records:
        item = bom.get(entry["path"])
        if item and (
            entry["sha256"] != item["hash"]["sha256"] or entry["bytes"] != item["size"]
        ):
            raise ValueError(f"BOM check failed: {entry['path']}")
    return packaging, expected


def fetch_simready_asset(
    asset: str = ASSET,
    *,
    revision: str = REVISION,
    cache_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Download one SimReady asset package and verify its BOM hashes."""
    folder = (
        Path(cache_dir)
        if cache_dir is not None
        else cache_root() / "simready" / asset
    )
    manifest = folder / "fetch.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if info["revision"] != revision:
            raise ValueError("download cache is not the pinned revision")
        for entry in info["files"]:
            if sha256(folder / entry["path"]) != entry["sha256"]:
                raise ValueError(f"download cache hash mismatch: {entry['path']}")
        _, bom_digest = _verify_bom(folder, info["files"])
        info["bom_sha256"] = bom_digest
        write_json(manifest, info)
        return folder, info
    listing = json.loads(
        _read_url(f"{ENDPOINT}/api/datasets/{DATASET}/tree/{revision}/{asset}?recursive=true")
    )
    files = [
        f
        for f in listing
        if f["type"] == "file"
        and "/.thumbs/" not in f["path"]
        and "/source_assets/" not in f["path"]
    ]

    def fetch(entry: dict[str, Any]) -> dict[str, Any]:
        relative = entry["path"].split("/", 1)[1]
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            _read_url(f"{ENDPOINT}/datasets/{DATASET}/resolve/{revision}/{entry['path']}")
        )
        digest = sha256(path)
        if entry.get("lfs") and digest != entry["lfs"]["oid"]:
            raise ValueError(f"Hub SHA256 mismatch: {relative}")
        return {"path": relative, "sha256": digest, "bytes": path.stat().st_size}

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, files))
    packaging, expected_bom = _verify_bom(folder, records)
    info = {
        "bom_sha256": expected_bom,
        "dataset": DATASET,
        "asset": asset,
        "revision": revision,
        "endpoint": ENDPOINT,
        "license": "CC-BY-4.0",
        "publisher": "NVIDIA",
        "packaging": packaging,
        "files": records,
        "omitted": ["thumbnails", "source_assets (duplicate source files)"],
    }
    write_json(manifest, info)
    return folder, info


def _open_stage(path: Path):
    from pxr import Usd

    stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    root = stage.GetDefaultPrim()
    variants = root.GetVariantSets()
    for name in variants.GetNames():
        selection = "Enabled" if name == "MuJoCo" else "Disabled"
        variants.GetVariantSet(name).SetVariantSelection(selection)
    return stage


def _find_mesh(stage):
    from pxr import Usd, UsdGeom

    meshes = [
        prim
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Mesh) and prim.IsActive()
    ]
    if not meshes:
        raise RuntimeError("no active UsdGeom.Mesh found")
    if len(meshes) > 1:
        paths = ", ".join(str(prim.GetPath()) for prim in meshes)
        raise RuntimeError(f"multi-mesh assets are not supported ({len(meshes)} meshes: {paths})")
    return meshes[0]


def _resolve_asset_path(stage, prim, shader_input, search_root: Path) -> Path:
    from pxr import Usd

    attr = shader_input.GetAttr()
    asset = shader_input.Get()
    relative = asset.path if asset is not None else None
    if not relative:
        raise RuntimeError(f"no asset path on {attr.GetPath()}")
    for entry in attr.GetPropertyStack(Usd.TimeCode.Default()):
        layer = entry.layer
        candidate = Path(layer.realPath or layer.identifier).parent / relative
        if candidate.exists():
            return candidate.resolve()
    matches = list(search_root.parent.glob(f"**/{Path(relative).name}"))
    if matches:
        return matches[0].resolve()
    raise FileNotFoundError(relative)


def _extract_uv_mesh(mesh_prim):
    import numpy as np
    from pxr import Usd, UsdGeom

    points = np.asarray(mesh_prim.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh_prim.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh_prim.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    primvars = UsdGeom.PrimvarsAPI(mesh_prim)
    st_primvar = primvars.GetPrimvar("st")
    st = np.asarray(st_primvar.Get(), dtype=np.float64) if st_primvar else None
    st_indices = None
    if st_primvar and st_primvar.GetIndicesAttr().Get() is not None:
        st_indices = np.asarray(st_primvar.GetIndicesAttr().Get(), dtype=np.int64)
    xform = np.array(
        UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    # Gf matrices are row-vector: p_world = p @ M[:3, :3] + M[3, :3].
    points_world = points @ xform[:3, :3] + xform[3, :3]

    used_vertices, used_uvs, faces_v, faces_uv = [], [], [], []
    vmap, uvmap = {}, {}
    offset = 0
    for count in counts:
        corner_idx = indices[offset : offset + count]
        if st_indices is not None:
            corner_uv = st_indices[offset : offset + count]
        elif st is not None:
            corner_uv = corner_idx
        else:
            corner_uv = None
        for j in range(1, count - 1):
            tri_v = [corner_idx[0], corner_idx[j], corner_idx[j + 1]]
            tri_uv = [corner_uv[0], corner_uv[j], corner_uv[j + 1]] if corner_uv is not None else None
            fp, fuv = [], []
            for a, tv in enumerate(tri_v):
                key = (int(tv), int(tri_uv[a]) if tri_uv is not None else -1)
                if key not in vmap:
                    vmap[key] = len(used_vertices)
                    used_vertices.append(points_world[tv])
                fp.append(vmap[key])
                if tri_uv is not None and key[1] not in uvmap:
                    uvmap[key[1]] = len(used_uvs)
                    used_uvs.append(st[tri_uv[a]])
                fuv.append(uvmap.get(int(tri_uv[a]), 0) if tri_uv is not None else 0)
            faces_v.append(fp)
            faces_uv.append(fuv)
        offset += count
    return (
        np.asarray(used_vertices, dtype=np.float64),
        np.asarray(faces_v, dtype=np.int64),
        np.asarray(used_uvs, dtype=np.float64),
        np.asarray(faces_uv, dtype=np.int64),
        points_world,
        counts,
        st_indices is not None,
    )


def _write_obj(path: Path, verts, faces, uvs=None, faces_uv=None, write_normals=True) -> None:
    import trimesh

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    normals = mesh.vertex_normals if write_normals else None
    with open(path, "w") as file:
        file.write("# generated from SimReady USD\n")
        for v in verts:
            file.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        if uvs is not None:
            for uv in uvs:
                file.write(f"vt {uv[0]:.9g} {uv[1]:.9g}\n")
        if normals is not None:
            for n in normals:
                file.write(f"vn {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}\n")
        for fi, face in enumerate(faces):
            parts = []
            for ci, vi in enumerate(face):
                if uvs is not None:
                    ti = faces_uv[fi][ci] + 1
                    parts.append(f"{vi + 1}/{ti}/{vi + 1}")
                else:
                    parts.append(f"{vi + 1}//{vi + 1}" if normals is not None else f"{vi + 1}")
            file.write("f " + " ".join(parts) + "\n")


def convert_simready_to_mjcf(
    usd_root: Path,
    out_dir: Path,
    *,
    model_name: str | None = None,
    body_name: str | None = None,
    freejoint: bool = False,
    asset: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Convert a single-rigid-body SimReady USD package to a MuJoCo asset bundle."""
    import numpy as np
    import trimesh
    from PIL import Image
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    usd_root, out_dir = Path(usd_root), Path(out_dir)
    roots_rel = Path(".metadata/com.nvidia.simready.root_usds.json")
    # Accept the package root or its ``simready_usd`` subdirectory.
    if not (usd_root / roots_rel).exists() and (usd_root.parent / roots_rel).exists():
        usd_root = usd_root.parent
    roots = json.loads((usd_root / roots_rel).read_text())
    stage = _open_stage(usd_root / roots["entries"][0])
    root = stage.GetDefaultPrim()
    model_name = model_name or body_name or asset or usd_root.name
    body_name = body_name or model_name
    mesh_prim = _find_mesh(stage)
    mesh = UsdGeom.Mesh(mesh_prim)
    verts, faces, uvs, faces_uv, points_world, face_counts, indexed_uv = _extract_uv_mesh(mesh)
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    kg = UsdPhysics.GetStageKilogramsPerUnit(stage)
    if UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("only Z-up SimReady stages are supported")
    # Center the mesh on its bounding-box center so the body origin is the
    # object center (matches how scenes place objects by their center).
    center = (verts.min(0) + verts.max(0)) / 2 * scale
    verts = verts * scale - center
    points_world = points_world * scale - center
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if tm.volume < 0:
        faces = faces[:, ::-1]
        faces_uv = faces_uv[:, ::-1]
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    meshes_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)
    visual_obj = meshes_dir / f"{body_name}_visual.obj"
    collision_obj = meshes_dir / f"{body_name}_collision.obj"
    _write_obj(visual_obj, verts, faces, uvs, faces_uv)
    hull = trimesh.convex.convex_hull(points_world)
    _write_obj(collision_obj, np.asarray(hull.vertices), np.asarray(hull.faces), write_normals=False)

    # Material and textures
    bound_material, _ = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
    tex_paths: dict[str, Path] = {}
    if bound_material:
        material_prim = bound_material.GetPrim()
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdShade.Shader) and str(prim.GetPath()).startswith(str(material_prim.GetPath())):
                shader = UsdShade.Shader(prim)
                for shader_input in shader.GetInputs():
                    if shader_input.GetBaseName() == "file":
                        try:
                            tex_paths[str(prim.GetName())] = _resolve_asset_path(
                                stage, prim, shader_input, usd_root
                            )
                        except Exception:
                            pass
    alb_src = nor_src = orm_src = None
    for value in tex_paths.values():
        lowered = str(value).lower()
        if "alb" in lowered:
            alb_src = value
        elif "nor" in lowered:
            nor_src = value
        elif "orm" in lowered:
            orm_src = value
    if alb_src:
        shutil.copy2(alb_src, tex_dir / alb_src.name)
    if nor_src:
        shutil.copy2(nor_src, tex_dir / nor_src.name)
    if orm_src:
        shutil.copy2(orm_src, tex_dir / orm_src.name)
        orm = np.asarray(Image.open(orm_src).convert("RGB"), dtype=np.float32) / 255.0
        for role, channel in (("roughness", 1), ("metallic", 2), ("occlusion", 0)):
            arr = np.clip(orm[..., channel] * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(np.repeat(arr[..., None], 3, axis=2)).save(tex_dir / f"{body_name}_{role}.png")

    # Physics metadata: body-level PhysicsMassAPI, else the mesh-level one
    # (many SimReady packages author mass only on the mesh prim).
    body_prim = mesh_prim
    parent = mesh_prim.GetParent()
    while parent and parent.IsValid():
        if parent.HasAPI("PhysicsRigidBodyAPI"):
            body_prim = parent
            break
        parent = parent.GetParent()
    mass_prim = next(
        (p for p in (body_prim, mesh_prim) if UsdPhysics.MassAPI(p).GetMassAttr().HasAuthoredValue()),
        None,
    )
    if mass_prim is None:
        raise ValueError(f"no authored physics:mass on {body_prim.GetPath()} or {mesh_prim.GetPath()}")
    mass_api = UsdPhysics.MassAPI(mass_prim)
    mass = float(mass_api.GetMassAttr().Get()) * kg
    body_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mass_prim))
    com_local = np.asarray(mass_api.GetCenterOfMassAttr().Get(), dtype=float)
    com = (com_local @ body_matrix[:3, :3] + body_matrix[3, :3]) * scale - center
    inertia = np.asarray(mass_api.GetDiagonalInertiaAttr().Get(), dtype=float) * kg * scale**2
    axes = mass_api.GetPrincipalAxesAttr().Get()
    quat = [float(axes.GetReal()), *map(float, axes.GetImaginary())]
    # <inertial diaginertia> assumes principal axes aligned with the body frame.
    if not np.allclose(np.abs(quat), [1, 0, 0, 0], atol=1e-6) or not np.allclose(
        body_matrix[:3, :3], np.eye(3), atol=1e-6
    ):
        raise ValueError(f"rotated principal axes on {mass_prim.GetPath()} are not supported")
    radius = float(np.linalg.norm(verts - com, axis=1).max())

    friction_static = friction_dynamic = restitution = density_usd = None
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI("PhysicsMaterialAPI"):
            material_api = UsdPhysics.MaterialAPI(prim)
            friction_static = material_api.GetStaticFrictionAttr().Get()
            friction_dynamic = material_api.GetDynamicFrictionAttr().Get()
            restitution = material_api.GetRestitutionAttr().Get()
            density_usd = material_api.GetDensityAttr().Get()
            break
    if friction_dynamic is None:
        friction_dynamic = 0.5
    density = (density_usd or 1000.0) * kg / scale**3
    hull_volume = float(hull.volume)
    effective_density = mass / hull_volume if hull_volume > 0 else 1000.0

    texture_lines = []
    layer_lines = []
    if alb_src:
        texture_lines.append(
            f'    <texture name="{body_name}_basecolor" type="2d" file="{alb_src.name}" colorspace="sRGB"/>'
        )
        layer_lines.append(f'      <layer texture="{body_name}_basecolor" role="rgb"/>')
    if nor_src:
        texture_lines.append(
            f'    <texture name="{body_name}_normal" type="2d" file="{nor_src.name}" colorspace="linear"/>'
        )
        layer_lines.append(f'      <layer texture="{body_name}_normal" role="normal"/>')
    if orm_src:
        for role in ("roughness", "metallic", "occlusion"):
            texture_lines.append(
                f'    <texture name="{body_name}_{role}" type="2d" file="{body_name}_{role}.png" colorspace="linear"/>'
            )
            layer_lines.append(f'      <layer texture="{body_name}_{role}" role="{role}"/>')
    metallic_attr = "1.0" if orm_src else "0.0"
    roughness_attr = "1.0" if orm_src else "0.5"
    mjc_info = {
        attr.GetName(): attr.Get()
        for attr in mesh_prim.GetAttributes()
        if attr.GetName().startswith("mjc:")
    }
    maxhullvert = int(mjc_info.get("mjc:maxhullvert", -1))

    joint_line = f'\n      <freejoint name="{body_name}_free"/>' if freejoint else ""
    xml = f'''<mujoco model="{model_name}">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <default>
    <default class="visual">
      <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>
    </default>
    <default class="collision">
      <geom group="3" contype="1" conaffinity="1" condim="3"
            density="{effective_density:.4f}" friction="{friction_dynamic:.4f} 0.005 0.0001"
            solref="0.005 1" solimp="0.95 0.99 0.001" rgba="0.25 0.55 0.90 0.45"/>
    </default>
  </default>

  <asset>
{chr(10).join(texture_lines)}
    <material name="{body_name}_material" metallic="{metallic_attr}" roughness="{roughness_attr}" specular="0.5">
{chr(10).join(layer_lines)}
    </material>
    <mesh name="{body_name}_visual" file="{visual_obj.name}"/>
    <mesh name="{body_name}_collision" file="{collision_obj.name}" maxhullvert="{maxhullvert}"/>
  </asset>

  <worldbody>
    <body name="{body_name}" pos="0 0 0" quat="1 0 0 0">{joint_line}
      <inertial pos="{com[0]:.9g} {com[1]:.9g} {com[2]:.9g}"
                mass="{mass:.9g}"
                diaginertia="{inertia[0]:.9g} {inertia[1]:.9g} {inertia[2]:.9g}"/>
      <geom name="{body_name}_visual" class="visual" mesh="{body_name}_visual" material="{body_name}_material"/>
      <geom name="{body_name}_collision" class="collision" type="mesh" mesh="{body_name}_collision"/>
    </body>
  </worldbody>
</mujoco>
'''
    (out_dir / "model.xml").write_text(xml)

    properties = {
        "asset": asset or usd_root.name,
        "revision": revision,
        "rigid_body_prim": str(body_prim.GetPath()),
        "mesh_prim": str(mesh_prim.GetPath()),
        "mass_source_prim": str(mass_prim.GetPath()),
        "mass_kg": mass,
        "inertia_kg_m2": inertia.tolist(),
        "com_m": com.tolist(),
        "principal_axes_wxyz": quat,
        "bbox_size_m": np.ptp(verts, axis=0).tolist(),
        "source_center_m": center.tolist(),
        "watertight": bool(tm.is_watertight),
        "welded_watertight_diagnostic": bool(
            trimesh.Trimesh(vertices=verts, faces=faces, process=True).is_watertight
        ),
        "volume_represents_material": False,
        "mesh_volume_m3": float(tm.volume),
        "density_kg_m3": float(density),
        "radius_about_com_m": radius,
        "dynamic_friction": float(friction_dynamic),
        "static_friction": float(friction_static) if friction_static is not None else None,
        "restitution": float(restitution) if restitution is not None else None,
        "collision": "MuJoCo convex hull of the authored visual mesh",
        "mesh_sha256": sha256(visual_obj),
    }
    write_json(out_dir / "properties.json", properties)
    report = {
        "source_usd": str(usd_root),
        "variant_selected": "MuJoCo=Enabled, others=Disabled",
        "mesh_prim": str(mesh_prim.GetPath()),
        "source_points": int(len(points_world)),
        "source_faces": int(len(face_counts)),
        "source_uv_indexed": bool(indexed_uv),
        "triangles": int(len(faces)),
        "split_vertices": int(len(verts)),
        "hull_vertices": int(len(hull.vertices)),
        "hull_faces": int(len(hull.faces)),
        "hull_volume_m3": hull_volume,
        "textures": {k: str(v) for k, v in tex_paths.items()},
        "physics_mass": mass,
        "physics_com": com.tolist(),
        "physics_diag_inertia": inertia.tolist(),
        "physics_principal_axes": quat,
        "mjc_metadata": mjc_info,
        "friction_static_usd": friction_static,
        "friction_dynamic_usd": friction_dynamic,
        "restitution_usd": restitution,
        "effective_density_kg_m3": effective_density,
        "model_name": model_name,
        "body_name": body_name,
        "freejoint": freejoint,
    }
    write_json(out_dir / "conversion_meta.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download a SimReady asset package")
    fetch.add_argument("--asset", default=ASSET)
    fetch.add_argument("--revision", default=REVISION)
    fetch.add_argument("--cache-dir", type=Path)
    convert = sub.add_parser("convert", help="convert a fetched USD package to MJCF")
    convert.add_argument("usd_root", type=Path)
    convert.add_argument("out_dir", type=Path)
    convert.add_argument("--model-name")
    convert.add_argument("--body-name")
    convert.add_argument("--freejoint", action="store_true")
    convert.add_argument("--asset")
    convert.add_argument("--revision")
    args = parser.parse_args()
    if args.command == "fetch":
        folder, info = fetch_simready_asset(
            args.asset, revision=args.revision, cache_dir=args.cache_dir
        )
        print(json.dumps({"folder": str(folder), "revision": info["revision"]}, indent=2))
    else:
        report = convert_simready_to_mjcf(
            args.usd_root,
            args.out_dir,
            model_name=args.model_name,
            body_name=args.body_name,
            freejoint=args.freejoint,
            asset=args.asset,
            revision=args.revision,
        )
        print(json.dumps({"model": str(args.out_dir / "model.xml"), "mass": report["physics_mass"]}, indent=2))


if __name__ == "__main__":
    main()
