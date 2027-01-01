"""Export the multi-part rigid asset to a basic OpenUSD physics asset."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def export(scene, model, parts, finishes, *, body_name=None, output=None):
    """Export one generated vessel. Specify body_name in multi-vessel scenes."""
    scene = Path(scene)
    tree = ET.parse(scene)
    compiler = tree.find("compiler")
    meshdir = scene.parent
    if compiler is not None:
        meshdir /= compiler.get("meshdir", compiler.get("assetdir", ""))
    files = {m.get("name", Path(m.get("file")).stem): meshdir / m.get("file")
             for m in tree.findall("asset/mesh[@file]")}
    candidates = {}
    for node in tree.findall(".//worldbody//body[@name]"):
        if body_name is not None and node.get("name") != body_name:
            continue
        bid = model.body(node.get("name")).id
        colliders = []
        for geom in node.findall("geom[@mesh]"):
            gid = model.geom(geom.get("name")).id if geom.get("name") else None
            group = model.geom_group[gid] if gid is not None else int(geom.get("group", 0))
            if group == 3 or geom.get("class", "").endswith("collision"):
                colliders.append((geom.get("class", ""), files[geom.get("mesh")]))
        if colliders:
            candidates[bid] = colliders
    if len(candidates) != 1:
        raise ValueError("Expected one vessel with collision meshes. Specify body_name for multiple instances")
    body, colliders = next(iter(candidates.items()))
    target = Path(output) if output is not None else scene.with_name("asset.usdc")
    # The class survives geom renaming and also works with relocated OBJ files.
    tokens = {f"part_{i}": key for i, key in enumerate(parts)}
    def owners():
        for cls, filename in colliders:
            matches = [k for k in tokens if cls.endswith(k + "_collision")]
            if len(matches) != 1:
                raise ValueError(f"Unknown collision class {cls}")
            yield matches[0], trimesh.load(str(filename), force="mesh", process=False)
    parts = {token: parts[key] for token, key in tokens.items()}
    finishes = {token: finishes[key] for token, key in tokens.items()}
    meshes = owners()
    return write_asset(target, parts, finishes, meshes, model.body_mass[body],
                       model.body_ipos[body], model.body_inertia[body], model.body_iquat[body])


def _rigid(root, mass_kg, center, inertia, q):
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(float(mass_kg))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, center)))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))


def _joint_spec(edge):
    kind = UsdPhysics.RevoluteJoint if edge["type"] == "hinge" else UsdPhysics.PrismaticJoint
    limits = np.degrees(edge["range"]) if edge["type"] == "hinge" else edge["range"]
    axis = Gf.Vec3d(*edge["axis"]).GetNormalized()
    rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), axis).GetQuat())
    return kind, limits, rotation


def _write_tree(stage, root, sample):
    from .mass import principal
    UsdPhysics.ArticulationRootAPI.Apply(root)
    paths = {key: f"/Asset/Links/link_{i}" for i, key in enumerate(sample.links)}
    for key, props in sample.link_props.items():
        node = UsdGeom.Xform.Define(stage, paths[key]).GetPrim()
        node.SetDisplayName(key)
        _rigid(node, props["mass"], props["center_mass"], *principal(props))
    for i, edge in enumerate(sample.joints):
        kind, limits, rotation = _joint_spec(edge)
        joint = kind.Define(stage, f"/Asset/Joints/joint_{i}")
        joint.GetPrim().SetDisplayName(edge["name"])
        joint.CreateBody0Rel().SetTargets([paths[edge["parent"]]])
        joint.CreateBody1Rel().SetTargets([paths[edge["child"]]])
        joint.CreateAxisAttr("X")
        joint.CreateLowerLimitAttr(float(limits[0]))
        joint.CreateUpperLimitAttr(float(limits[1]))
        anchor = Gf.Vec3f(*edge["origin"])
        joint.CreateLocalPos0Attr(anchor)
        joint.CreateLocalPos1Attr(anchor)
        joint.CreateLocalRot0Attr(rotation)
        joint.CreateLocalRot1Attr(rotation)
    return {sample.meta["part_ids"][p]: paths[k] for p, k in sample.owners.items()}


def write_asset(target, parts, finishes, colliders, mass_kg, center, inertia, q, *, sample=None):
    """Write local geometry and principal inertia with a scalar-first quaternion."""
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    if sample and sample.joints:
        parents = _write_tree(stage, root, sample)
    else:
        _rigid(root, mass_kg, center, inertia, q)
        parents = dict.fromkeys(parts, "/Asset")

    def mesh_at(path, mesh):
        prim = UsdGeom.Mesh.Define(stage, path)
        prim.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in mesh.vertices])
        prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
        prim.CreateFaceVertexIndicesAttr(mesh.faces.astype(int).ravel().tolist())
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        return prim

    materials = {}
    for part, finish in finishes.items():
        path = f"/Asset/Looks/{part}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
        rgba = finish["rgba"]
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
            float(finish["roughness"]))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(finish["metallic"]))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[part] = mat
        physical = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physical.CreateDensityAttr(float(finish["density_kg_m3"]))
        physical.CreateStaticFrictionAttr(float(finish["friction"][0]))
        physical.CreateDynamicFrictionAttr(float(finish["friction"][0]))
    for part, mesh in parts.items():
        mat = materials[part]
        visual = mesh_at(f"{parents[part]}/Visual/{part}", mesh)
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)

    count = 0
    for label, mesh in colliders:
        collision = mesh_at(f"{parents[label]}/Collision/hull_{count:03d}", mesh)
        collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr(
            UsdPhysics.Tokens.convexHull)
        mat = materials[label]
        UsdShade.MaterialBindingAPI.Apply(collision.GetPrim()).Bind(mat, materialPurpose="physics")
        count += 1
    stage.GetRootLayer().Save()
    return target, count


def _valid_mass(root, props):
    mass = UsdPhysics.MassAPI(root) if root and root.HasAPI(UsdPhysics.MassAPI) else None
    m = mass.GetMassAttr().Get() if mass else None
    inertia = mass.GetDiagonalInertiaAttr().Get() if mass else None
    axes = mass.GetPrincipalAxesAttr().Get() if mass else None
    valid_mass = bool(m is not None and np.isfinite(m) and m > 0 and inertia is not None
                      and np.isfinite(list(inertia)).all() and min(inertia) > 0
                      and 2 * max(inertia) <= sum(inertia) + 1e-10
                      and axes is not None and abs(axes.GetLength() - 1) < 1e-4)
    if props is not None and valid_mass:
        from scipy.spatial.transform import Rotation
        rotation = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
        tensor = rotation @ np.diag(list(inertia)) @ rotation.T
        # USD stores principal axes as float32. Bound roundoff by the largest moment.
        valid_mass = all(np.allclose(props[k], v, rtol=1e-5,
                                     atol=2e-7 * max(inertia) if k == "inertia" else 1e-11)
                         for k, v in (
            ("mass", m), ("center_mass", list(mass.GetCenterOfMassAttr().Get())), ("inertia", tensor)))
    return valid_mass


def _valid_joint(prim, paths, edge=None):
    if edge:
        kind, limits, _ = _joint_spec(edge)
        if not prim or not prim.IsA(kind):
            return False
    elif prim.IsA(UsdPhysics.RevoluteJoint):
        kind = UsdPhysics.RevoluteJoint
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        kind = UsdPhysics.PrismaticJoint
    else:
        return False
    joint = kind(prim)
    targets = [joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()]
    bounds = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
    anchors = [joint.GetLocalPos0Attr().Get(), joint.GetLocalPos1Attr().Get()]
    rotations = [joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()]
    if (targets[0] == targets[1] or any(len(t) != 1 or t[0] not in paths.values() for t in targets)
            or joint.GetAxisAttr().Get() != "X" or None in bounds
            or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]
            or not np.allclose(*anchors) or not all(abs(q.GetLength()-1) < 1e-5 for q in rotations)):
        return False
    if not edge:
        return True
    return (targets == [[paths[edge["parent"]]], [paths[edge["child"]]]]
            and np.allclose(bounds, limits) and np.allclose(anchors[0], edge["origin"])
            and all(Gf.IsClose(q.Transform(Gf.Vec3f(1, 0, 0)), Gf.Vec3f(*edge["axis"]), 1e-5)
                    for q in rotations))


def validate(path, props=None, *, sample=None):
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    tree = bool(sample and sample.joints)
    if tree:
        paths = {k: Sdf.Path(f"/Asset/Links/link_{i}") for i, k in enumerate(sample.links)}
        rigid = (root.HasAPI(UsdPhysics.ArticulationRootAPI) and
                 set(paths.values()) == {p.GetPath() for p in bodies})
        valid_mass = rigid and all(_valid_mass(stage.GetPrimAtPath(paths[k]), v)
                                   for k, v in sample.link_props.items())
        joint_ok = len(joints) == len(sample.joints) and all(
            _valid_joint(stage.GetPrimAtPath(f"/Asset/Joints/joint_{i}"), paths, edge)
            for i, edge in enumerate(sample.joints))
    elif root.HasAPI(UsdPhysics.ArticulationRootAPI):
        paths = {i: p.GetPath() for i, p in enumerate(bodies)}
        rigid = len(bodies) > 1
        valid_mass = all(_valid_mass(p, None) for p in bodies)
        joint_ok = len(joints) == len(bodies)-1 and all(_valid_joint(j, paths) for j in joints)
    else:
        rigid = bodies == [root]
        valid_mass = _valid_mass(root, props)
        joint_ok = not joints
    collisions = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    bound = all(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
                for p in collisions)
    visuals = [p for p in stage.Traverse() if p.GetParent().GetName() == "Visual" and p.IsA(UsdGeom.Mesh)]
    def valid_look(prim):
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material:
            return False
        shader = material.ComputeSurfaceSource()[0]
        return bool(shader and shader.GetIdAttr().Get() == "UsdPreviewSurface" and
                    all(shader.GetInput(k) for k in ("metallic", "roughness", "diffuseColor")))
    looks = bool(visuals) and all(valid_look(v) for v in visuals)
    units = (UsdGeom.GetStageMetersPerUnit(stage) == 1. and UsdGeom.GetStageUpAxis(stage) == "Z"
             and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.)
    return dict(pass_=bool(rigid and valid_mass and collisions and bound and looks and units and joint_ok),
                joint_schema=joint_ok, joint_count=len(joints),
                rigid_body=rigid, mass_inertia=valid_mass, colliders=len(collisions),
                visual_materials_bound=looks, physics_materials_bound=bound, units_and_axis=units)
