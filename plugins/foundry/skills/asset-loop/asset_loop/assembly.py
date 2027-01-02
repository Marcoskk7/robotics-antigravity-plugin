"""Standalone rigid assets and multi-instance MJCF assembly."""
import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

STAGE = ('<mujoco model="test"><worldbody><geom name="floor" solref=".006 1" type="plane" size="0 0 .1" '
         'contype="1" conaffinity="1"/><light pos="0 0 3" dir="0 0 -1" directional="true"/>'
         '</worldbody></mujoco>')


def fmt(values):
    return " ".join(f"{float(v):.17g}" for v in values)


def rename(node, old, new):
    for el in node.iter():
        for key in ("name", "mesh", "material", "class", "model"):
            value = el.get(key)
            if value and value.startswith(old):
                el.set(key, new + value[len(old):])


def add_instance(root, asset_path, out_dir, prefix, pos=(0, 0, 0), free=False, name=None):
    asset_path = Path(asset_path).resolve()
    src = ET.parse(asset_path).getroot()
    rename(src, src.get("model"), prefix)
    compiler = root.find("compiler")
    meshdir = Path(out_dir).resolve()
    if compiler is not None:
        meshdir /= compiler.get("meshdir", compiler.get("assetdir", ""))
        if compiler.get("strippath", "false") == "true":
            raise ValueError("Disable strippath for relative asset paths")
    for mesh in src.iter("mesh"):
        if mesh.get("file"):
            target = os.path.relpath(asset_path.parent / mesh.get("file"), meshdir)
            mesh.set("file", Path(target).as_posix())
    for tag in ("default", "asset"):
        part, dst = src.find(tag), root.find(tag)
        if dst is None:
            dst = ET.SubElement(root, tag)
        for el in ([] if part is None else list(part)):
            dst.append(el)
    body = src.find("worldbody/body")
    body.set("name", name or prefix + "body")
    body.set("pos", fmt(pos))
    angle = compiler.get("angle", "degree") if compiler is not None else "degree"
    source = src.find("compiler")
    if source is not None and source.get("angle") == "radian" and angle == "degree":
        for joint in body.iter("joint"):
            if joint.get("type") == "hinge":
                joint.set("range", fmt(np.degrees(np.array(joint.get("range").split(), float))))
    if free:
        body.insert(0, ET.Element("freejoint", name=prefix + "free"))
    root.find("worldbody").append(body)
    return body


def build_scene(asset_path, out_path, instances, stage=None):
    root = copy.deepcopy(stage) if stage is not None else ET.fromstring(STAGE)
    instances = list(instances)
    prefixes = [inst["prefix"] for inst in instances]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError("Instance prefixes must be unique")
    for inst in instances:
        add_instance(root, asset_path, Path(out_path).parent, **inst)
    ET.ElementTree(root).write(out_path, encoding="utf8", xml_declaration=True)
    return Path(out_path)


def outer_grasp(handle, center, out):
    """Estimate the outer bar center, using the outermost section or a 15 mm fallback."""
    import trimesh
    # A cross section also works when a long bar has no vertices near mid-height.
    segments = trimesh.intersections.mesh_plane(handle, [0, 0, 1], center)
    if len(segments):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        points, idx = np.unique(segments.reshape(-1, 3).round(8), axis=0, return_inverse=True)
        edges = idx.reshape(-1, 2).T
        graph = coo_matrix((np.ones(len(segments)), tuple(edges)), shape=(len(points),) * 2)
        _, labels = connected_components(graph, directed=False)
        outer = points[labels == labels[np.argmax(points @ out)]]
        if len(outer) >= 3:
            return (outer.min(axis=0) + outer.max(axis=0)) / 2
    z = handle.vertices[:, 2]
    half = .04 * float(np.ptp(z))
    distance = np.abs(z - center[2])
    band = handle.vertices[distance <= max(half, distance.min())]
    projection = band @ out
    outer = band[projection >= projection.max() - .015]
    return (outer.min(axis=0) + outer.max(axis=0)) / 2


def split_asset(sample):
    from .mass import principal
    folder = sample.directory
    prefix = sample.meta["prefix"]
    xml = ET.Element("mujoco", model=prefix)
    defaults = ET.SubElement(xml, "default")
    assets = ET.SubElement(xml, "asset")
    body = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name=prefix + "body")
    root = next(iter(sample.links))
    bodies = {root: body}
    if sample.joints:
        ET.SubElement(xml, "compiler", angle="radian")
    for i, edge in enumerate(sample.joints):
        child = edge["child"]
        node = bodies[child] = ET.SubElement(bodies[edge["parent"]], "body",
                                             name=prefix + f"link_{i+1}")
        ET.SubElement(node, "joint", name=prefix + edge["name"], type=edge["type"],
                      axis=fmt(edge["axis"]), pos=fmt(edge["origin"]), limited="true",
                      range=fmt(edge["range"]), damping=str(edge["damping"]),
                      frictionloss=str(edge["frictionloss"]))
    for key, props in sample.link_props.items():
        moments, quat = principal(props)
        ET.SubElement(bodies[key], "inertial", mass=str(props["mass"]),
                      pos=fmt(props["center_mass"]), diaginertia=fmt(moments), quat=fmt(quat))
    owners = {k: bodies[v] for k, v in sample.owners.items()}
    names = sample.meta["part_ids"]
    for key, token in names.items():
        f = sample.finishes[key]
        name = prefix + token
        contact = ET.SubElement(defaults, "default", {"class": name + "_collision"})
        ET.SubElement(contact, "geom", group="3", condim="6", contype="1", conaffinity="1",
                      **{k: fmt(f[k]) for k in ("friction", "solref", "solimp")})
        ET.SubElement(assets, "material", name=name + "_finish", rgba=fmt(f["rgba"]),
                      **{k: str(f[k]) for k in ("metallic", "roughness", "specular", "shininess")})
        ET.SubElement(assets, "mesh", name=name, file=token + ".obj")
        ET.SubElement(owners[key], "geom", name=name, type="mesh", mesh=name, material=name + "_finish",
                      group="1", contype="0", conaffinity="0", mass="0")
    for i, (key, hull) in enumerate(sample.hulls):
        token = names[key]
        path = folder / f"collision_{token}_{i}.obj"
        hull.export(str(path), include_texture=False)
        name = prefix + path.stem
        ET.SubElement(assets, "mesh", name=name, file=path.name, maxhullvert="32")
        ET.SubElement(owners[key], "geom", {"class": prefix + token + "_collision"},
                      name=name, type="mesh", mesh=name, mass="0", rgba="0 0 0 0")
    for site in sample.meta["sites"].values():
        attrs = {k: fmt(site[k]) for k in ("pos", "xyaxes") if k in site}
        ET.SubElement(owners[site.get("part", root)], "site", name=site["name"], size=".004", group="4", rgba="0 0 0 0", **attrs)
    asset = folder / "asset.xml"
    ET.ElementTree(xml).write(asset, encoding="utf8", xml_declaration=True)
    mujoco.MjModel.from_xml_path(str(asset))
    stage = ET.fromstring(STAGE)
    if sample.joints:
        ET.SubElement(stage, "compiler", angle="radian")
    ET.SubElement(stage, "option", timestep=".001")
    visual = ET.SubElement(stage, "visual")
    ET.SubElement(visual, "headlight", ambient=".32 .32 .32", diffuse=".4 .4 .4", specular="0 0 0")
    stage.find("worldbody/light").set("dir", ".3 .4 -1")
    stage.find("worldbody/geom").set("rgba", ".62 .64 .66 1")
    low = min(m.bounds[0, 2] for m in sample.parts.values())
    scene = build_scene(asset, folder / "scene.xml", [
        dict(prefix="", pos=(0, 0, .012 - low), free=True, name="object")], stage)
    return asset, scene
