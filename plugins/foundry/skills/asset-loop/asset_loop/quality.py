"""Shared geometry gates and per-material convex decomposition."""
import numpy as np
import trimesh

from .primitive_collision import plan
from .mass import integrate, integrate_links
from .materials import validate_finishes


def validate_sites(sites):
    if not isinstance(sites, dict):
        raise ValueError("sites must be a mapping")
    result = {}
    for name, site in sites.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Empty site name")
        if not isinstance(site, dict) or "pos" not in site:
            raise ValueError(f"Site {name} requires pos")
        pos = np.asarray(site["pos"], float)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError(f"Invalid position for {name}")
        result[name] = dict(pos=pos.tolist())
        if "xyaxes" in site:
            axes = np.asarray(site["xyaxes"], float)
            if axes.shape != (6,) or not np.isfinite(axes).all():
                raise ValueError(f"Invalid axes for {name}")
            axes = axes.reshape(2, 3)
            if not np.allclose(axes @ axes.T, np.eye(2), atol=1e-6):
                raise ValueError(f"Expected orthonormal xyaxes for {name}")
            result[name]["xyaxes"] = axes.ravel().tolist()
    return result


def kinematics(parts, joints, links=None):
    """Return root-first rigid groups and edges in parent-before-child order."""
    if not isinstance(joints, list):
        raise ValueError("joints must be a list")
    if not joints:
        return {next(iter(parts)): list(parts)}, []
    if links is None:
        links = {key: [key] for key in parts}
    if not isinstance(links, dict) or any(not isinstance(v, list) or k not in v
                                          for k, v in links.items()):
        raise ValueError("Each link must include its representative part")
    members = [p for group in links.values() for p in group]
    if len(members) != len(parts) or set(members) != set(parts):
        raise ValueError("Links must partition all parts")
    edges, children, names = {}, set(), set()
    for raw in joints:
        if not isinstance(raw, dict):
            raise ValueError("Expected a joint dictionary")
        name, parent, child = (raw.get(k) for k in ("name", "parent", "child"))
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Expected unique nonempty joint names")
        if parent not in links or child not in links or child in children or child == parent:
            raise ValueError(f"{name}: invalid parent or child")
        if raw.get("type") not in ("hinge", "slide"):
            raise ValueError(f"{name}: unsupported joint type")
        edge = dict(name=name, parent=parent, child=child, type=raw["type"])
        for key, size in (("axis", 3), ("origin", 3), ("range", 2)):
            value = np.asarray(raw.get(key), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"{name}: invalid {key}")
            edge[key] = value.tolist()
        if abs(np.linalg.norm(edge["axis"]) - 1) > 1e-6 or edge["range"][0] >= edge["range"][1]:
            raise ValueError(f"{name}: expected unit axis and increasing range")
        if not edge["range"][0] <= 0 <= edge["range"][1]:
            raise ValueError(f"{name}: limits must include the modeled zero pose")
        for key in ("damping", "frictionloss"):
            value = float(raw.get(key, 0))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name}: invalid {key}")
            edge[key] = value
        edges.setdefault(parent, []).append(edge)
        children.add(child)
        names.add(name)
    roots = set(links) - children
    if len(roots) != 1:
        raise ValueError("Expected one root link")
    order, ordered = [roots.pop()], []
    for node in order:
        for edge in edges.get(node, []):
            order.append(edge["child"])
            ordered.append(edge)
    if len(order) != len(links):
        raise ValueError("Disconnected cycle in joints")
    return {k: links[k] for k in order}, ordered


def load_ir(sample):
    seed = sample.row["seed"]
    if sample.parameters is None:
        ir = sample.generator.build(seed)
    else:
        ir = sample.generator.build(seed, params=dict(sample.parameters))
    if isinstance(ir, tuple) and len(ir) == 3:
        parts = dict(body=ir[0], handle=ir[1])
        finishes = {k: sample.generator.finish(seed, k) for k in parts}
        ir = dict(parts=parts, finishes=finishes, metadata=ir[2])
    if not isinstance(ir, dict) or not isinstance(ir.get("metadata", {}), dict):
        raise ValueError("Expected a dictionary IR and design metadata")
    if sample.parameters is not None:
        actual = ir.get("metadata", {}).get("parameters", {})
        if not isinstance(actual, dict) or any(k not in actual or actual[k] != v for k, v in sample.parameters.items()):
            raise ValueError("build must echo requested parameters in metadata.parameters")
    parts = ir.get("parts")
    if not (isinstance(parts, dict) and parts and isinstance(ir.get("finishes"), dict)
            and parts.keys() == ir["finishes"].keys()):
        raise ValueError("Provide one finish per named part")
    for name, m in parts.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Expected non-empty part names")
        if not (isinstance(m, trimesh.Trimesh) and len(m.faces) and
                np.isfinite(m.vertices).all() and m.is_watertight and m.is_volume):
            raise ValueError(f"{name}: expected a watertight positive-volume mesh")
    sample.parts = parts
    sample.sites = validate_sites(ir.get("sites", {}))
    sample.finishes = validate_finishes(ir["finishes"])
    sample.links, sample.joints = kinematics(parts, ir.get("joints", []), ir.get("links"))
    if not sample.joints and isinstance(ir.get("roles"), dict):
        root = next((p for p in parts if ir["roles"].get(p, "structural") == "structural"), None)
        if root is None:
            raise ValueError("A rigid asset needs a structural part")
        sample.links = {root: list(parts)}
    sample.owners = {p: k for k, group in sample.links.items() for p in group}
    sample.mass_parts = sample.collision_parts = parts
    if "roles" in ir or "collision_parent" in ir:
        from .representation import resolve
        sample.mass_parts, sample.collision_parts, roles = resolve(ir, parts, sample.owners, sample.finishes)
        sample.row["representation"] = dict(roles=roles, collision_parent=ir.get("collision_parent", {}),
                                            mass_order=list(sample.mass_parts),
                                            collision_sources=list(sample.collision_parts))
    if "relationships" in ir:
        from .sdk.assembly import check_relationships
        checks = check_relationships(parts, sample.owners, sample.joints, ir["relationships"])
        sample.row["relationships"] = checks
        if not all(c["pass_"] for c in checks):
            raise ValueError("Declared assembly relationship failed")
    if sample.joints:
        for name, site in sample.sites.items():
            part = ir["sites"][name].get("part", next(iter(sample.links)))
            if part not in parts:
                raise ValueError(f"Unknown site part: {part}")
            site["part"] = part
        groups = sample.links
        if "representation" in sample.row:
            groups = {link: [p for role in ("accessory", "structural") for p in members
                             if roles[p] == role] for link, members in sample.links.items()}
            sample.row["representation"]["mass_order"] = [p for group in groups.values() for p in group]
        sample.link_props, sample.props = integrate_links(sample.mass_parts, sample.finishes, groups)
        sample.row.update(joints=sample.joints, links=sample.links, link_properties=sample.link_props)
    else:
        sample.props = integrate(sample.mass_parts, sample.finishes)
        sample.link_props = {next(iter(sample.links)): sample.props}
    sample.row.update(metadata=ir.get("metadata", {}), sites=sample.sites,
                      finishes=sample.finishes, mass_kg=sample.props["mass"],
                      union_volume_m3=sample.props["volume"], mass_properties=sample.props)


def _hull(points, cap=32):
    points = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 3:
        return None
    hull = trimesh.convex.convex_hull(points)
    if len(hull.vertices) > cap:
        # Retain extremes, then add the point furthest outside the current hull.
        from scipy.spatial import ConvexHull
        v = np.asarray(hull.vertices)
        keep = list(np.unique(np.r_[v.argmax(0), v.argmin(0)]))
        if np.linalg.matrix_rank(v[keep] - v[keep[0]]) < 3:
            # Seed a non-coplanar simplex when coordinate extrema coincide.
            keep = list(ConvexHull(v).simplices[0])
            a, b, c = v[keep]
            keep.append(int(np.abs((v - a) @ np.cross(b - a, c - a)).argmax()))
        while len(keep) < cap:
            eq = ConvexHull(v[keep]).equations
            gap = (v @ eq[:, :3].T + eq[:, 3]).max(axis=1)
            if gap.max() < 1e-8:
                break
            keep.append(int(gap.argmax()))
        hull = trimesh.convex.convex_hull(hull.vertices[keep])
    return hull


def _planar_support(mesh):
    """Isolate a broad planar shelf above a near-convex support before CoACD.

    This prevents approximate cuts across the plane from raising the floor
    of a recess. Skip hollow or strongly concave supports.
    """
    import manifold3d as md
    mask = mesh.face_normals[:, 2] > .99999
    if not mask.any():
        return None
    z, ids = np.unique(mesh.triangles_center[mask, 2].round(7), return_inverse=True)
    areas = np.bincount(ids.ravel(), mesh.area_faces[mask])
    plane = z[areas.argmax()]
    if areas.max() < .12 * np.prod(mesh.extents[:2]) or not .005 < (plane - mesh.bounds[0, 2]) / mesh.extents[2] < .5:
        return None
    solid = md.Manifold(md.Mesh(np.array(mesh.vertices, np.float32), np.array(mesh.faces, np.uint32)))
    offset = min(.001, .01 * mesh.extents[2])
    _, below = solid.split_by_plane([0., 0., 1.], float(plane + offset))
    # Separate the steep wall from its small transition fillet. Extend the
    # cut boundary down to the support so adjacent shapes stay in contact.
    cut = plane + 4 * offset
    above, _ = solid.split_by_plane([0., 0., 1.], float(cut))
    if not above.num_tri() or not below.num_tri() or below.genus() != 0 or len(below.decompose()) != 1:
        return None
    base = below.to_mesh().vert_properties[:, :3]
    if below.volume() < .50 * trimesh.convex.convex_hull(base).volume:
        return None
    top = above.to_mesh()
    vertices = top.vert_properties[:, :3].copy()
    vertices[np.isclose(vertices[:, 2], cut, atol=1e-8), 2] = plane + offset
    return base, trimesh.Trimesh(vertices, top.tri_verts, process=False)


def _contact_groups(parts, finishes, owners=None):
    """Coalesce only identical physics when separate proxies cannot fit."""
    grouped = {}
    for name, part in parts.items():
        f = finishes[name]
        key = (owners[name] if owners else None, float(f["density_kg_m3"]), *(tuple(f[k]) for k in ("friction", "solref", "solimp")))
        grouped.setdefault(key, []).append((name, part))
    if len(grouped) > 32:
        raise ValueError("More than 32 distinct contact materials exceed the collision budget")
    result = {}
    for items in grouped.values():
        name, mesh = items[0]
        if len(items) > 1:
            mesh = trimesh.boolean.union([m for _, m in items], engine="manifold")
        result[name] = mesh
    return result


def collision_hulls(parts, finishes=None, owners=None, *, routes=None):
    """Split concave parts independently so each collider retains its material."""
    import coacd
    if len(parts) > 32:
        if finishes is None:
            raise ValueError("Grouping more than 32 parts requires contact properties")
        parts = _contact_groups(parts, finishes, owners)
    coacd.set_log_level("off")
    plans = [None if m.is_convex else plan(m) for m in parts.values()]
    # Use SDK targets when all concave parts have construction data.
    # Mixed assemblies retain area weighting so free meshes still get a share.
    known = all(m.is_convex or p is not None for m, p in zip(parts.values(), plans))
    weights = np.array([0 if m.is_convex else (p.preferred - 1 if known else np.sqrt(m.area))
                        for m, p in zip(parts.values(), plans)])
    budget = np.ones(len(parts), dtype=int)
    if weights.sum():
        extra = (32 - len(parts)) * weights / weights.sum()
        budget += np.floor(extra).astype(int)
        remainder = np.argsort(-(extra % 1))[:32 - budget.sum()]
        budget[remainder] += 1
    # Return unused SDK allowance to free-form concave parts.
    free = [i for i, (m, candidate) in enumerate(zip(parts.values(), plans))
            if not m.is_convex and candidate is None]
    if free:
        for i, candidate in enumerate(plans):
            if candidate is not None:
                budget[i] = min(budget[i], candidate.preferred)
        while budget.sum() < 32:
            budget[max(free, key=lambda i: weights[i] / budget[i])] += 1
    result = []
    for (name, mesh), limit, primitive in zip(parts.items(), budget, plans):
        route = "convex"
        chunks = [mesh.vertices] if mesh.is_convex else None
        if primitive is not None and limit >= primitive.minimum:
            chunks = primitive.chunks(int(limit))
            route = primitive.method
        if not chunks:
            route = "coacd"
            split = _planar_support(mesh) if limit > 1 else None
            if split:
                base, mesh = split
            source = coacd.Mesh(np.array(mesh.vertices, dtype=float), np.array(mesh.faces, dtype=np.int32))
            chunks = [v for v, _ in coacd.run_coacd(
                source, threshold=.06, max_convex_hull=int(limit) - int(bool(split)), preprocess_mode="off",
                resolution=1000, mcts_nodes=6, mcts_iterations=12, mcts_max_depth=2,
                decimate=True, max_ch_vertex=32, seed=0)]
            if split:
                chunks.append(base)
        if not chunks or len(chunks) > limit:
            raise ValueError(f"Decomposition exceeded the hull budget for {name}")
        if routes is not None:
            routes[name] = dict(method=route, hulls=len(chunks))
        for vertices in chunks:
            hull = _hull(vertices)
            if hull is None or not hull.is_volume or len(hull.vertices) > 32:
                raise ValueError(f"Invalid convex decomposition for {name}")
            result.append((name, hull))
    return result
