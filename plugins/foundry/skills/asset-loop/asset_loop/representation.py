"""Resolve visual, mass, and collision roles for IR parts."""
import numpy as np

ROLES = ("structural", "accessory", "decoration")
CONTACT_KEYS = ("friction", "solref", "solimp")
THIN_M = 1e-3
REL_TOL = 1e-5
DECORATION_MASS_FRACTION = .01


def _solid(name, mesh):
    import manifold3d as md
    solid = md.Manifold(md.Mesh(np.array(mesh.vertices, np.float32),
                                np.array(mesh.faces, np.uint32)))
    if not solid.num_tri() or solid.volume() <= 0:
        raise ValueError(f"{name}: invalid manifold solid")
    return solid


def _contact(name, finish):
    try:
        values = tuple(tuple(np.asarray(finish[k], float).ravel().tolist()) for k in CONTACT_KEYS)
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{name}: malformed contact coefficients") from None
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError(f"{name}: non-finite contact coefficients")
    return values


def _check_references(ir, decorations):
    links = ir.get("links") or {}
    if not isinstance(links, dict) or decorations & set(links):
        raise ValueError("Decorations cannot represent links")
    joints = ir.get("joints", [])
    if not isinstance(joints, list) or any(not isinstance(j, dict) for j in joints):
        raise ValueError("joints must be a list of dictionaries")
    if any(j.get(k) in decorations for j in joints for k in ("parent", "child")):
        raise ValueError("Decorations cannot carry joints")
    sites = ir.get("sites", {})
    if not isinstance(sites, dict) or any(not isinstance(s, dict) for s in sites.values()):
        raise ValueError("sites must be a mapping of dictionaries")
    if any(s.get("part") in decorations for s in sites.values()):
        raise ValueError("Decorations cannot carry sites")


def resolve(ir, parts, owners, finishes):
    if not isinstance(ir, dict) or not isinstance(parts, dict) or not parts:
        raise ValueError("Expected IR and nonempty parts mappings")
    if not isinstance(owners, dict) or set(owners) != set(parts):
        raise ValueError("Every part requires exactly one owner link")
    if not isinstance(finishes, dict) or set(finishes) != set(parts):
        raise ValueError("Every part requires exactly one finish")
    raw, parents = ir.get("roles", {}), ir.get("collision_parent", {})
    if not isinstance(raw, dict) or not isinstance(parents, dict):
        raise ValueError("roles and collision_parent must be mappings")
    if set(raw) - set(parts):
        raise ValueError(f"Roles for unknown parts: {sorted(map(str, set(raw) - set(parts)))}")
    roles = {}
    for name in parts:
        role = raw.get(name, "structural")
        if role not in ROLES:
            raise ValueError(f"{name}: unsupported role {role!r}")
        roles[name] = role
    accessories = {p for p, r in roles.items() if r == "accessory"}
    if set(parents) != accessories:
        raise ValueError("collision_parent must name exactly the accessory parts")
    links = {}
    for name in parts:
        links.setdefault(owners[name], []).append(name)
    for link, group in links.items():
        if not any(roles[p] == "structural" for p in group):
            raise ValueError(f"Link {link} requires a structural part")
    solids = {}

    def solid(name):
        if name not in solids:
            solids[name] = _solid(name, parts[name])
        return solids[name]

    for accessory, parent in parents.items():
        if not isinstance(parent, str) or roles.get(parent) != "structural":
            raise ValueError(f"{accessory}: collision parent must be a structural part")
        if owners[parent] != owners[accessory]:
            raise ValueError(f"{accessory}: collision parent must share its link")
        if _contact(accessory, finishes[accessory]) != _contact(parent, finishes[parent]):
            raise ValueError(f"{accessory}: contact coefficients differ from {parent}")
        inner = solid(accessory)
        if (inner - solid(parent)).volume() > REL_TOL * inner.volume():
            raise ValueError(f"{accessory}: not contained in collision parent {parent}")
    decorations = {p for p, r in roles.items() if r == "decoration"}
    if decorations:
        _check_references(ir, decorations)
        if decorations.intersection(owners.values()):
            raise ValueError("Decorations cannot be link representatives")
    for name in decorations:
        if float(np.min(parts[name].bounding_box_oriented.primitive.extents)) > THIN_M * (1 + 1e-9):
            raise ValueError(f"{name}: decoration thicker than 1 mm")
        hosts = [p for p in links[owners[name]] if roles[p] != "decoration"]
        own = solid(name)
        if sum((own ^ solid(p)).volume() for p in hosts) <= REL_TOL * own.volume():
            raise ValueError(f"{name}: decoration lacks solid overlap on its link")
        # Sample the interior too. Corner overlap alone can mask a bridge over a gap.
        from trimesh.proximity import closest_point_naive
        mesh = parts[name]
        if mesh.body_count != 1:
            raise ValueError(f"{name}: split decoration")
        points = np.vstack((mesh.vertices, mesh.triangles_center))
        distances = np.full(len(points), np.inf)
        for host in hosts:
            parent = parts[host]
            batch = max(1, 50000 // len(parent.faces))
            for i in range(0, len(points), batch):
                region = slice(i, i + batch)
                distance = closest_point_naive(parent, points[region])[1]
                distances[region] = np.minimum(distances[region], distance)
        if np.max(distances) > THIN_M + 1e-8:
            raise ValueError(f"{name}: decoration away from support surface")
        # Thin panels cannot extend beyond their support like a shelf or leg.
        bounds = np.array([parts[p].bounds for p in hosts])
        if (np.any(parts[name].bounds[0] < bounds[:, 0].min(0) - THIN_M)
                or np.any(parts[name].bounds[1] > bounds[:, 1].max(0) + THIN_M)):
            raise ValueError(f"{name}: decoration outside link envelope")
    for link, group in links.items():
        nominal = {p: float(finishes[p]["density_kg_m3"]) * float(parts[p].volume) for p in group}
        decor = sum(m for p, m in nominal.items() if roles[p] == "decoration")
        body = sum(m for p, m in nominal.items() if roles[p] != "decoration")
        if not np.isfinite(decor + body) or decor > DECORATION_MASS_FRACTION * body:
            raise ValueError(f"Link {link}: decorations exceed 1% nominal mass")
    # Mass integration subtracts earlier parts from later ones. Embedded
    # inserts displace host material even when the host was declared first.
    mass_parts = {p: m for role in ("accessory", "structural")
                  for p, m in parts.items() if roles[p] == role}
    collision_parts = {p: m for p, m in parts.items() if roles[p] == "structural"}
    return mass_parts, collision_parts, roles
