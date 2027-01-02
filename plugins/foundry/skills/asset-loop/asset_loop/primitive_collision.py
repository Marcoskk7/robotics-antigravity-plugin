"""Build bounded convex proxies from intact SDK profiles and sweep rings."""
import hashlib

import numpy as np

KEY = "primitive_collision"


def _signature(vertices):
    vertices = np.asarray(vertices, float)
    relative = np.rint((vertices - vertices.min(0)) * 1e10).astype(np.int64)
    return hashlib.sha256(relative.tobytes()).hexdigest()


def _faces_digest(faces):
    return hashlib.sha1(np.ascontiguousarray(faces, np.int64).tobytes()).hexdigest()


def _mean_ratio(count):
    angle = np.pi / count
    return np.cos(angle) * np.arctanh(np.sin(angle)) / angle


def _band(curve, z0, z1):
    r0, r1 = np.interp([z0, z1], curve[:, 1], curve[:, 0])
    inside = (curve[:, 1] > z0) & (curve[:, 1] < z1)
    return np.vstack([[r0, z0], curve[inside], [r1, z1]])


def _revolve(rz, angles):
    return np.vstack([np.c_[rz[:, 0] * np.cos(a), rz[:, 0] * np.sin(a), rz[:, 1]] for a in angles])


def _tag(mesh, geometry, reader):
    data = None
    try:
        raw = np.asarray(geometry.vertices, float).reshape(-1, 3)
        data = reader(raw, np.asarray(geometry.faces, int).reshape(-1, 3))
        vertices = np.asarray(mesh.vertices, float)
        span = np.ptp(raw, 0)
        if data is not None and np.allclose(np.ptp(vertices, 0), span, rtol=0, atol=1e-7 * span.max()):
            data.update(count=len(vertices), faces=_faces_digest(mesh.faces),
                        signature=_signature(vertices), raw_min=raw.min(0).tolist())
        else:
            data = None
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, np.linalg.LinAlgError):
        data = None
    mesh.metadata[KEY] = data or {"kind": "unsupported"}
    return mesh


def _read_lathe(raw, faces, segments):
    if segments < 12:
        return None
    theta = 2.0 * np.pi * np.arange(segments) / segments
    tol = 1e-9 * max(np.abs(raw).max(), 1e-12)
    points, index = [], 0
    while index < len(raw):
        x, y, z = raw[index]
        if abs(x) <= tol and abs(y) <= tol:
            points.append((0.0, z))
            index += 1
            continue
        ring = raw[index:index + segments]
        expected = np.c_[x * np.cos(theta), x * np.sin(theta), np.full(segments, z)]
        if x <= 0 or len(ring) != segments or not np.allclose(ring, expected, rtol=0, atol=10 * tol):
            return None
        points.append((x, z))
        index += segments
    profile = np.array(points)
    axis = np.flatnonzero(profile[:, 0] == 0.0)
    if len(axis) != 2:
        return None
    low, high = sorted(axis, key=lambda k: profile[k, 1])
    if (low - 1) % len(profile) != high or profile[high, 1] <= profile[low, 1]:
        return None
    chain = np.roll(profile, -low, axis=0)
    if _lathe_parts(chain) is None:
        return None
    return {"kind": "lathe", "segments": int(segments), "profile": chain.tolist()}


def _lathe_parts(chain):
    chain = np.asarray(chain, float)
    z = chain[:, 1]
    top, floor = z.max(), z[-1]
    tol = 1e-7 * max(np.ptp(z), 1e-12)
    rim = np.flatnonzero(z >= top - tol)
    first, last = rim[0], rim[-1]
    if last - first + 1 != len(rim) or last == first or first < 1 or last > len(chain) - 3:
        return None
    if not z[0] < floor < top - tol:
        return None
    outer, wall = chain[1:first + 1], chain[last:-1][::-1]
    below = np.flatnonzero(outer[:, 1] <= floor + tol)
    if not len(below):
        return None
    if np.any(outer[:below[-1], 1] > floor + tol):
        return None
    upper = outer[below[-1]:]
    inner = wall if wall[0, 1] <= floor + tol else np.vstack([[0.0, floor], wall])
    if abs(inner[0, 1] - floor) > tol or np.any(np.diff(upper[:, 1]) <= 0) or np.any(np.diff(inner[:, 1]) <= 0):
        return None
    samples = np.union1d(upper[:, 1], inner[:, 1])
    samples = samples[(samples >= floor) & (samples <= top)]
    gap = np.interp(samples, upper[:, 1], upper[:, 0]) - np.interp(samples, inner[:, 1], inner[:, 0])
    if np.any(gap <= tol):
        return None
    floor_radius = np.interp(floor, upper[:, 1], upper[:, 0])
    base = np.vstack([outer[:below[-1] + 1], [[floor_radius, floor], [0.0, floor]], chain[:1]])
    chord = np.interp(wall[:, 1], wall[[0, -1], 1], wall[[0, -1], 0])
    # Split curved walls before a long vertical chord fills the cavity.
    levels = 2 if np.abs(chord - wall[:, 0]).max() > min(.0025, .04 * (top - floor)) else 1
    return base, upper, inner, floor, top, levels


def _lathe_chunks(parts, segments, count):
    base, upper, inner, floor, top, levels = parts
    walls = min(24, count - 1)
    sectors = walls // 2 if levels == 2 and walls // 2 >= 6 else walls
    levels = walls // sectors if sectors != walls else 1
    sectors = min(sectors, segments)
    ratio = _mean_ratio(segments) / _mean_ratio(sectors)
    inner = inner.copy()
    outer_radius = np.interp(inner[:, 1], upper[:, 1], upper[:, 0])
    inner[:, 0] = np.minimum(inner[:, 0] * ratio, 0.5 * (inner[:, 0] + outer_radius))
    # Keep a regular support polygon even for high-resolution visual meshes.
    sides = min(16, segments)
    chunks = [_revolve(base, 2.0 * np.pi * np.arange(sides) / sides)]
    edges, step = np.linspace(floor, top, levels + 1), 2.0 * np.pi / sectors
    for sector in range(sectors):
        angles = sector * step + step * np.array([0.0, 0.5, 1.0])
        for z0, z1 in zip(edges[:-1], edges[1:]):
            chunks.append(_revolve(np.vstack([_band(upper, z0, z1), _band(inner, z0, z1)]), angles))
    return chunks


def _read_sweep(raw, faces):
    # PipeGeometry emits (ring[0], ring[1], next_ring[1]) first.
    if not len(faces) or faces[0][0] != 0 or faces[0][1] != 1 or faces[0][2] < 4:
        return None
    count = int(faces[0][2]) - 1
    tol = 1e-7 * max(np.ptp(raw, 0).max(), 1e-12)
    capped = len(raw) > 2 and (len(raw) - 2) % count == 0
    if capped:
        rings = raw[:-2].reshape(-1, count, 3)
        capped = np.allclose(rings[[0, -1]].mean(1), raw[-2:], rtol=0, atol=tol)
    if not capped:
        if len(raw) % count:
            return None
        rings = raw.reshape(-1, count, 3)
        if not np.allclose(rings[0], rings[-1], rtol=0, atol=tol):
            return None
    if len(rings) < 2 or len(faces) != 2 * count * (len(rings) - 1 + capped):
        return None
    section = rings[0] - rings[0].mean(0)
    basis = np.linalg.svd(section, full_matrices=False)[2]
    if np.abs(section @ basis[2]).max() > tol:
        return None
    edges = np.diff(np.vstack([section @ basis[:2].T] * 2)[:count + 1], axis=0)
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    turn = np.arctan2(cross, (edges * following).sum(1))
    if not np.isclose(abs(turn.sum()), 2.0 * np.pi, atol=1e-6) or np.any(turn * np.sign(turn.sum()) < -1e-9):
        return None
    return {"kind": "sweep", "rings": rings.tolist()}


def _sweep_chunks(rings, count):
    edges = np.rint(np.linspace(0, len(rings) - 1, count + 1)).astype(int)
    return [rings[i:j + 1].reshape(-1, 3) for i, j in zip(edges[:-1], edges[1:])]


class _Plan:
    def __init__(self, method, preferred, minimum, build, offset):
        self.method = method
        self.preferred, self.minimum = int(preferred), int(minimum)
        self._build, self._offset = build, offset

    def chunks(self, limit):
        if int(limit) < self.minimum:
            raise ValueError(f"Collision limit {limit} is below the plan minimum {self.minimum}")
        return [np.asarray(points, float) + self._offset for points in self._build(min(int(limit), self.preferred))]


def tag_lathe(mesh, geometry, segments):
    """Tag a lathe solid with its recovered profile, read from raw Articraft geometry."""
    return _tag(mesh, geometry, lambda raw, faces: _read_lathe(raw, faces, int(segments)))


def tag_sweep(mesh, geometry):
    """Tag a PipeGeometry solid with its section rings, read from raw Articraft geometry."""
    return _tag(mesh, geometry, _read_sweep)


def tag_box_shell(mesh, boxes):
    """Store the five exact SDK components before visual union."""
    mesh.metadata[KEY] = dict(
        kind="articraft_box", count=len(mesh.vertices), faces=_faces_digest(mesh.faces),
        signature=_signature(mesh.vertices), raw_min=mesh.bounds[0].tolist(),
        boxes=[box.vertices.tolist() for box in boxes])
    return mesh


def plan(mesh):
    """Return a collision chunk plan for a tagged, unmodified or translated mesh, else None."""
    try:
        data = mesh.metadata.get(KEY) or {}
        if data.get("kind") not in ("lathe", "sweep", "articraft_box"):
            return None
        vertices = np.asarray(mesh.vertices, float)
        if len(vertices) != data["count"] or _faces_digest(mesh.faces) != data["faces"]:
            return None
        low = vertices.min(0)
        if _signature(vertices) != data["signature"]:
            return None
        offset = low - np.asarray(data["raw_min"], float)
        if data["kind"] == "articraft_box":
            boxes = data["boxes"]
            return _Plan("articraft_box", len(boxes), len(boxes), lambda count: boxes, offset)
        if data["kind"] == "lathe":
            parts, segments = _lathe_parts(data["profile"]), int(data["segments"])
            if parts is None:
                return None
            return _Plan("lathe", 25, 7, lambda count: _lathe_chunks(parts, segments, count), offset)
        rings = np.asarray(data["rings"], float)
        preferred = min(7, len(rings) - 1)
        return _Plan("sweep", preferred, min(3, preferred), lambda count: _sweep_chunks(rings, count), offset)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, np.linalg.LinAlgError):
        return None
