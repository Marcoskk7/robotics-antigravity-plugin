"""Reusable parametric sub-assemblies for procedural Asset Loop generators.

Units are metres. +Z is up and the front faces -Y. Each function returns a
dict that maps f"{prefix}_{part}" to a watertight trimesh. Touching parts
overlap by OVERLAP so contact checks register real contact.
"""
import math
import numpy as np
import trimesh
from . import box, cylinder
from .geometry import rounded_box

OVERLAP = 0.001
_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def _check(**values):
    for name, value in values.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be positive and finite, got {value!r}")


def _vec(point):
    point = np.asarray(point, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"Expected a finite 3D point, got {point!r}")
    return point


def _plate(width, height, thickness, radius, center):
    """Make a plate in the XZ plane, with its thickness along Y and optional rounded XZ corners."""
    if radius <= 0:
        return box((width, thickness, height), center)
    if radius >= min(width, height) / 2:
        raise ValueError("corner_radius too large for plate")
    mesh = rounded_box((width, height, thickness), radius)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, _X))
    return mesh.apply_translation(center)


def handle_with_mounts(prefix="handle", anchor=(0, 0, 0), length=0.12, standoff=0.025,
                       grip_radius=0.006, mount_radius=0.007, vertical=False):
    """Make a bar handle on a surface that faces -Y.

    anchor: point on the mounting face, midway between the two mounts. The face
    is the plane y=anchor.y. The grip axis sits at y=anchor.y-standoff. The grip
    runs along X, or along Z when vertical=True. Each mount runs from slightly
    inside the face to the grip axis.
    """
    a = _vec(anchor)
    _check(length=length, standoff=standoff, grip_radius=grip_radius, mount_radius=mount_radius)
    if length <= 4 * mount_radius or standoff <= grip_radius + OVERLAP:
        raise ValueError("handle length too short or standoff too small")
    along = np.array(_Z if vertical else _X)
    parts = {f"{prefix}_grip": cylinder(grip_radius, length, a + (0, -standoff, 0), along)}
    for tag, sign in (("mount_a", -1), ("mount_b", 1)):
        c = a + along * sign * (length / 2 - mount_radius) + (0, (OVERLAP - standoff) / 2, 0)
        parts[f"{prefix}_{tag}"] = cylinder(mount_radius, standoff + OVERLAP, c, _Y)
    return parts


def wheel_assembly(prefix="wheel", center=(0, 0, 0), radius=0.04, width=0.02, hub_radius=None,
                   axle_radius=None, axle_length=None, axis=_X):
    """Make a tire, hub and axle that share one spin axis.

    center: wheel center, which is also the axle midpoint. axis: spin direction.
    The hub stands 2 mm proud of each tire face. The axle extends beyond the hub.
    """
    c, ax = _vec(center), _vec(axis)
    hub_radius = 0.45 * radius if hub_radius is None else hub_radius
    axle_radius = 0.15 * radius if axle_radius is None else axle_radius
    axle_length = 2.0 * width if axle_length is None else axle_length
    _check(radius=radius, width=width, hub_radius=hub_radius, axle_radius=axle_radius,
           axle_length=axle_length, axis_norm=float(np.linalg.norm(ax)))
    if not axle_radius < hub_radius < radius or axle_length <= width + 0.004:
        raise ValueError("need axle_radius < hub_radius < radius and axle_length > hub width")
    return {f"{prefix}_tire": cylinder(radius, width, c, ax),
            f"{prefix}_hub": cylinder(hub_radius, width + 0.004, c, ax),
            f"{prefix}_axle": cylinder(axle_radius, axle_length, c, ax)}


def telescopic_rail(prefix="rail", rear=(0, 0, 0), length=0.4, height=0.035, thickness=0.012,
                    stages=3, extension=0.0, inward=1.0):
    """Make a nested drawer slide along Y that extends toward the front (-Y).

    rear: center of the rear end face of the outer, fixed stage. Stage i shifts
    toward sign(inward)*X by i*thickness/2, so neighbours share half their
    thickness. Each stage is 15% shorter in Z than the one outside it. Each stage
    slides forward by extension/(stages-1) relative to its outer neighbour.
    """
    r = _vec(rear)
    _check(length=length, height=height, thickness=thickness)
    if not isinstance(stages, int) or not 2 <= stages <= 6:
        raise ValueError("stages must be an int in [2, 6]")
    step = extension / (stages - 1)
    if not np.isfinite([extension, inward]).all() or extension < 0 or step > 0.75 * length:
        raise ValueError("extension must be >= 0 and keep each stage overlapping its neighbour")
    side = 1.0 if inward >= 0 else -1.0
    parts = {}
    for i in range(stages):
        c = r + (side * i * thickness / 2, -length / 2 - i * step, 0)
        parts[f"{prefix}_{'outer' if i == 0 else f'stage{i}'}"] = box(
            (thickness, length, height * (1 - 0.15 * i)), c)
    return parts


def framed_panel(prefix="door", center=(0, 0, 0), width=0.4, height=0.5, frame=0.04, depth=0.02,
                 panel_thickness=None, recess=0.004, corner_radius=0.0):
    """Make a rectangular frame with an inset panel in the XZ plane.

    center: center of the frame's bounding box. The front face is at
    y=center.y-depth/2. The panel front sits `recess` behind that face. The panel
    reaches OVERLAP into the stiles and rails. corner_radius rounds the panel only.
    """
    c = _vec(center)
    panel_thickness = 0.5 * depth if panel_thickness is None else panel_thickness
    _check(width=width, height=height, frame=frame, depth=depth, panel_thickness=panel_thickness)
    if min(width, height) <= 2 * frame + 0.01 or recess < 0 or recess + panel_thickness > depth:
        raise ValueError("frame too wide or panel does not fit inside frame depth")
    inner_w, inner_h = width - 2 * frame, height - 2 * frame
    parts = {}
    for tag, sx in (("stile_left", -1), ("stile_right", 1)):
        parts[f"{prefix}_{tag}"] = box((frame, depth, height), c + (sx * (width - frame) / 2, 0, 0))
    for tag, sz in (("rail_bottom", -1), ("rail_top", 1)):
        parts[f"{prefix}_{tag}"] = box((inner_w + 2 * OVERLAP, depth, frame),
                                       c + (0, 0, sz * (height - frame) / 2))
    pc = c + (0, -depth / 2 + recess + panel_thickness / 2, 0)
    parts[f"{prefix}_panel"] = _plate(inner_w + 2 * OVERLAP, inner_h + 2 * OVERLAP,
                                      panel_thickness, corner_radius, pc)
    return parts


def drawer_assembly(prefix="drawer", front_origin=(0, 0, 0), width=0.4, depth=0.45, height=0.15,
                    wall=0.012, front_thickness=0.02, reveal=0.01, open_distance=0.0,
                    handle=True, corner_radius=0.004):
    """Make an open-top drawer box with a front panel and an optional handle.

    front_origin: when the drawer is closed, the bottom-center of the box front.
    Here x is the box center, y is the rear face of the front panel, and z is the
    underside of the floor. The box fills y in [y0, y0+depth]. The front panel
    overhangs by `reveal` on the left, right and top. open_distance slides the
    whole drawer toward -Y.
    """
    o = _vec(front_origin) + (0, -open_distance, 0)
    _check(width=width, depth=depth, height=height, wall=wall, front_thickness=front_thickness)
    if open_distance < 0 or reveal < 0 or 3 * wall >= min(width, depth, height):
        raise ValueError("invalid open_distance/reveal or walls too thick")
    x, y0, z0 = o
    parts = {f"{prefix}_floor": box((width, depth, wall), (x, y0 + depth / 2, z0 + wall / 2)),
             f"{prefix}_back": box((width, wall, height), (x, y0 + depth - wall / 2, z0 + height / 2))}
    for tag, sx in (("side_left", -1), ("side_right", 1)):
        parts[f"{prefix}_{tag}"] = box((wall, depth, height),
                                       (x + sx * (width - wall) / 2, y0 + depth / 2, z0 + height / 2))
    front_h = height + reveal
    parts[f"{prefix}_front"] = _plate(width + 2 * reveal, front_h, front_thickness, corner_radius,
                                      (x, y0 - front_thickness / 2 + OVERLAP, z0 + front_h / 2))
    if handle:
        anchor = (x, y0 - front_thickness + OVERLAP, z0 + 0.6 * front_h)
        parts.update(handle_with_mounts(f"{prefix}_handle", anchor, length=min(0.6 * width, 0.16)))
    return parts


def control_panel(prefix="controls", center=(0, 0, 0), width=0.3, height=0.08, depth=0.03, knobs=3,
                  buttons=2, knob_radius=0.012, knob_depth=0.018, button_size=0.014,
                  button_depth=0.006, corner_radius=0.006):
    """Make a fascia plate with a row of knobs, then buttons, on its -Y face.

    center: center of the fascia box. The face is at y=center.y-depth/2. The
    controls sit on z=center.z, spaced evenly at pitch width/(n+1), with knobs
    first and then buttons from -X to +X. Each control extends OVERLAP into the face.
    """
    c = _vec(center)
    _check(width=width, height=height, depth=depth, knob_radius=knob_radius, knob_depth=knob_depth,
           button_size=button_size, button_depth=button_depth)
    n = knobs + buttons
    if not (isinstance(knobs, int) and isinstance(buttons, int)) or knobs < 0 or buttons < 0 or n < 1:
        raise ValueError("knobs/buttons must be non-negative ints with at least one control")
    pitch, size = width / (n + 1), max(2 * knob_radius, button_size)
    if size > 0.9 * pitch or size > 0.9 * height:
        raise ValueError("controls do not fit on the fascia")
    parts = {f"{prefix}_fascia": _plate(width, height, depth, corner_radius, c)}
    face = c[1] - depth / 2
    for i in range(n):
        px = c[0] - width / 2 + (i + 1) * pitch
        if i < knobs:
            parts[f"{prefix}_knob{i}"] = cylinder(knob_radius, knob_depth + OVERLAP,
                                                  (px, face - (knob_depth - OVERLAP) / 2, c[2]), _Y)
        else:
            parts[f"{prefix}_button{i - knobs}"] = box(
                (button_size, button_depth + OVERLAP, button_size),
                (px, face - (button_depth - OVERLAP) / 2, c[2]))
    return parts


def support_feet(prefix="foot", top_center=(0, 0, 0), footprint=(0.4, 0.3), counts=(2, 2),
                 radius=0.015, height=0.03, inset=0.03, pad_height=0.004):
    """Make a grid of cylindrical feet, with optional rubber pads, under a body.

    top_center: center of the supported body's underside, in the plane z=top_center.z.
    The foot axes are inset from the footprint edges (X, Y extents). Each foot
    reaches OVERLAP up into the body. The underside of the assembly is at
    z=top_center.z-height. A count of 1 centers that row.
    """
    t = _vec(top_center)
    (fx, fy), (nx, ny) = footprint, counts
    _check(fx=fx, fy=fy, radius=radius, height=height, inset=inset)
    if not all(isinstance(k, int) and k >= 1 for k in (nx, ny)):
        raise ValueError("counts must be positive ints")
    if inset < 1.15 * radius or min(fx, fy) <= 2 * inset or not 0 <= pad_height < 0.5 * height:
        raise ValueError("inset must clear the pad, footprint must exceed 2*inset, pad_height in [0, height/2)")
    xs = np.linspace(-fx / 2 + inset, fx / 2 - inset, nx) if nx > 1 else [0.0]
    ys = np.linspace(-fy / 2 + inset, fy / 2 - inset, ny) if ny > 1 else [0.0]
    bottom = t[2] - height
    low = bottom + pad_height - (OVERLAP if pad_height else 0.0)
    parts = {}
    for i, dx in enumerate(xs):
        for j, dy in enumerate(ys):
            x, y = t[0] + dx, t[1] + dy
            top = t[2] + OVERLAP
            parts[f"{prefix}_{i}_{j}"] = cylinder(radius, top - low, (x, y, (top + low) / 2))
            if pad_height:
                parts[f"{prefix}_{i}_{j}_pad"] = cylinder(1.15 * radius, pad_height,
                                                          (x, y, bottom + pad_height / 2))
    return parts
