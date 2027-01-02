"""Example deterministic handled-vessel generator with material variation."""

import math
import random
import numpy as np
import trimesh


def _solid(rings):
    vertices = np.concatenate(rings)
    faces = []
    start = 0
    for current, following in zip(rings[:-1], rings[1:]):
        next_start = start + len(current)
        count = max(len(current), len(following))
        for sector in range(count):
            after = (sector + 1) % count
            if len(current) == 1:
                faces.append((start, next_start + after, next_start + sector))
            elif len(following) == 1:
                faces.append((start + sector, start + after, next_start))
            else:
                faces.extend(((start + sector, start + after, next_start + after),
                              (start + sector, next_start + after, next_start + sector)))
        start = next_start
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def build(seed: int):
    seed = int(seed)
    rng = random.Random(seed)
    code = seed % 100
    family, variant = divmod(code, 10)
    names = ("cylinder", "tapered", "flared", "barrel", "rounded_bottom",
             "waisted", "rounded_square", "oval", "squat", "tall")
    ranges = ((85, 112, 35, 45), (90, 125, 37, 47),
              (90, 120, 37, 47), (85, 108, 37, 47),
              (80, 108, 37, 47), (90, 118, 37, 47),
              (85, 115, 33, 43), (85, 115, 39, 49),
              (72, 87, 44, 50), (110, 130, 32, 39))
    low, high, narrow, wide = ranges[family]
    height = (low + (high - low) * (variant + rng.uniform(.25, .75)) / 10) / 1000
    radius = rng.uniform(narrow, wide) / 1000
    body_finish = finish(seed, "body")
    material = body_finish["material_family"]
    gauges = {"ceramic": (.0032, .0056, .0055, .0085, .0038, .0060, .0036, .0060),
              "polypropylene": (.0018, .0030, .0025, .0040, .0032, .0050, .0030, .0050),
              "borosilicate glass": (.0020, .0034, .0035, .0060, .0035, .0055, .0034, .0055),
              "stainless steel": (.0008, .0014, .0010, .0020, .0025, .0040, .0024, .0040)}
    gauge = gauges.get(material, gauges["ceramic"])
    wall = min(max(rng.uniform(gauge[0], gauge[1]), .0008), .0060)
    floor_depth = min(max(rng.uniform(gauge[2], gauge[3]), .0010, wall), .0090)
    aspect = rng.uniform(.78, .91) if family == 7 else 1.
    power = rng.uniform(3.3, 4.3) if family == 6 else 2.
    rounding = min(rng.uniform(.012, .020) if family == 4
                   else rng.uniform(.004, .010), .18 * height)
    base_kind = variant % 3
    foot = rng.uniform(.0018, .0036) if base_kind else 0.
    floor = foot + floor_depth
    base_z = foot + rounding
    top = height - wall / 2
    corner = max(.004, rounding - floor_depth + .001)

    def rad(level):
        fraction = level / height
        factors = (1., .78 + .22 * fraction,
                   .84 + .08 * fraction + .08 * fraction ** 4,
                   .87 + .13 * math.sin(math.pi * fraction),
                   .97 + .03 * fraction,
                   .90 + .10 * (2 * fraction - 1) ** 2,
                   .88 + .12 * fraction, .90 + .10 * fraction,
                   .93 + .07 * fraction, .80 + .20 * fraction)
        return radius * factors[family]

    phase = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    cosine, sine = np.cos(phase), np.sin(phase)
    section = np.column_stack((np.sign(cosine) * abs(cosine) ** (2 / power),
                               aspect * np.sign(sine) * abs(sine) ** (2 / power)))
    area = .5 * float(np.sum(section[:, 0] *
                            (np.roll(section[:, 1], -1) - np.roll(section[:, 1], 1))))

    for attempt in range(4):
        base_rad = rad(base_z) - rounding
        profile = [(0., foot)]
        if foot:
            inner_ratio, outer_ratio = (.65, .87) if base_kind == 1 else (.80, .97)
            profile += [(base_rad * inner_ratio, foot),
                        (base_rad * inner_ratio, 0.),
                        (base_rad * outer_ratio, 0.),
                        (base_rad * outer_ratio, foot)]
        profile.append((base_rad, foot))
        profile += [(base_rad + rounding * math.cos(angle),
                     base_z + rounding * math.sin(angle))
                    for angle in np.linspace(-math.pi / 2, 0, 11)[1:]]
        profile += [(rad(level), level)
                    for level in np.linspace(base_z, top, 28)[1:]]
        lip = [(rad(top) - wall / 2 + wall / 2 * math.cos(angle),
                top + wall / 2 * math.sin(angle))
               for angle in np.linspace(0, math.pi, 13)]
        inside = [(rad(level) - wall, level)
                  for level in np.linspace(top, floor + corner, 28)[1:]]
        inner_rad = rad(floor + corner) - wall
        inside += [(inner_rad - corner + corner * math.cos(angle),
                    floor + corner + corner * math.sin(angle))
                   for angle in np.linspace(0, -math.pi / 2, 11)[1:]]
        inside.append((0., floor))
        profile += lip[1:] + inside
        cavity = np.asarray(lip[6:] + inside)
        lower, upper = cavity[:-1, 0], cavity[1:, 0]
        capacity = float(area * np.sum(-np.diff(cavity[:, 1]) *
                                      (lower ** 2 + lower * upper + upper ** 2) / 3))
        if .00018 <= capacity <= .00050:
            break
        target = min(max(capacity, .00020), .00047)
        radius = min(.0515, max(.030, radius * math.sqrt(target / capacity)))
    else:
        raise ValueError("Unable to construct household-scale cavity")

    body = _solid([np.column_stack((ring_rad * section, np.full(96, level)))
                   if ring_rad > 0 else np.array([[0., 0., level]])
                   for ring_rad, level in profile])

    stock = min(max(rng.uniform(gauge[4], gauge[5]), .0020), .0060)
    stock_y = min(max(rng.uniform(gauge[6], gauge[7]), .0020), .0060)
    root_low = max(.012, base_z + .004)
    root_top = height - rng.uniform(.008, .014)
    separation = min(max(height * rng.uniform(.50, .69), .032 + 2 * stock),
                     root_top - root_low)
    root_bottom = root_top - separation
    roots = (rad(root_top) - .65 * wall, rad(root_bottom) - .65 * wall)
    styles = ("compact_D", "elongated_D", "rounded_square", "oval", "swept")
    style = variant % 5
    handle_power = (2.8, 2.4, 3.8, 2., 2.6)[style]
    aperture = rng.uniform(.024, .040)
    reach = radius - min(roots) + aperture + stock
    angles = np.linspace(0, math.pi, 129)
    cosine = np.cos(angles)
    vertical = np.sign(cosine) * abs(cosine) ** (2 / handle_power)
    levels = (root_top + root_bottom) / 2 + separation / 2 * vertical
    blend = (root_top - levels) / separation
    skew = rng.uniform(.08, .15) if style == 4 else 0.
    lateral = ((1 - blend) * roots[0] + blend * roots[1] +
               reach * np.sin(angles) ** (2 / handle_power) * (1 + skew * cosine))
    curve = np.column_stack((lateral, levels))
    shoulder_radius = stock * (1.45, 1.55, 1.35, 1.65, 1.50)[style]
    shoulder_end = curve[64].copy()
    arm_length = shoulder_end[0] - roots[0] - shoulder_radius
    drop_length = root_top - shoulder_end[1] - shoulder_radius
    turn_length = math.pi * shoulder_radius / 2
    travel = np.linspace(0., arm_length + turn_length + drop_length, 65)
    turn = np.clip(travel - arm_length, 0., turn_length) / shoulder_radius
    upper_x = roots[0] + np.minimum(travel, arm_length) + shoulder_radius * np.sin(turn)
    upper_z = (root_top - shoulder_radius * (1 - np.cos(turn)) -
               np.maximum(travel - arm_length - turn_length, 0.))
    arch = stock * (0., .15, 0., .40, .25)[style]
    upper_z += arch * np.sin(math.pi * np.minimum(travel / arm_length, 1.)) ** 2
    curve[:65] = np.column_stack((upper_x, upper_z))
    lateral, levels = curve[:, 0], curve[:, 1]
    before, after = np.diff(curve, axis=0)[:-1], np.diff(curve, axis=0)[1:]
    cross = abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
    lengths = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    lengths *= np.linalg.norm(before + after, axis=1)
    curved = cross > 1e-14
    bend_radius = lengths[curved] / (2 * cross[curved])
    stock = min(stock, .72 * float(bend_radius.min()))

    tangent = np.gradient(curve, axis=0)
    tangent[0], tangent[-1] = (1., 0.), (-1., 0.)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normals = np.column_stack((tangent[:, 1], np.zeros(129), -tangent[:, 0]))
    centers = np.column_stack((lateral, np.zeros(129), levels))
    flare = 1 + .24 * abs(2 * angles / math.pi - 1) ** 6
    phase = np.linspace(0, 2 * math.pi, 20, endpoint=False)
    rings = [center + stock * flare[index] * np.cos(phase)[:, None] * normals[index] +
             stock_y * flare[index] * np.sin(phase)[:, None] * np.array([0., 1., 0.])
             for index, center in enumerate(centers)]
    handle = _solid([centers[:1]] + rings + [centers[-1:]])

    palette = ((238, 237, 230, 255), (115, 150, 184, 255),
               (20, 68, 82, 255), (215, 204, 193, 255),
               (224, 190, 32, 255), (179, 184, 168, 255))
    color = palette[variant % len(palette)]
    body.visual.face_colors = color
    handle.visual.face_colors = color
    assert body.is_volume and handle.is_volume
    density = float(body_finish["density_kg_m3"])
    params = {
        "seed": seed, "family": names[family], "variant": variant,
        "height_m": height, "body_width_m": 2 * radius,
        "aspect": aspect, "section_power": power,
        "material_family": material,
        "wall_m": wall, "floor_m": floor_depth,
        "base": ("flat", "foot_ring", "recessed")[base_kind],
        "capacity_ml": capacity * 1e6,
        "handle_style": styles[style],
        "handle_stock_m": [2 * stock, 2 * stock_y],
        "root_separation_m": separation,
        "color_rgba": list(color),
    }
    hc = handle.bounds.mean(axis=0)
    band = handle.vertices[np.abs(handle.vertices[:, 2] - hc[2]) < .04 * handle.extents[2]]
    outer = band[band[:, 0] >= band[:, 0].max() - 2 * stock - 1e-6]
    grip = (outer.min(axis=0) + outer.max(axis=0)) / 2
    sites = dict(bottom_center=dict(pos=[0, 0, 0]), rim_center=dict(pos=[0, 0, float(body.bounds[1, 2])]),
                 handle_center=dict(pos=hc.tolist()),
                 handle_grasp_axis=dict(pos=grip.tolist(), xyaxes=[1, 0, 0, 0, 0, 1]))
    return dict(parts={"body": body, "handle": handle},
                finishes={part: finish(seed, part) for part in ("body", "handle")},
                sites=sites, metadata=params, joints=[])

import json

_MATERIALS = (
    {
        "material_family": "ceramic",
        "metallic": 0, "roughness": 0.26,
        "rgba": [0.92, 0.90, 0.86, 1.0],
        "specular": 0.35,
        "shininess": 0.6,
        "density_kg_m3": 2300.0,
        "friction": [0.6, 0.005, 0.0001],
    },
    {
        "material_family": "polypropylene",
        "metallic": 0, "roughness": 0.57,
        "rgba": [0.85, 0.85, 0.82, 1.0],
        "specular": 0.15,
        "shininess": 0.3,
        "density_kg_m3": 900.0,
        "friction": [0.4, 0.005, 0.0001],
    },
    {
        "material_family": "borosilicate glass",
        "metallic": 0, "roughness": 0.08,
        "rgba": [0.88, 0.94, 0.95, 0.35],
        "specular": 0.9,
        "shininess": 0.95,
        "density_kg_m3": 2230.0,
        "friction": [0.5, 0.005, 0.0001],
    },
    {
        "material_family": "stainless steel",
        "metallic": 1, "roughness": 0.24,
        "rgba": [0.70, 0.71, 0.73, 1.0],
        "specular": 0.8,
        "shininess": 0.85,
        "density_kg_m3": 7900.0,
        "friction": [0.45, 0.005, 0.0001],
    },
)

_PARTS = ("body", "handle")

_SOLREF = [0.006, 1.0]
_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]


def _select_index(seed):
    if isinstance(seed, bool):
        seed = int(seed)
    if isinstance(seed, int):
        return seed % len(_MATERIALS)
    text = json.dumps(seed, sort_keys=True, default=str)
    value = 0
    for byte in text.encode("utf-8"):
        value = (value * 131 + byte) % 2147483647
    return value % len(_MATERIALS)


def finish(seed, part):
    part_name = str(part).strip().lower()
    if part_name not in _PARTS:
        raise ValueError("part must be one of: " + ", ".join(_PARTS))
    base = _MATERIALS[_select_index(seed)]
    result = {
        "part": part_name,
        "material_family": base["material_family"],
        "rgba": [float(component) for component in base["rgba"]],
        "metallic": base["metallic"], "roughness": base["roughness"],
        "specular": float(base["specular"]),
        "shininess": float(base["shininess"]),
        "density_kg_m3": float(base["density_kg_m3"]),
        "friction": [float(component) for component in base["friction"]],
        "friction_note": "approximate",
        "solref": list(_SOLREF),
        "solimp": list(_SOLIMP),
        "contact_note": "approximate",
    }
    return json.loads(json.dumps(result))
