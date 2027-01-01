import random
from asset_loop.sdk import box, cylinder, finish, joint

COMPONENT_PLAN = {
    "shell": {"names": ["base", "cooktop", "side_left", "side_right", "back", "kick", "floor"], "count": 7},
    "backguard": {"names": ["backguard"], "mount": "shell"},
    "display": {"names": ["display"], "mount": "backguard"},
    "rack_frame": {"pattern": r"rack_rail_(front|back)", "count": 2, "mount": "shell"},
    "rack_bars": {"pattern": r"rack_bar_\d+", "count": "rack_bar_count", "mount": "rack_frame"},
    "burner_bases": {"pattern": r"burner_base_\d+", "count": "burner_count", "mount": "shell"},
    "knobs": {"pattern": r"knob_\d+", "count": "burner_count", "mount": "backguard"},
    "door_frame": {"pattern": r"door_frame_(left|right|top|bottom)", "count": 4, "mount": "shell"},
    "door_glass": {"names": ["door_glass"], "mount": "door_frame"},
    "handle_roots": {"pattern": r"handle_root_(left|right)", "count": 2, "mount": "door_frame"},
    "handle_bar": {"names": ["handle_bar"], "mount": "handle_roots"},
}


def _add(a, link, name, mesh, fin):
    a["parts"][name] = mesh
    a["finishes"][name] = fin
    a["links"].setdefault(link, []).append(name)


def build(seed):
    r = random.Random(seed)
    a = dict(parts={}, finishes={}, metadata=dict(parameters={}), joints=[], links={})
    w, d, h, t, ov = r.uniform(.6, .78), r.uniform(.6, .68), r.uniform(.88, .94), .02, .001
    nb, nr = r.choice([4, 5]), 3
    v = r.uniform(.78, .92)
    # Insulated sandwich panels use effective densities including voids.
    shell = finish("steel", rgba=[v, v, v + .01, 1], density_kg_m3=540,
                   solref=[.004, 1.], solimp=[.98, .999, .001, .5, 2.])
    dark = finish("steel", rgba=[.12, .12, .13, 1], density_kg_m3=7900, roughness=.6)
    wire = finish("steel", rgba=[.75, .75, .77, 1], density_kg_m3=7900)
    black = finish("plastic", rgba=[.06, .06, .06, 1], density_kg_m3=900)
    glass = finish("glass", rgba=[.12, .15, .18, .4], density_kg_m3=2230, roughness=.05, specular=.9)
    disp = finish("plastic", rgba=[.05, .35, .6, 1], density_kg_m3=900)
    fy, iw, kz = -d / 2, w - 2 * t, r.uniform(.08, .11)

    def S(n, e, c, f=shell):
        _add(a, "base", n, box(e, c), f)

    S("base", (w, d, t), (0, 0, t / 2))
    S("cooktop", (w, d, t), (0, 0, h - t / 2))
    for n, x in (("side_left", -w / 2 + t / 2), ("side_right", w / 2 - t / 2)):
        S(n, (t, d, h - 2 * t + 2 * ov), (x, 0, h / 2))
    S("back", (iw + 2 * ov, t, h - 2 * t + 2 * ov), (0, d / 2 - t / 2, h / 2))
    S("kick", (iw + 2 * ov, t, kz - t - .012), (0, fy + t / 2, (t + kz + .012) / 2))
    S("floor", (iw + 2 * ov, d - t + ov, t), (0, (-t + ov) / 2, kz - t / 2))
    # door extents and rack height
    x0, x1, z0, z1, td = -w / 2 + .003, w / 2 - .003, kz + .003, h - t - .004, .04
    rz = kz + (z1 - kz) * r.uniform(.35, .5)
    ry0, ry1 = fy + .05, d / 2 - t - .02
    ly, cy, rr = ry1 - ry0, (ry0 + ry1) / 2, .004
    rx, zr = iw / 2, rz
    for n, y in (("rack_rail_front", ry0 + rr), ("rack_rail_back", ry1 - rr)):
        _add(a, "base", n, cylinder(rr, 2 * rx + 2 * rr, (0, y, zr), (1, 0, 0)), wire)
    for i in range(nr):
        x = -rx + (i + 1) * 2 * rx / (nr + 1)
        _add(a, "base", "rack_bar_%d" % i, cylinder(.003, ly - 2 * rr, (x, cy, zr), (0, 1, 0)), wire)
    # backguard with display and burner controls
    bd, bh = .06, r.uniform(.1, .14)
    gy, kzc = d / 2 - bd, h + bh / 2
    S("backguard", (w, bd, bh + ov), (0, d / 2 - bd / 2, h + bh / 2 - ov / 2))
    S("display", (w * .16, .006, bh * .35), (w * .33, gy - .002, h + bh * .55), disp)
    # burners on cooktop
    span = gy - fy
    pos = [(sx * w * .25, fy + f * span) for f in (.25, .72) for sx in (-1, 1)]
    if nb == 5:
        pos.append((0, fy + .485 * span))
    for i, (bx, by) in enumerate(pos):
        rb = .05 if i % 2 == 0 else .04
        _add(a, "base", "burner_base_%d" % i, cylinder(rb, .014, (bx, by, h + .007 - ov)), dark)
        kx = -w * .4 + i * w * .6 / (nb - 1)
        ky = gy + .001
        k = "knob_%d" % i
        _add(a, "base", k, cylinder(.018, .026, (kx, ky - .013, kzc), (0, 1, 0)), black)
    # bottom-hinged door with framed window and pull handle
    # Pivot at the rear lower edge where the frame meets the cabinet.
    yb = fy
    yf, dc, fb = yb - td, yb - td / 2, .07

    def D(n, e, c, f=shell):
        _add(a, "door_frame_bottom", n, box(e, c), f)

    D("door_frame_left", (fb, td, z1 - z0), (x0 + fb / 2, dc, (z0 + z1) / 2))
    D("door_frame_right", (fb, td, z1 - z0), (x1 - fb / 2, dc, (z0 + z1) / 2))
    ix = x1 - x0 - 2 * fb + 2 * ov
    D("door_frame_bottom", (ix, td, fb), (0, dc, z0 + fb / 2))
    D("door_frame_top", (ix, td, fb * 1.6), (0, dc, z1 - fb * .8))
    gz0, gz1 = z0 + fb, z1 - fb * 1.6
    D("door_glass", (ix + .008, td * .12, gz1 - gz0 + .01), (0, dc, (gz0 + gz1) / 2), glass)
    hx, hz = (x1 - x0) * .36, z1 - fb * .8
    for n, s in (("handle_root_left", -1), ("handle_root_right", 1)):
        _add(a, "door_frame_bottom", n, cylinder(.008, .05, (s * hx, yf - .025 + ov, hz), (0, 1, 0)), wire)
    _add(a, "door_frame_bottom", "handle_bar", cylinder(.013, 2 * hx + .05, (0, yf - .059, hz), (1, 0, 0)), wire)
    a["joints"].append(joint("door_hinge", "base", "door_frame_bottom", "hinge", (0, yb - .012, z0), (1, 0, 0), (0.0, 1.5), .5, .05))
    a["metadata"]["parameters"] = dict(width=w, depth=d, height=h, burner_count=nb,
                                       rack_bar_count=nr, rack_height=rz)
    a["metadata"]["couplings"] = {"knob_%d" % i: "burner_base_%d" % i for i in range(nb)}
    return a
