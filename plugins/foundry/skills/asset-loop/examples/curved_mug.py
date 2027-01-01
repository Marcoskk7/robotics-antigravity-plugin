import math
import random



from asset_loop.sdk import finish
from asset_loop.sdk import geometry as g

COMPONENT_PLAN = {"body": {"names": ["body"]},
                  "handle": {"names": ["handle"], "mount": "body"}}


def _curve(fn):
    return g.adaptive_curve(fn, minimum=14, maximum=32, error=0.00005)


def build(seed):
    rng = random.Random(seed)
    r0 = rng.uniform(0.034, 0.040)
    R = r0 * rng.uniform(1.04, 1.12)
    H = rng.uniform(0.085, 0.105)
    bulge = rng.uniform(0.002, 0.004)
    w, f = 0.004, 0.007

    def rad(u):
        return r0 + (R - r0) * u + bulge * math.sin(math.pi * u)

    outer = _curve(lambda t: (rad(t), H * t))
    inner = _curve(lambda t: (rad(1 - t * (1 - f / H)) - w, H - t * (H - f)))
    body = g.lathe([(0., 0.), *outer, *inner, (0., f)])

    z0, z1 = H * rng.uniform(0.22, 0.28), H * rng.uniform(0.76, 0.82)
    inset = w * 0.6
    x0, x1 = rad(z0 / H) - inset, rad(z1 / H) - inset
    reach = rng.uniform(0.026, 0.034)
    zm, hz = (z0 + z1) / 2, (z1 - z0) / 2

    def centerline(t):
        x = x1 + (x0 - x1) * t + reach * math.sin(math.pi * t)
        return x, 0., zm + hz * math.cos(math.pi * t)

    path = _curve(centerline)
    ha, hb = rng.uniform(0.0040, 0.0048), rng.uniform(0.0058, 0.0068)
    ellipse = [(ha * math.cos(2 * math.pi * i / 24),
                hb * math.sin(2 * math.pi * i / 24)) for i in range(24)]
    handle = g.sweep(ellipse, path, up_hint=(0, 1, 0))

    base = [0.92, 0.88, 0.80]
    col = [min(1.0, max(0.0, c + rng.uniform(-0.06, 0.06))) for c in base]
    ceramic = finish("ceramic", rgba=col + [1.0])
    return dict(
        parts=dict(body=body, handle=handle),
        finishes=dict(body=ceramic, handle=ceramic),
        metadata=dict(parameters=dict(
            base_radius=r0, top_radius=R, height=H, bulge=bulge, wall=w,
            floor=f, handle_reach=reach, handle_low=z0, handle_high=z1,
            handle_section=(ha, hb), root_inset=inset)))
