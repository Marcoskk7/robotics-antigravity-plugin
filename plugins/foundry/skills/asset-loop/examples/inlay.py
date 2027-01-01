"""Polymer block with an embedded ballast insert and a thin printed label."""
import random

from asset_loop.sdk import box, finish


def build(seed):
    width = random.Random(seed).uniform(.08, .12)
    return dict(
        parts=dict(case=box((width, .06, .03), (0, 0, .015)),
                   ballast=box((.04, .025, .01), (0, 0, .012)),
                   label=box((.03, .01, .0002), (0, 0, .03))),
        finishes=dict(case=finish("plastic"),
                      ballast=finish("steel", friction=finish("plastic")["friction"]),
                      label=finish("plastic", rgba=[.96, .96, .96, 1.])),
        roles={"ballast": "accessory", "label": "decoration"},
        collision_parent={"ballast": "case"},
        metadata={"parameters": {"width": width}})
