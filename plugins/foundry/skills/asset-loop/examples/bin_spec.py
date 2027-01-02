"""A parameterized open storage bin. Dimensions in metres."""
from asset_loop.sdk import finish
from asset_loop.sdk.geometry import hollow_box
from asset_loop.sdk.parameters import (ActiveWhen, Derived, GeneratorSpec, RelativeUniformFloat,
                                       UniformChoice, UniformFloat, UniformInt)

COMPONENT_PLAN = {"body": {"names": ["body"]}}

GENERATOR_SPEC = GeneratorSpec([
    UniformFloat("width", .12, .20),
    RelativeUniformFloat("depth", "width", .6, .9),
    RelativeUniformFloat("height", "width", .35, .55),
    UniformChoice("material", ["wood", "plastic"]),
    UniformInt("ply_mm", 6, 9, active_when=ActiveWhen("material", ["wood"])),
    Derived("wall", lambda p: p.get("ply_mm", 3) / 1000),
    Derived("capacity_l", lambda p: 1000*p["height"]*p["width"]*p["depth"]),
], constraints={"positive cavity": lambda p: p["height"] > 2*p["wall"]},
   population_checks={"both materials": lambda rows: len({r["material"] for r in rows}) == 2})


def build(seed, params=None):
    p = GENERATOR_SPEC.sample(seed) if params is None else params
    body = hollow_box((p["width"], p["depth"], p["height"]), p["wall"], p["wall"])
    return dict(parts={"body": body}, finishes={"body": finish(p["material"])},
                metadata={"parameters": p})
