---
name: asset-intake
description: >-
  Retrieve real MuJoCo task assets on demand: Robosuite objects and arenas
  (MJCF native, pinned GitHub commit) and NVIDIA SimReady USD packages (pinned
  Hugging Face revision, BOM-verified, converted to a MuJoCo MJCF bundle), with
  a physical-usability gate for mass/inertia/jaw clearance. Default asset source
  for any MuJoCo manipulation task built from a natural-language request
  (including one-sentence prompts): task objects and support surfaces must come
  from these libraries or the robot's own table, never hand-written primitives.
  Also defines as-is-first usage and the user-approval workflow before any
  asset modification. Don't use for authoring assets from scratch (use
  blender-creation) or for auditing MJCF (use mujoco-audit).
metadata:
  publisher: marcos
---

# Asset Intake: Robosuite + SimReady → MuJoCo

Capability skill for pulling real assets into a MuJoCo scene instead of
hand-writing box/sphere stand-ins. Both sources are fetched into the local
cache (`$XDG_CACHE_HOME/foundry/assets` or `~/.cache/foundry/assets`; override
the root with `FOUNDRY_ASSET_CACHE`). Nothing is downloaded into the plugin.

## Task asset sourcing (default for natural-language tasks)

Activate this skill for **every** MuJoCo manipulation task built from a user
request, even a one-sentence prompt that does not name assets (for example,
"stack three differently textured blocks on a wooden table and export LeRobot
format"). The task objects and support surfaces are this skill's job, not
something to build from primitives.

- **Task objects** (the things the robot grasps, moves, pushes, or places) must
  be retrieved from Robosuite `objects/` or SimReady packages. The robot arm
  itself is the only exception (it comes from the robot skill).
- **Support surfaces** (table, countertop, bench, mat, platform) must also be
  real library assets with active collision that physically support the objects:
  a Robosuite arena (e.g. `arenas/table_arena.xml`) or a SimReady table /
  countertop. Alternatively, use the robot model's own built-in table and
  record that in the task output.
- **Never hand-write** `box`, `sphere`, `cylinder`, `capsule`, or generated
  meshes as task objects or as the support surface. Never cover a scene or
  asset with a non-colliding thin box, plane, or wood texture to fake a
  tabletop, and never build a collision `box` table by hand.
- Search the environment's asset catalog first when provided (e.g.
  `/opt/asset_catalog.json`), then the pinned library indexes. Fetch assets
  through this skill's scripts and record source library, pinned revision, and
  path in the task output.
- If no suitable library asset exists, stop with `status: "asset_missing"` and
  list what is missing. Do not fall back to primitives.

See [`references/task-asset-sourcing.md`](references/task-asset-sourcing.md) for
discovery, support-surface requirements, and the output record format.

## Asset modification approval (as-is first, multi-turn)

Use retrieved assets **as-is** by default. Placement/pose alignment, real-world
scale calibration, and format conversion (e.g. SimReady USD → MJCF) are allowed
and are not modifications. Anything that changes appearance or physical
behavior—texture/material/color, mass, center of mass, inertia, collision
geometry, joints, or adding/overlaying geometry or skins—is a **modification**
and needs explicit user approval first.

1. **Use the closest asset as-is.** If it differs from the user's description
   (e.g. color or material differs) but still works physically, keep using it
   unchanged and record the gap plus in-library alternatives in
   `description_gaps`.
2. **Only when the as-is asset physically cannot complete the task** (for
   example, a sealed convex hull prevents bowls from nesting), stop before
   changing anything and write `status: "needs_approval"` with
   `proposed_modifications`: per object at most 3 in-library candidates
   (`source`, `asset`, `revision`, `path`, `reason`) plus the exact proposed
   change and its reason. Ask the user and end the turn.
3. **Never self-approve.** In a single-turn environment that cannot deliver a
   reply, the run must end at `needs_approval` with the candidates and proposed
   changes recorded. In a later turn, apply only what the user explicitly
   approved, and record each applied change in `asset_modifications` with the
   approval evidence; everything else stays unchanged.

The exact fields, examples, and rejection behavior are in
[`references/asset-modification-approval.md`](references/asset-modification-approval.md).

## Robosuite (MJCF native, no dependency install)

```python
import sys
sys.path.insert(0, "<plugin>/skills/asset-intake/scripts")
from robosuite_assets import fetch_robosuite_asset

xml = fetch_robosuite_asset("objects/can.xml")        # also meshes + textures
xml = fetch_robosuite_asset("arenas/table_arena.xml")
```

- Pulls from `ARISE-Initiative/robosuite` at a pinned commit
  (`ROBOSUITE_REVISION`); override with `--revision`.
- The XML and every `file=` it references are downloaded preserving relative
  paths, so the XML loads as-is in MuJoCo (`MjModel.from_xml_path`).
- The robosuite package is never installed (avoids its numba/mink/opencv stack).
- Useful entries: `objects/` (`can`, `cereal`, `milk`, `bread`, `bottle`,
  `lemon`, `round-nut`, `square-nut`, `plate-with-hole`, ...) and `arenas/`.

## NVIDIA SimReady USD → MJCF

```bash
# 1. download a SimReady asset package (pinned revision + BOM verification)
python scripts/simready_assets.py fetch --asset food_beverage_can_c01 \
  --revision c87614185fef57102b9c9dc1d44b5fa7a2a5d844

# 2. convert the fetched USD package to a self-contained MJCF bundle
python scripts/simready_assets.py convert \
  ~/.cache/foundry/assets/simready/food_beverage_can_c01 \
  ~/.cache/foundry/assets/simready/food_beverage_can_c01_mjcf \
  --body-name can --freejoint --model-name simready_c01
```

Or in Python:

```python
from simready_assets import fetch_simready_asset, convert_simready_to_mjcf
folder, info = fetch_simready_asset("food_beverage_can_c01")
report = convert_simready_to_mjcf(folder, out_dir,
                                   body_name="can", freejoint=True,
                                   asset="food_beverage_can_c01", revision=info["revision"])
```

Pass the package root (the folder holding `.metadata/`); the `simready_usd`
subdirectory is also accepted. What the converter does (single rigid body +
single active mesh only; anything else raises — multi-part assets such as a
bottle with a separate cap list their meshes in the error):

- selects the `MuJoCo=Enabled` / `PhysX=Disabled` / `Newton=Disabled` variants;
- triangulates polygons preserving per-corner UVs (handles indexed faceVarying
  `st`);
- writes `model.xml`, `meshes/<body>_visual.obj` (with UVs/normals) and
  `meshes/<body>_collision.obj` (convex hull), plus PBR `textures/`;
- reads mass/CoM/inertia from the **body-level** `PhysicsMassAPI`, falling
  back to the mesh-level one when the body has no authored mass (common in
  SimReady); `properties.json` records the prim used as `mass_source_prim`.
  Writes an exact `<inertial>` so the shell mass is preserved;
- maps albedo/normal/ORM textures to MuJoCo material layers (ORM split into
  grayscale roughness/metallic/occlusion PNGs; scalar factors set to 1.0);
- optional `--freejoint` adds `<freejoint name="<body>_free"/>` for a movable
  object body;
- writes `properties.json` (mass, inertia, bbox, watertight, density, …) and
  `conversion_meta.json` (mjc metadata, USD friction, source prims, …).

Dependencies: `usd-core`, `trimesh`, `scipy` (convex hull), `Pillow`, `numpy`,
`mujoco` (e.g. `uv run --with usd-core --with trimesh --with scipy --with Pillow
--with numpy --with mujoco`). Offline tests: `pytest scripts/test_simready_assets.py`.

## Physical gate

`physics_gate.check(properties, max_opening_m, mass_range=None)` checks
finite/positive mass and inertia, inertia triangle, inertia upper bound
`mass * radius_about_com^2`, and jaw clearance (`max_opening_m > max(bbox xy)`).
Mass range is optional (e.g. `(0.035, 0.043)` for the SimReady can). A
watertight asset with `volume_represents_material=True` also gets a volume ×
density check. Use the result to reject an asset before it enters a scene; it
is asset QA, not a task success judge.

## After intake

Run the upstream `mujoco-audit` skill (`scripts/audit_scenarios.py`) on the
converted `model.xml` for a static + 10-scenario physics audit. Attribution
and licenses live in the source packages (SimReady packaging declares
CC-BY-4.0; Robosuite is MIT) — keep them with the dataset notes.
