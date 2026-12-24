# Task asset sourcing

This contract applies to every MuJoCo manipulation task built from a
natural-language request, including a one-sentence prompt that names no assets.
Before building the scene, the agent retrieves the task objects and support
surfaces from the Robosuite and SimReady libraries (via
[`../SKILL.md`](../SKILL.md)) instead of writing stand-in geometry.

## 1. What must come from the libraries

| Scene element | Required source |
| --- | --- |
| Task objects (grasped, moved, pushed, stacked, inserted, placed) | Robosuite `objects/` or a SimReady package |
| Support surfaces (table, countertop, bench, mat, platform, tray) | Robosuite `arenas/` or a SimReady furniture/countertop asset, or the robot model's own built-in table recorded as such |
| Robot arm, gripper, and robot-mounted hardware | Robot skill (exempt from this rule) |

Hand-written `box`, `sphere`, `cylinder`, `capsule`, or generated mesh geometry
is **never** a task object and **never** the support surface. A visual-only
plane or thin `box` with a wood texture is not a tabletop. Do not add a
hand-written collision `box` under or around the scene to act as a table.

## 2. Finding and fetching assets

1. **Search the environment catalog first** when one is provided (for example
   `/opt/asset_catalog.json`, or a path named by `FOUNDRY_ASSET_CATALOG`). It
   lists the available Robosuite and SimReady names for the pinned revisions.
2. **Otherwise browse the pinned library indexes**:
   - Robosuite: pinned commit in `robosuite_assets.py`; useful objects include
     `objects/can.xml`, `objects/cereal.xml`, `objects/milk.xml`,
     `objects/bread.xml`, `objects/bottle.xml`, `objects/lemon.xml`,
     `objects/plate-with-hole.xml`, `objects/round-nut.xml`,
     `objects/square-nut.xml`, `objects/door.xml`, and arenas under `arenas/`.
   - SimReady: the dataset tree at the pinned revision in
     `simready_assets.py` (package names can be listed from the dataset tree
     endpoint); examples of support surfaces include
     `furniture_sideTable_woodenVintage_a01`, `furniture_coffeeTable_a01`,
     `desk_a01`, `fixture_counterTop_laminatedBrown_a01`, and
     `furniture_workbench_standard_d01`.
3. **Fetch with the bundled tools** (`fetch_robosuite_asset`,
   `fetch_simready_asset`, and `convert_simready_to_mjcf`). Keep the pinned
   revision. Do not substitute a hand-built asset when a name is missing from
   the catalog; check nearby names or a different library entry first.
4. **Run the physical gate on retrieved objects** (`physics_gate.check`) before
   they enter a scene. Passing the gate is not permission to edit mass or
   inertia; report a failed asset instead.
5. **Record provenance** for every asset and support surface in the output.

## 3. Support surface rules

- The support surface must be a collidable asset from the library, or the
  robot model's own table. It must actually restrain the task objects under
  gravity: load it, step the simulation, and confirm resting contact height and
  no fall-through.
- A Robosuite arena such as `arenas/table_arena.xml` (or `arenas/bins_arena.xml`
  where its topology fits) is a valid support surface. A SimReady table,
  desk, countertop, or workbench is also valid once converted with its
  collision geometry active.
- If the robot model already includes a table (for example the dual-arm xArm6
  asset), that table may be used as-is and must be written in the output with
  `source: "robot_model"` and the robot asset path.
- Do not cover an asset or a scene with a non-colliding texture/skin to look
  like a tabletop, and do not replace a library support surface with a
  hand-written box. If no library support surface fits, treat it as a missing
  asset.

## 4. Missing assets

If the task needs an object or support surface that is not available in either
library, stop before building the scene. Write the task result with
`"status": "asset_missing"` and a `missing_assets` list; each entry should name
the missing asset and explain why the libraries cannot supply it. Do not
substitute basic geometry, procedural meshes, or a textured plane.

## 5. Required task record

The task output (for example `/workspace/out/result.json`) must include an
`assets` list covering every task object and the support surface:

```json
{
  "status": "completed",
  "assets": [
    {
      "role": "task_object",
      "source": "simready",
      "asset": "primitives_block_wood_a01",
      "revision": "c87614185fef57102b9c9dc1d44b5fa7a2a5d844",
      "path": "~/.cache/foundry/assets/simready/primitives_block_wood_a01_mjcf/model.xml"
    },
    {
      "role": "support_surface",
      "source": "robosuite",
      "asset": "arenas/table_arena.xml",
      "revision": "5ce6643f3092639d08f7b0f90ed1c6a84f50552c",
      "path": "~/.cache/foundry/assets/robosuite/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/assets/arenas/table_arena.xml"
    }
  ],
  "asset_modifications": [],
  "description_gaps": []
}
```

For a robot model's own table use `"source": "robot_model"` and point `asset`
and `path` at the robot asset and table body that were used. Use the exact
strings `"task_object"` and `"support_surface"` for `role`. If an asset was
used but differs from the request in a non-blocking way, record the difference
under `description_gaps` (see
[`asset-modification-approval.md`](asset-modification-approval.md)); do not
edit the asset to close the gap.

## 6. Pre-completion checks

- Every manipulated object and the support surface in the scene maps to an
  entry in `assets`.
- No task object or support surface is a hand-written primitive, generated
  mesh, texture-only plane, or overlaid skin.
- The support surface has active collision and objects rest on it under
  gravity.
- Assets were used as-is; any modification follows
  [`asset-modification-approval.md`](asset-modification-approval.md) and is
  listed in `asset_modifications` with explicit approval.
