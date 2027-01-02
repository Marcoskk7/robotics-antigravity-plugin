# Asset-Loop-Plugin

Asset-Loop-Plugin generates and validates multi-part rigid bodies and articulated assets. A coding agent analyzes reference images and iterates on a procedural generator. The CLI retrieves references, evaluates samples, and exports assets. See [SKILL.md](SKILL.md) for the agent workflow.

## Quick start

Run these commands from the repository root with Python 3.10 or later. The base package supports geometry checks. Install the `mujoco`, `isaac_usd`, or `dual` extra for the corresponding backend.

```sh
python -m pip install -e ".[dual]"
asset-loop inspect
asset-loop fetch-refs --category hammer --queries "claw hammer,wooden handle hammer" --count 8 --out runs/refs
asset-loop eval --generator examples/hammer.py --backend geometry_only --count 3 --out runs/geometry
asset-loop eval --generator examples/hammer.py --count 1 --multiview --out runs/tool
asset-loop eval --generator examples/mug.py --profile handled_vessel --count 3 --out runs/preview
asset-loop export --generator examples/hammer.py --backend dual --count 3 --out runs/library
```

You can also run `python -m asset_loop`. Use a fresh, empty output directory for each run. Reference searches retry with exponential backoff on rate limits and busy responses. Sibling output directories share `.commons_cache/`.

Each command writes one JSON object to stdout. Command errors return a nonzero exit code. Compare `passed` with `total` even if the command succeeds. Read `feedback.json` for failure summaries and `results.json` for individual samples. Export skips rendering and lists only passing assets in `manifest.json`.

Generators run in a subprocess. Use an external sandbox for untrusted code.

## Review modes

The host agent owns the generator and decides when to export. Choose a mode on both `eval` and `export`. The CLI never calls a model. Each evaluation writes a pending `review.json` with representative seeds, relative paths and review instructions. Export records the requested mode without running or certifying a review.

| Mode | Host workflow |
|---|---|
| `standard` (default) | Review coverage and visual quality yourself using fresh references. |
| `enhanced` | Give the coverage and visual briefs to separate read-only agents. Reconcile their findings yourself. Disclose any fallback to self-review. |

Follow [SKILL.md](SKILL.md) to plan coverage, find common counterexamples with a second search, and record decisions in `review.md`. A geometry-only run cannot establish visual quality. Keep held-out seeds separate.

```sh
asset-loop eval --mode enhanced --generator examples/variant_tool.py --category-probes examples/category_probes/tool.py --backend dual --count 12 --multiview --out runs/tool-review
```

The [wrench example](examples/variant_tool.py) uses `asset_loop.sdk` to sample dimensions, place primitives and assign material presets. Call `build(42, params={"style": "box_ring"})` in Python to pin a design choice. The default CLI path still calls `build(seed)`. Treat preset values as estimates.

Optionally declare `PARAMETER_SPACE` with `absolute` and `relative` ranges and `discrete` option lists. Use unique names across groups. Store actual values in `metadata.parameters`. In `feedback.json`, compare coverage for attempted and passing samples. Four equal-width bins summarize each continuous range. Discrete counts highlight missing choices. Part names and link groupings give a coarse structural count. These statistics cannot establish real-world frequencies or visual diversity.

Use `--category-probes` for intrinsic features such as wrench openings. The trusted Python module follows the same `check(sample)` contract as task probes. When enabled, `generic_passed` preserves the backend result, `category_checks` reports category diagnostics, and `passed` requires both. Category failures stay out of the manifest. Optional `--task-probes` remain independent and only apply to explicit downstream constraints. Keep both options consistent across evaluation and export.

## Coverage experiments

```sh
asset-loop eval --generator examples/variant_tool.py --backend geometry_only --count 12 --sampling stratified --reference-plan examples/reference-plan.demo.json --diversity --out runs/coverage-01
asset-loop eval --generator examples/hinged_box.py --backend mujoco --count 1 --multiview --joint-poses 0,0.5,1 --out runs/poses-01
```

Both eval and export accept the following options.

- `--sampling random` preserves legacy generators. Other strategies require a nonempty `PARAMETER_SPACE` and `build(seed, params=None)`. Echo requested values in `metadata.parameters`. Keep starting seed, strategy and batch size together for replay. `boundary` exercises extremes and one-factor changes. `stratified` spreads continuous draws over equal intervals and balances discrete choices. `pairwise` targets combinations of two factors at a time, using three levels per continuous variable. Smaller batches may miss combinations. Boundary and pairwise plans use random draws after exhausting their cases. Compare `planned_pairs` to actual coverage.
- `--reference-plan FILE` saves a normalized copy in the run and adds `reference_coverage` to feedback. Replace the [synthetic example](examples/reference-plan.demo.json) with annotated sources. Give each source a unique ID, URL and feature list. Optional fields are `license`, `dimensions_m` (XYZ) and `mass_kg`. Match a named part, a parameter value or an inclusive range. Mark known omissions with `supported: false`. Status values distinguish unsupported designs, unknown evidence, unsampled options, matches filtered out by gates and observed matches. The host collects and labels sources. The CLI reads the file offline. Counts describe the sample of references only.

Two additional options apply to eval.

- `--diversity` compares passing meshes at zero pose using deterministic surface samples and symmetric Chamfer distances. The near-duplicate heuristic considers normalized distance, structural signature and a 10% scale tolerance. Check `exhaustive` and inspect flagged pairs manually. Shape similarity ignores material changes. Results depend on orientation and sampled surfaces and never affect acceptance.
- `--joint-poses 0,0.5,1` on MuJoCo rendering routes saves additional views in `results.json` under `pose_views`. Each value simultaneously moves all limited joints from lower to upper limit by that fraction. Rigid assets skip this step. Frames show kinematic configurations. The dynamic sweep remains separate.

## Reusable geometry

The [geometry adapter](asset_loop/sdk/geometry.py) wraps selected Articraft SDK sources from the SimScale playground. See [NOTICE.md](NOTICE.md) for provenance and changes. Use `rounded_box` for rounded XY corners, `ellipsoid`, `lathe`, `shell`, `loft`, `extrude`, `sweep`, `tube`, `attach`, `union`, `difference` and `intersection` for solid modeling. Operations require a nonempty closed result. Use [probe helpers](asset_loop/sdk/probes.py) for arbitrary ray directions, point containment, overlap volume and sampled through-clearance against visual meshes and available hulls.

### Visual precision and component planning

The SDK selects circular resolution from radius and a target chord error of 0.02 mm. Revolved walls use 96–192 segments, tubes use 16–32 around the section, and cylinders use 32–64. These caps can limit precision. Explicit segment counts take precedence. Use `geometry.adaptive_curve(fn)` for a smooth vector-valued profile or path over [0, 1]. It refines the worst sampled deviations first, targeting 0.05 mm over 12–96 intervals. Split curves at sharp corners. Flat faces need no extra subdivisions. Collision proxies retain the existing 32-hull and 32-vertex limits.

Plan the functional groups from references before coding. A generator can declare a JSON-compatible module constant like this.

```python
COMPONENT_PLAN = {
    "panel": {"names": ["panel"]},
    "controls": {"pattern": r"knob_\d+", "count": "burner_count", "mount": "panel"},
    "screen": {"names": ["display"], "active_when": {"digital": [True]}},
    "badge": {"names": ["badge"], "optional": True},
}
```

Each part must match one group by exact name or full regular expression. Set `count` to the expected number (default 1) or an integer parameter in `metadata.parameters`. All activation keys must be present. An inactive group must be absent. Optional groups can be absent but must meet their count when present. A mount requires its parent group to be present. Use IR relationships and probes to verify contact. Cycles, ambiguous assignments, missing and unplanned components fail the declared design check and exclude that sample from the export manifest. Legacy generators can omit the plan.

`results.json` records group membership and per-part triangle counts. Inspect `feedback.json` for failures and `visual_complexity`. Compare silhouettes, attachment details and variant coverage in `review.json`. Counts describe visual meshes and carry no minimum score. The standalone comparison script counts one visual per plugin part and one per reference visual element. A single rigid link can contain several visuals.

```sh
asset-loop eval --generator examples/curved_mug.py --profile handled_vessel --backend dual --count 2 --out runs/curved
asset-loop eval --generator examples/range_oven.py --mode enhanced --backend dual --count 2 --out runs/range
```

## Generator contract

### Visual meshes, mass and collision

All entries in `parts` remain visible in OBJ, MJCF and USD. An optional `roles` dictionary selects how physics uses each mesh. Existing generators default to structural parts. See `examples/inlay.py`.

| Role | Mass | Collision |
|---|---|---|
| `structural` | Integrated once after overlap removal | Own collision geometry |
| `accessory` | Embedded insert displaces the surrounding material | Uses the structural host named in `collision_parent` |
| `decoration` | Omitted | Omitted |

Every link needs a structural part. Inserts must fit inside the same-link host and share its contact settings. Overlapping inserts take precedence in authored order. Surface labels must overlap a support and remain near it. Their smallest oriented bounding-box dimension must be at most 1 mm and their combined nominal mass at most 1% of the other parts on that link. Curved wraps can exceed that conservative thickness bound. Labels cannot own sites or joints. Review `representation` in metadata for integration order and collider sources. The geometric checks alone cannot establish that an omitted label has no physical function.

Use `asset_loop.sdk.assemblies` to compose `handle_with_mounts`, `wheel_assembly`, `telescopic_rail`, `framed_panel`, `drawer_assembly`, `control_panel` and `support_feet`. Each returns named meshes in metres with +Z up and the front facing −Y. Add finishes and joints separately.

For like-for-like clay previews, run `python scripts/benchmark_categories.py --reference WEBGEN --candidates DIR --count 2 --seed-start 7001 --render --out NEW_DIR` with trusted external generators. The comparison uses the same camera direction and fits each asset independently. Mesh statistics remain available when rendering fails. Inspect `render_error` and run `asset-loop eval` separately to establish simulation readiness.

Implement `build(seed: int) -> dict`. The same seed must produce the same asset. See the [three-material hammer](examples/hammer.py) and [handled vessel](examples/mug.py), or save this single-part example as `generator.py`.

```python
import trimesh

def build(seed):
    block = trimesh.creation.box(extents=[.08, .04, .02])
    block.apply_translation([0, 0, .01])
    finish = dict(material="wood", rgba=[.6, .4, .25, 1], metallic=0, roughness=.65,
                  specular=.3, shininess=.35, density_kg_m3=680,
                  friction=[.55, .005, .0001], solref=[.006, 1],
                  solimp=[.95, .99, .001, .5, 2])
    return dict(parts={"block": block}, finishes={"block": finish},
                sites={"top": {"pos": [0, 0, .02], "xyaxes": [1, 0, 0, 0, 1, 0]}},
                metadata={"category": "block"}, joints=[])
```

| Field | Requirement |
|---|---|
| `parts` | Map nonempty names to watertight, positive-volume `trimesh.Trimesh` objects. Use meters and Z up. The plugin preserves the origin and pose. The solid union of parts within each rigid link must be connected. |
| `finishes` | Match the keys in `parts`. Set density, PBR properties, and contact parameters per part. Use a `solref` time constant of at least 0.004 s. List sliding, torsional, and rolling friction in that order. |
| `sites` | Map names to semantic points. Supply three finite coordinates in `pos`. Optional `xyaxes` gives the orthonormal X and Y axes in order. See `sites` and `part_ids` in `metadata.json` for exported MJCF names and part IDs. |
| `metadata` | Store JSON-serializable design parameters here. Keep `joints` and `links` at the top level. |

For a single rigid body, the first part in declaration order owns any overlap. Manifold subtracts occupied volume from later parts. The plugin integrates each remaining volume at its assigned density and combines inertia tensors using the parallel-axis theorem. Fully covered parts raise an error. Mesh resolution and floating-point precision in Boolean operations limit accuracy. Legacy two-part tuples with a `finish(seed, part)` function remain supported.

## Kinematic tree

Omit `joints` or set `joints=[]` for a single rigid body. With joints, each part defaults to a separate link. To group parts that move together, define `links`, for example `{"case": ["case", "wall"], "lid": ["lid", "knob"]}`. Name each group after one of its parts and include each part exactly once. Within each link, list order determines ownership of overlaps. The plugin computes mass, center of mass, and inertia separately for each link. Avoid interpenetration between links at the zero pose.

```python
joints = [dict(name="open", parent="case", child="lid", type="hinge",
               origin=[0, 0.07, 0.08], axis=[-1, 0, 0], range=[0, 1.6],
               damping=0.05, frictionloss=0.01)]
```

- Give each joint in the top-level `joints` list a unique name. `parent` and `child` are representative part names.
- Keep the tree connected and acyclic with a single root. Give each child link exactly one parent joint.
- Express all meshes, sites, and joints in link-local frames that coincide at the zero pose, Z-up, in meters.
- Set `origin` as the anchor in the parent frame and `axis` as a unit vector. `range` must be increasing and include the modeled zero pose.
- Use radians for `hinge` and meters for `slide`.
- Optional `damping` and `frictionloss` are non-negative, default to 0, and take effect in MJCF.
- Attach a site to a part with `part`. Sites attach to the root by default.

MuJoCo fixes the root in `asset.xml` and frees it in `scene.xml` for the standard physics tests. For articulated assets, `joint_sweep` fixes the root and smoothly drives each joint to its lower limit, upper limit, and back. It checks actual endpoints, simulation warnings, numerical stability, and penetration between nonadjacent links.

OpenUSD stores each link as a separate rigid body. It uses local joint frames for arbitrary axes and converts revolute limits to degrees. The USD-only backend validates joint schemas without running the dynamic sweep.

```sh
asset-loop eval --generator examples/drawer.py --backend dual --count 1 --multiview --out runs/drawer-01
asset-loop eval --generator examples/hinged_box.py --backend dual --count 1 --multiview --out runs/box-01
```

## Backends and acceptance

| Backend | Checks and outputs |
|---|---|
| `geometry_only` | Check geometry, connectivity, mass, and inertia. Write OBJ files and metadata without a simulator. Available only for `eval`. |
| `mujoco` | Validate compiled bodies and colliders. Run a table drop, side push, and 30° tilted release at both 1 ms and 2 ms. The tilted release must remain numerically valid. Recovery to upright is reported separately. |
| `isaac_usd` | Write USDC directly. Check `UsdPhysics`, mass, principal moments of inertia, collisions, and `UsdPreviewSurface` material bindings. This backend does not run Isaac Sim. |
| `dual` (default) | Run MuJoCo checks before exporting USD. Both backends share mass properties, collision geometry, and materials. |

On headless Linux, set `MUJOCO_GL=osmesa` or `MUJOCO_GL=egl`.

CoACD decomposes concave parts. Convex parts use their convex hull directly. Each asset allows up to 32 hulls with at most 32 vertices each. These approximations can obscure small grooves. Above 32 parts, parts on the same link with identical density and contact parameters may share a collider. Visuals and mass remain separate per part. More than 32 distinct physical material groups trigger an error.

MuJoCo uses `contype=1`, `conaffinity=1`, and `condim=6`. USD uses the sliding friction coefficient for both static and dynamic friction.

## Probes and views

Choose a `--profile` for `eval` or `export`.

- `rigid_general` (default) runs the standard checks.
- `open_vessel` adds top-down cavity sampling.
- `handled_vessel` also checks for a through-hole along +Y. The center must be clear and at least 90% of sampled clearance must remain.

Cavity and hole checks target `body` and `handle`, respectively. Each falls back to the first part if its key is missing. Add built-in checks with `--probes cavity:shell,through_hole:ring,part_attachment`. This option cannot disable standard checks. Probes inspect source meshes during geometry validation, compiled colliders in MuJoCo, and the hulls supplied to the USD exporter.

Use `--task-probes path/to/task_probes.py` only for explicit downstream requirements. Both commands record `task_checks` separately. Task results leave the standard pass count and manifest membership unchanged. With task probes enabled, each manifest entry includes a boolean `task_passed`. See [the task probe contract](SKILL.md#5-task-probes-optional).

For `mujoco` and `dual`, `eval` renders one view by default. Add `--multiview` to frame the asset using its bounding sphere and render front, back, and top views. Find paths in the `views` field of `results.json`. The overview shows the first 12 assets. Revise the generator using images and feedback, then retest with held-out seeds.

## Reuse in MuJoCo scenes

Each passing `dual` sample has a directory such as `models/assets/0000/` containing the standalone asset `asset.xml`, the required OBJ files, the test scene `scene.xml`, `metadata.json`, and `asset.usdc`. Preserve OBJ relative paths when copying assets. Loading the standalone asset directly fixes the object at the local origin. The example below uses `MjSpec` in MuJoCo 3.17 to attach two free rigid bodies.

```python
from pathlib import Path
import json
import mujoco

path = Path("runs/preview/models/assets/0000/asset.xml").resolve()
meta = json.loads(path.with_name("metadata.json").read_text(encoding="utf8"))
parent = mujoco.MjSpec()  # Replace with a robot scene in practice
children = []
for i in range(2):
    child = mujoco.MjSpec.from_file(str(path))
    children.append(child)
    child.meshdir = str(path.parent)
    child.worldbody.first_body().add_freejoint()
    frame = parent.worldbody.add_frame(pos=[0, i * .2, .1])
    parent.attach(child, prefix=f"cup{i}_", frame=frame)
model = parent.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
print(data.site("cup0_" + meta["sites"]["rim_center"]["name"]).xpos)
```

- Import `assembly` from `asset_loop`. Use `assembly.build_scene` to create an XML test harness or `assembly.add_instance` to add instances to existing XML.
- This interface replaces the asset prefix with the supplied `prefix`. `MjSpec.attach` prepends the instance prefix to the asset prefix.
- Generated test scenes are saved independently. Reassemble after modifying the asset.
- Reported `scene`, `asset`, and `usd.path` values are POSIX paths relative to the directory containing `results.json`. Copy the whole run directory when relocating.
- USD export handles a single asset by default. For multiple instances, select one cup with `body_name` and give it a separate output path.

## Tests and attribution

Run `python -m unittest discover -s tests -v` and `python scripts/smoke.py`. Grasping and hanging are optional tasks and do not count toward the standard checks. Calibrate the example density and contact parameters to real materials. See [NOTICE.md](NOTICE.md) for sources and licenses.

The optional pick-and-place experiment uses the DexJoCo Panda arm model and adds finger actuators and a table in memory. Run `python scripts/panda_pick.py <panda_hand.xml> <asset.xml>`. It grips the cup rim from above, lifts, translates 50 mm horizontally, and releases. All of the following conditions must hold.

- The cup rises more than 70 mm.
- Both fingers touch the cup at each sampled point during lifting and transport.
- The object contacts the table after release.
- Horizontal error is under 20 mm.
- Height error is under 10 mm.
- Tilt is under 10°.
- No simulation warnings occur.

### Automatic collision routing

Use `asset_loop.sdk.geometry.lathe` or `shell` for upright open vessels with a flat rim, a floor, and rising wall profiles. Use `tube` or `sweep` for curved paths with convex cross sections. Keep parts separate and translate them with `attach` when useful. The SDK records construction data automatically. No extra generator field or CLI flag is required.

Convex parts use one hull. Supported vessels use a base and adaptive wall sectors. Sweeps use groups of adjacent rings. Unsupported, edited, or under-budget shapes use CoACD. Inspect `collision_routes` in each evaluated row of `results.json`. Proxies approximate the surface, including recessed feet. Check openings with probes. The 32-hull and 32-vertex limits still apply. Only the visual solids determine mass and inertia.

### Articraft integration

Install optional dependencies with `python -m pip install -e ".[dual,cad,qc]"`.
The `cad` extra enables CadQuery parts such as `geometry.solid(geometry.cad.KnobGeometry(.03, .015))`. Use `geometry.align_centers(child, parent)` on Trimesh copies. The raw placement, section loft and shell partition modules remain available under `asset_loop.sdk.geometry` for SDK-native objects. `geometry.hollow_box((x,y,z), wall, floor)` uses interior dimensions, starts at z=0, and retains five SDK collision boxes when the budget permits.

Enhanced evaluations with the `qc` extra run Articraft diagnostics on the rest-frame IR, including sampled motion. Check `assembly_qc` for errors and skipped checks. The SDK can flag intentional clearance. These diagnostics never change generic physics thresholds. Optional IR `relationships` entries declare a `type`, parent and child part names and a nonnegative `tolerance_m`. Use `rigid_mount` for same-link surface contact or overlap, `support_contact` for horizontal base-on-top contact (both use FCL), or `joint_mount` with a `joint` name for anchor-to-surface distance on the matching links. Failed declarations invalidate the generated IR.

### Parameterized generators

See [bin_spec.py](examples/bin_spec.py). With `GENERATOR_SPEC` the runner resolves ordered factors, conditions, constraints and derived values before calling `build(seed, params=...)`. Explicit overrides are physical values. Structured sampling works in ratio coordinates, and inactive inputs are omitted. `sample_quantiles` uses [0,1] coordinates. Population checks run on passing samples and are reported separately from physical pass counts. Existing `build(seed)` and `PARAMETER_SPACE` generators still work.

```sh
asset-loop eval --generator examples/bin_spec.py --mode enhanced --backend dual --profile open_vessel --count 4 --sampling boundary --out runs/bin-check
python scripts/benchmark_collisions.py --out runs/collision-comparison.json
python scripts/benchmark_categories.py --reference /path/to/extracted/webgen --candidates /path/to/candidates --out runs/categories --count 2
```

The comparison script expects trusted external reference sources. Install `manifold3d>=3,<4` in the benchmark environment for the original SDK boolean API. Supply candidates as `NAME.py` or `NAME/generator.py`. Each category and side runs in its own process. This isolates import state only. Run untrusted code in a sandbox. The same seed labels do not imply matched dimensions. Compare distributions across categories. Visual mesh counts, water tightness and dimensions do not establish simulation validity.
