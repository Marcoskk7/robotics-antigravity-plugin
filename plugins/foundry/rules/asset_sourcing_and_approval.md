---
name: asset-sourcing-and-approval
trigger: model_decision
description: >-
  Asset sourcing and modification rules for MuJoCo manipulation tasks built
  from natural-language requests, including one-sentence prompts. Task objects
  and support surfaces must come from the Robosuite or SimReady libraries (or
  the robot's own table, recorded explicitly), never hand-written primitives or
  textured stand-ins. Assets are used as-is; any modification requires explicit
  user approval in a later conversation turn, and a single-turn run stops at
  needs_approval with in-library candidates. Use whenever creating or editing a
  MuJoCo manipulation scene, task, or support surface.
---

# Asset Sourcing and Approval Rules

When a user asks for a MuJoCo manipulation task or scene in natural language
(including a one-sentence prompt that does not name assets), read
[`../skills/asset-intake/SKILL.md`](../skills/asset-intake/SKILL.md) and its
references before building the scene, and apply these rules:

1.  **Retrieve task objects and support surfaces.** Every manipulated object
    and every table, countertop, bench, mat, or platform must be a real asset
    from Robosuite or SimReady, or the robot model's own built-in table. The
    robot arm itself is the only exempt object. Do not hand-write `box`,
    `sphere`, `cylinder`, `capsule`, or generated meshes for them. Do not use a
    non-colliding box, plane, or wood texture to fake a tabletop, and do not
    hand-write a collision box table.
2.  **Support surfaces must collide.** A tabletop or support surface must have
    active collision and physically hold the objects under gravity (verify by
    settling/contact, not just rendering). Record it in the task output under
    `assets` with `role: "support_surface"`; a robot's own table uses
    `source: "robot_model"`.
3.  **Record provenance.** Every task object and support surface goes in the
    output `assets` list with source library, pinned revision, and path.
    Include `asset_modifications` and `description_gaps` in the result. If no
    suitable library asset exists, stop with `status: "asset_missing"` and list
    the missing assets; never fall back to primitives.
4.  **Use assets as-is first.** Placement/pose, real-world scale calibration,
    and file-format conversion (e.g. SimReady USD to MJCF) are allowed. If the
    closest asset differs from the request but still works physically, use it
    unchanged and record the difference plus in-library candidates in
    `description_gaps`.
5.  **Get user approval before any modification.** Changing texture, material,
    color, visual mesh, mass, center of mass, inertia, collision geometry, or
    overlaying/skinning geometry is a modification. Only when the as-is asset
    physically cannot complete the task, write `status: "needs_approval"` with
    `proposed_modifications` (per object at most 3 in-library candidates with
    source/revision/path/reason plus the exact proposed change and reason), ask
    the user, and end the turn. Do not modify the asset yourself. In a
    single-turn environment the recorded `needs_approval` result is final.
6.  **Apply only explicitly approved changes.** In a later turn, apply only the
    items the user explicitly approved, keep everything else unchanged, and
    record each applied change in `asset_modifications` with the approval
    evidence. Never treat silence, a single-turn timeout, or self-assessment as
    approval.

Details and JSON schemas:
[`../skills/asset-intake/references/task-asset-sourcing.md`](../skills/asset-intake/references/task-asset-sourcing.md)
and
[`../skills/asset-intake/references/asset-modification-approval.md`](../skills/asset-intake/references/asset-modification-approval.md).
