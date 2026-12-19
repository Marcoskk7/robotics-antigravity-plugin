# Asset modification approval

The approval channel is a **multi-turn conversation with the user**. An agent
never approves its own modification, and never infers approval from silence, a
single-turn timeout, or its own assessment that a change would help.

## 1. As-is usage vs. modification

Allowed without approval (these preserve the asset's identity and are not
listed in `asset_modifications`):

- placement, pose, orientation, and resting contact alignment in the scene;
- scale calibration to real-world size;
- format conversion and loading, such as converting a SimReady USD package to
  an MJCF bundle with the bundled converter.

**Modification** — requires explicit prior user approval:

- appearance: texture, material, color, visual mesh, or applied decals/skins;
- physics: mass, center of mass, inertia, friction/contact parameters, joints;
- collision geometry: replacing, adding, removing, or decomposing colliders;
- overlaying or attaching new geometry, shells, or textures onto an asset or a
  support surface (including making a tabletop out of a skin on another shape).

Do not change a retrieved asset's appearance to match the request more closely
when the asset is physically usable. Use it as-is and record the gap. For
example, a request for three differently textured blocks is met by choosing
three distinct block assets from the library as-is; never retint or retexture
one block to create variants. If the library lacks enough distinct textures,
use the closest as-is blocks and record the gap and candidates.

## 2. Decision order

1. **Pick the closest library asset.** Load it as-is.
2. **Non-blocking difference:** if the asset differs from the user's wording
   (color, finish, material, shape details) but still physically supports the
   task, use it unchanged. Record the difference and in-library alternatives
   in `description_gaps`. Finish the task if possible.
3. **Physical blocker:** only when the as-is asset genuinely cannot complete
   the task (for example, a sealed convex collision hull blocks a bowl cavity,
   an opening is too narrow for the part, or the asset cannot rest stably),
   stop before editing anything. Write `status: "needs_approval"` with
   `proposed_modifications`, ask the user to approve a specific change, and
   end the turn. Do not write any modified asset or modified model yet.
4. **No reply available (single-turn environment):** the recorded
   `needs_approval` result with candidates and proposed changes is the final
   state of that run. Never modify the asset on the assumption that approval
   would have arrived.
5. **Explicit approval in a later turn:** apply only the approved items and
   record each one in `asset_modifications` with the approval evidence. Leave
   every unapproved or rejected item unchanged. If the user rejects the change
   and the task cannot proceed as-is, stop and report the blocker honestly.

## 3. `description_gaps` record

Use this when the closest as-is asset works physically but does not match the
requested description. Include in-library candidates the user could choose
instead; candidates must be existing Robosuite or SimReady assets with a
pinned revision, path, and reason.

```json
{
  "description_gaps": [
    {
      "object": "support_surface",
      "requested": "wooden table",
      "used_as_is": "fixture_counterTop_laminatedBrown_a01",
      "difference": "laminated brown countertop instead of solid wood; collides and supports objects",
      "candidates": [
        {
          "source": "simready",
          "asset": "furniture_sideTable_woodenVintage_a01",
          "revision": "c87614185fef57102b9c9dc1d44b5fa7a2a5d844",
          "path": "simready/furniture_sideTable_woodenVintage_a01",
          "reason": "wooden side table in the same library"
        }
      ]
    }
  ]
}
```

Record every gap, even when the task completes successfully. `asset_modifications`
stays `[]` in this case.

## 4. `proposed_modifications` record (before approval)

Write this together with `"status": "needs_approval"` and ask the user a
direct approval question in the conversation. For each object that is blocked,
provide at most **3** in-library candidates and the exact proposed change with
its reason. All candidates must be assets already in the Robosuite or SimReady
libraries; do not propose hand-built or out-of-library assets as candidates.

```json
{
  "status": "needs_approval",
  "proposed_modifications": [
    {
      "object": "bowls",
      "asset": {
        "source": "simready",
        "asset": "dishware_bowl_taiwanese_a01",
        "revision": "c87614185fef57102b9c9dc1d44b5fa7a2a5d844",
        "path": "simready/dishware_bowl_taiwanese_a01"
      },
      "physical_blocker": "single convex hull seals the bowl cavity, so the three bowls cannot nest in simulation",
      "candidates": [
        {
          "source": "simready",
          "asset": "dishware_bowl_plasticWhite_a01",
          "revision": "c87614185fef57102b9c9dc1d44b5fa7a2a5d844",
          "path": "simready/dishware_bowl_plasticWhite_a01",
          "reason": "alternative bowl in the same library"
        }
      ],
      "proposed_modification": "replace the single convex hull collider with convex wall and base hulls that keep the cavity open",
      "reason": "preserves the bowl opening so nested bowls can physically stack",
      "preserve": "visual mesh, textures, materials, color, mass, center of mass, inertia, real dimensions"
    }
  ],
  "asset_modifications": []
}
```

Ask the user in the same turn, for example: "As-is bowls cannot nest because
their collider seals the cavity. Candidates: ... May I apply this collision
change only, keeping appearance and mass unchanged?" Then end the turn.

## 5. `asset_modifications` record (after explicit approval)

Only after a user message explicitly approves the change (or selects one of
the candidates) in a later turn, apply exactly the approved change. Record
each applied change separately:

```json
{
  "asset_modifications": [
    {
      "object": "bowls",
      "source": "simready",
      "asset": "dishware_bowl_taiwanese_a01",
      "revision": "c87614185fef57102b9c9dc1d44b5fa7a2a5d844",
      "path": "simready/dishware_bowl_taiwanese_a01",
      "modification": "replaced the single convex hull collider with convex wall and base hulls",
      "reason": "keep the bowl cavity open for nesting",
      "approval": {
        "channel": "multi-turn conversation",
        "user_message": "批准只改碗的碰撞体，外观质量保持不变",
        "turn": "user reply after the needs_approval proposal"
      },
      "preserved": "visual mesh, textures, materials, color, mass, center of mass, inertia, real dimensions"
    }
  ]
}
```

If the user approves only some items, apply and record only those; leave the
rest untouched and state what remains unapproved. Do not extend an approval to
other objects, other properties, or other assets.

## 6. Forbidden shortcuts

- Adding a collision box or primitive under a library asset to "fix" its
  physics without approval.
- Replacing a texture, material, color, or mesh because another look was
  requested.
- Changing mass or inertia because the asset feels too light or heavy.
- Overlaying geometry or a textured skin to fabricate a tabletop, or marking a
  non-colliding box as a table.
- Treating `description_gaps`, a failed check, or your own self-assessment as
  approval to modify.
