# HDRI appearance catalog (`assets/hdri`)

`scripts/appearance.py` samples `scene["diversity"]["appearance"]` from the
eight indoor / studio HDRIs shipped at the repository root in
[`../../../../assets/hdri`](../../../../assets/hdri). Files are Poly Haven 1k
equirectangular `.hdr` downloads under **CC0-1.0**; per-file source pages and
SHA-256 hashes are recorded in
[`assets/hdri/provenance.json`](../../../../assets/hdri/provenance.json)
(test-checked by `scripts/test_appearance.py`).

| file | Poly Haven page | base `strength` | base `exposure` | character |
| --- | --- | --- | --- | --- |
| `kiara_interior_1k.hdr` | <https://polyhaven.com/a/kiara_interior> | 1.25 | 0.35 | warm apartment interior, default look |
| `aerodynamics_workshop_1k.hdr` | <https://polyhaven.com/a/aerodynamics_workshop> | 1.10 | 0.05 | bright technical workshop |
| `christmas_photo_studio_07_1k.hdr` | <https://polyhaven.com/a/christmas_photo_studio_07> | 0.90 | 0.00 | photo studio, softboxes |
| `empty_warehouse_01_1k.hdr` | <https://polyhaven.com/a/empty_warehouse_01> | 1.05 | 0.05 | empty warehouse, cool daylight |
| `poly_haven_studio_1k.hdr` | <https://polyhaven.com/a/poly_haven_studio> | 0.90 | 0.00 | neutral studio |
| `small_workshop_1k.hdr` | <https://polyhaven.com/a/small_workshop> | 0.95 | 0.00 | brick workshop |
| `university_workshop_1k.hdr` | <https://polyhaven.com/a/university_workshop> | 0.85 | 0.00 | lab / university workshop |
| `vintage_measuring_lab_1k.hdr` | <https://polyhaven.com/a/vintage_measuring_lab> | 1.30 | 0.15 | vintage lab, dim interior |

Base values are starting points per HDRI: the renderers normalise the
environment light by the cubemap's mean luminance, so `strength` scales
relative to a similar overall brightness rather than to raw radiance; both
backends apply `strength` and `exposure` on top of the values above.

## Variant

```json
{"kind": "appearance", "hdri": "kiara_interior_1k.hdr",
 "strength": 1.25, "exposure": 0.35, "rotation_deg": 0.0}
```

- `hdri`: catalog file name (resolved in `assets/hdri`, or set
  `FOUNDRY_HDRI_DIR` to another directory of `.hdr` files).
- `strength`: environment light multiplier (sampled as
  `base.strength * U(strength_scale_range)`).
- `exposure`: tone-mapping exposure in stops (sampled as
  `base.exposure + U(exposure_offset_range)`).
- `rotation_deg`: environment rotation about +Z, counter-clockwise seen from
  above (view azimuth `a` sees the panorama at `a - rotation_deg`).

`rotation_deg`, `strength`, `exposure` are rounded to 4/4/2 decimals so the
variant is stable JSON and identical on replay.

## Sampling config

`appearance.sample(seed, attempt, config)` uses its own fixed sub-RNG tag
(`TAG = 0xA990EA`), so enabling other diversity modalities does not change the
sampled environment. `config` keys (all optional):

| key | default | meaning |
| --- | --- | --- |
| `hdris` | all eight catalog files | non-empty list of catalog file names to sample from |
| `strength_scale_range` | `[0.85, 1.15]` | positive `[low, high]` multiplier on the HDRI's base strength |
| `exposure_offset_range` | `[-0.08, 0.08]` | `[low, high]` offset added to the base exposure |
| `rotation_range_deg` | `[0.0, 360.0]` | `[low, high]` rotation range |

Unknown keys, unknown HDRI names, empty/pool-as-string values, non-positive
strength ranges and inverted ranges raise `ValueError` (non-mapping config
raises `TypeError`). To pin a single look pass one HDRI with
`strength_scale_range: [1.0, 1.0]`, `exposure_offset_range: [0.0, 0.0]`,
`rotation_range_deg: [0.0, 0.0]`.

## Consumption by the renderers

`data-flywheel/scripts/renderers.py` reads
`ep_meta["scene"]["diversity"]["appearance"]` in `begin_episode` and applies
it for that demo:

- `MjrfRenderer`: decodes the `.hdr` (MuJoCo cannot read Radiance HDR), tone
  maps it (Reinhard with `exposure` gain) into an 8-bit linear cubemap
  (`256²` per face) uploaded via the mjrf scene API as skybox and
  `LIGHT_IMAGE` light (intensity `55000 * strength * 0.25 / cube_mean`).
- `BlenderRenderer`: loads the `.hdr` directly into the world shader
  (Background strength = `strength`, view exposure = `exposure`, AgX view
  transform) with the mapping correction that makes both backends agree on
  orientation.
- `MujocoRenderer` (classic OpenGL) ignores appearance.

Episodes without the key render with the renderer default preset
(`kiara_interior_1k.hdr`, strength 1.25, exposure 0.35, rotation 0).

## Adding an HDRI

1. Download a 1k `.hdr` from Poly Haven (CC0) into `assets/hdri/`.
2. Record its page and SHA-256 in `assets/hdri/provenance.json`.
3. Add an entry (file -> `strength`, `exposure`) to `CATALOG` in
   `scripts/appearance.py`.
4. Run `test_appearance.py` and `data-flywheel/scripts/test_renderers.py`.
