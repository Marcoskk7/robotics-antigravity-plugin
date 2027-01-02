# Frame renderers and appearance (`renderers.py`)

`scripts/renderers.py` makes the image backend of the flywheel pluggable. It
is used by `replay.CameraRecorder` (and therefore `lerobot_export.py`,
`robomimic_obs_export.py`) and by `batch_report.py` keyframe mosaics. Dynamics
replay, datasets and provenance of states are unaffected: rendering never
writes to `MjModel`/`MjData`.

## Renderer interface (duck typing)

A renderer is any object with

```python
update_scene(data, camera=camera)   # camera: model camera name or MjvCamera
render() -> np.ndarray              # uint8 (H, W, 3), row 0 = top
```

and optionally `close()` and `begin_episode(ep_meta)`. `begin_episode` is
called once per demo by `replay.replay_demo` (forwarded through
`CameraRecorder`, `compose_renders` and `batch_report.replay_demo_frames`) so
a renderer can adopt the episode's appearance. Any object with these methods
is accepted, including a raw `mujoco.Renderer` (e.g. for sharing one renderer
with `visual_checks.VisualValidityTracker`, which needs MuJoCo's segmentation
API).

```python
from replay import CameraRecorder
recorder = CameraRecorder(model, ("scene_cam",), 224, 224)            # renderer="auto"
recorder = CameraRecorder(model, ("scene_cam",), 224, 224, renderer="blender")
recorder = CameraRecorder(model, ("scene_cam",), 224, 224, renderer=my_duck_renderer)
```

`export_lerobot(..., renderer="auto")` and `export_robomimic_obs(...,
renderer="auto")` accept the same `renderer` value and record the resolved
backend name under `"renderer"` in their provenance (`meta/foundry_manifest.json`
for LeRobot, `data.attrs["foundry_export"]` for robomimic; `null` when no
cameras are rendered).

## Backends and selection

`DEFAULT_ORDER = ("mjrf", "blender", "mujoco")`. `renderer="auto"` returns the
first backend that imports and constructs; a construction error (missing GPU,
no GL context) falls through to the next candidate. An explicit name raises
instead of falling back; unknown names raise `ValueError`, no usable backend
raises `RendererUnavailable`. `resolve("auto")` reports the name that would be
chosen and `available(name)` whether it imports.

| name | implementation | needs | appearance | speed (224×224) |
| --- | --- | --- | --- | --- |
| `mjrf` | Filament PBR via `mujoco.mjrf` (MuJoCo ≥ 4.2, bundled) | OpenGL context | HDRI skybox + image light | ~2 ms/frame (Apple M5, 128×160 toy measured 1.9 ms; init ~0.1 s) |
| `blender` | Cycles path tracing via `bpy` (pip `bpy`, e.g. 5.3.1) | `bpy`; GPU via `OPTIX`/`CUDA`/`METAL`, else CPU | world HDRI + AgX view transform | seconds/frame (toy 128×160, 8 spp: 8 s first incl. kernel compile, then 0.8 s on M5 Metal; showcase 960×720@64 spp ≈ 4.3 s/frame) |
| `mujoco` | classic `mujoco.Renderer` (OpenGL) | `MUJOCO_GL=egl`/`osmesa` on headless hosts | ignored | ~ms/frame |

Notes:

- **`bpy` is a process-wide singleton.** Constructing a `BlenderRenderer`
  resets the Blender scene; keep one alive at a time and call `close()`.
- **Cycles device selection:** `BlenderRenderer` tries `OPTIX`, `CUDA`, then
  `METAL` (only `METAL` on macOS) and falls back to CPU when none has devices.
  Set `CYCLES_DEVICE=CUDA` (etc.) to force one; on lab30 OptiX fails with
  `OPTIX_ERROR_INTERNAL_COMPILER_ERROR`, so `CYCLES_DEVICE=CUDA` is the known
  working choice (the lab30 venv lives at
  `/opt/data/private/isaaclab/render-backend`). Cycles runs with
  `denoising_use_gpu=True` when a GPU device is active (CPU OIDN otherwise
  dominates frame time: 1.9 s vs 0.20 s per 400×400 frame on lab30) and
  `render.use_persistent_data=True`.
- **`MjrfRenderer`** builds a `mujoco.mjrf` context/scene from the compiled
  model (`configure_from_model`, `ModelResources`/`ModelLights`/
  `ModelRenderables`, `geomgroup[3]=0` hides collision geoms) and renders with
  `headlight=False` into a reusable uint8 buffer. Cameras go through
  `mujoco.mjv_camera2GLCamera`, so both fixed model cameras and free `MjvCamera`
  objects work. Each distinct appearance uploads a new cubemap texture (~1.2 MB
  at face size 256) plus an image light; mjrf exposes no free, so a long-lived
  renderer (e.g. one export with per-episode appearances) keeps them for its
  lifetime — budget roughly 1.2 MB per unique appearance.
- **`BlenderRenderer`** builds meshes/materials/UVs from the compiled model
  (`GEOM_MESH`, box, plane, cylinder, sphere, capsule; other geom types are
  skipped with a printed notice), maps material texture roles (`rgb`,
  `metallic`, `roughness`, `normal`, `occlusion`) to Principled BSDF, and
  positions objects from `data.geom_xpos`/`geom_xmat` every frame. Camera
  pose/fov: fixed cameras use the `mjv_updateScene` pose and `cam_fovy`; free
  cameras use the view direction from `mjv_updateScene` and
  `vis.global_.fovy`. Options:
  `samples=32`, `view_transform="AgX"`, `look="AgX - Punchy"`,
  `world_strength=0.4` (no-appearance sky), `sun_energy=0.0` (optional sun
  light; the validated showcase look is HDRI-only), `uv_flip_v=True`
  (MuJoCo's stored mesh UVs are top-down; pass `False` for assets whose
  compiler already emits bottom-up v).
- `MujocoRenderer` takes `appearance` only so the factory signature is
  uniform; it ignores it.

## Appearance

`appearance` is a mapping (normally sampled per episode by the `diversity`
skill into `scene["diversity"]["appearance"]`):

```python
{"hdri": "kiara_interior_1k.hdr",  # file name in <repo>/assets/hdri, or a path
 "strength": 1.25,                 # environment light multiplier
 "exposure": 0.35,                 # tone-mapping exposure, EV
 "rotation_deg": 0.0}              # rotate the environment CCW about +Z (from above)
```

- `appearance="default"` (or `True`, or `{}`/partial mappings) fills missing
  keys from `DEFAULT_APPEARANCE` (the validated showcase look: kiara interior,
  strength 1.25, exposure 0.35). `appearance=None` or `False` disables
  environment lighting.
- When a `CameraRecorder` is built with `appearance="default"` (the default)
  and `renderer="auto"`, the constructor preset is used; calling
  `begin_episode(ep_meta)` with an episode that has
  `ep_meta["scene"]["diversity"]["appearance"]` overrides it for that demo.
  Episodes without the key keep the preset. Re-uploading a different
  appearance replaces the skybox, image light and exposure.
- Per-backend semantics: `MjrfRenderer` renders the HDRI to a tone-mapped
  8-bit cubemap (Reinhard `x/(1+x)` after `2**exposure` gain) used as skybox
  and `LIGHT_IMAGE`; the light intensity is `55000 * strength *
  (0.25 / mean_cube)` so differently bright HDRIs light a scene similarly
  (calibrated against Cycles+AgX: mean pixel 68 vs 65 on a toy scene, 68 vs 64
  on the box-cycle showcase frames).
  `BlenderRenderer` loads the `.hdr` directly as a world environment texture
  (Background strength = `strength`, view exposure = `exposure`).
- Orientation is validated on both backends against a direction-encoded HDRI:
  view azimuth `a` and elevation `e` sample the equirect map at
  `(a - rotation_deg, e)`, where the equirect map has +X at u=0, +Y at u=0.25,
  +Z at v=0 (top). (Cycles' world equirect lookup is mirrored/rotated
  internally; `BlenderRenderer` compensates with a Mapping node scale
  `(1, -1, 1)` and z-rotation `180 + rotation_deg`.)

## HDRI assets

HDRIs live in the repository-level `assets/hdri/` (shared by all skills; see
`assets/hdri/provenance.json` for Poly Haven sources, CC0-1.0 license and
SHA-256). Override the directory with `FOUNDRY_HDRI_DIR`; `hdri_path(name)`
accepts a bare file name (looked up in that directory) or a path.

MuJoCo itself cannot load Radiance `.hdr` files, so `renderers.py` provides:

- `load_hdri(path) -> float32 (H, W, 3)` — Radiance RGBE decoder (flat and
  RLE scanlines; `c * 2**(e-136)`).
- `equirect_to_cubemap(equirect, face, rotation_deg=0) -> (6, face, face, 3)` —
  resamples to MuJoCo/Filament cubemap faces (+X, -X, +Z, -Z, -Y, +Y) with
  the rotation convention above.
- `hdri_cubemap_bytes(path, face=256, rotation_deg=0, exposure=0)` — adds a
  Reinhard tone map, quantizes to 8-bit linear RGB, returns `(bytes, mean)`
  cached per argument tuple.

## Provenance

The only provenance change in exports is the `"renderer"` key (resolved
backend name). Per-episode appearance is already recorded in the source HDF5
under each demo's `ep_meta.scene.diversity.appearance` and travels with the
dataset; renderers never mutate it.

## Tests

`scripts/test_renderers.py` covers RGBE decoding (RLE and flat), the
equirect→cubemap orientation/rotation conventions, appearance normalization
and extraction from `ep_meta`, backend selection and auto fallback
(monkeypatched), `CameraRecorder` with a duck-typed renderer and
`compose_renders.begin_episode` forwarding, plus real renders for whichever
backends are installed (skipped otherwise).
