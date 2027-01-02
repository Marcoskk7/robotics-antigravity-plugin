"""Pluggable frame renderers for data-flywheel exports and report images.

A renderer is any object that duck-types the frame interface of
``mujoco.Renderer``:

    update_scene(data, camera=camera)   # camera: model camera name or MjvCamera
    render() -> np.ndarray              # uint8 (H, W, 3), row 0 = top

Optional methods: ``close()`` and ``begin_episode(ep_meta)``.  ``begin_episode``
is called once per demo before its replay so a renderer can pick up the
episode's appearance (``ep_meta["scene"]["diversity"]["appearance"]``, sampled
by the ``diversity`` skill); renderers that do not support it simply omit it.

Three implementations ship here.  ``renderer="auto"`` tries them in the order
:data:`DEFAULT_ORDER` and returns the first one that imports and constructs:

* ``MjrfRenderer`` (``"mjrf"``) -- MuJoCo's Filament PBR renderer
  (``mujoco.mjrf``, bundled with ``mujoco>=4.2``).  Fast (milliseconds per
  frame) and honours the HDRI appearance (environment light + visible
  backdrop).
* ``BlenderRenderer`` (``"blender"``) -- Cycles path tracing through ``bpy``
  (pip ``bpy``).  Highest fidelity and honours the HDRI appearance, but takes
  seconds per frame at export image sizes, so it is the fallback / opt-in
  choice rather than the everyday one.  ``bpy`` is a process-wide singleton:
  only one ``BlenderRenderer`` may be alive at a time; constructing a new one
  resets the scene of any previous instance.
* ``MujocoRenderer`` (``"mujoco"``) -- the classic ``mujoco.Renderer``
  (OpenGL); ignores ``appearance``.

Appearance (optional mapping; sampled per episode by ``diversity``):

    {"hdri": "kiara_interior_1k.hdr",  # file name in <repo>/assets/hdri, or a path
     "strength": 1.25,                 # environment light multiplier
     "exposure": 0.35,                 # tone-mapping exposure, EV
     "rotation_deg": 0.0}              # rotate the environment CCW about +Z (seen from above)

``appearance="default"`` means :data:`DEFAULT_APPEARANCE`; ``None``/``False``
disables environment lighting.  HDRI files live in the repository-level
``assets/hdri`` directory (Poly Haven CC0, see its ``provenance.json``);
``FOUNDRY_HDRI_DIR`` overrides the directory.  MuJoCo itself cannot load
Radiance ``.hdr`` files, so ``MjrfRenderer`` decodes the equirectangular HDRI
here into a 6-face 8-bit linear cubemap and uploads it through the mjrf scene
API (skybox + ``LIGHT_IMAGE`` light).  The compiled ``MjModel`` is never
modified, so physics and replay stay byte-identical.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ORDER: tuple[str, ...] = ("mjrf", "blender", "mujoco")

# The look validated for the box-cycle showcase (v5 style): an indoor HDRI room
# behind the workbench, lit by the environment only.
DEFAULT_APPEARANCE: dict[str, Any] = {
    "hdri": "kiara_interior_1k.hdr",
    "strength": 1.25,
    "exposure": 0.35,
    "rotation_deg": 0.0,
}

_HDRI_FACE = 256  # cubemap face size in pixels for the mjrf environment
# Image-light intensity for an environment whose tone-mapped cube has mean
# luminance equal to _MJRF_REFERENCE_MEAN; scaled by ``strength`` and
# renormalised by the cube's actual mean so HDRIs of different brightness light
# a scene similarly.  Calibrated against Cycles + AgX with kiara_interior
# (strength 1.25, exposure 0.35): mean pixel 68 vs 65 on the toy scene, and
# 68 vs 64 on showcase box-cycle frames.
_MJRF_IMAGE_LIGHT = 55000.0
_MJRF_REFERENCE_MEAN = 0.25


class RendererUnavailable(RuntimeError):
    """The requested renderer (or any renderer, for ``auto``) is unavailable."""


# ---------------------------------------------------------------------------
# Availability and factory
# ---------------------------------------------------------------------------
def _module_available(name: str) -> bool:
    if name == "mujoco":
        try:
            import mujoco
        except Exception:  # noqa: BLE001
            return False
        return hasattr(mujoco, "Renderer")
    if name == "mjrf":
        try:
            _import_mjrf()
        except Exception:  # noqa: BLE001
            return False
        return True
    if name == "blender":
        try:
            return importlib.util.find_spec("bpy") is not None
        except (ImportError, ValueError):
            return False
    return False


def available(name: str) -> bool:
    """Whether renderer ``name`` can be imported in this process."""
    return name in DEFAULT_ORDER and _module_available(name)


def resolve(renderer: str = "auto") -> str:
    """Return the renderer name ``renderer="auto"`` would select."""
    if renderer != "auto":
        if renderer not in DEFAULT_ORDER:
            raise ValueError(f"unknown renderer {renderer!r}; expected 'auto' or one of {DEFAULT_ORDER}")
        if not _module_available(renderer):
            raise RendererUnavailable(f"renderer {renderer!r} is not available in this environment")
        return renderer
    for name in DEFAULT_ORDER:
        if _module_available(name):
            return name
    raise RendererUnavailable(f"no renderer available; tried {', '.join(DEFAULT_ORDER)}")


def make_renderer(
    model: Any,
    cameras: Sequence[str],
    height: int = 224,
    width: int = 224,
    *,
    renderer: str = "auto",
    appearance: Any = "default",
    **options: Any,
) -> Any:
    """Construct a frame renderer for ``model`` and ``cameras``.

    ``renderer="auto"`` tries :data:`DEFAULT_ORDER` in order and falls back to
    the next candidate when one cannot be constructed (e.g. no GPU device).
    An explicit name propagates construction errors instead of falling back.
    ``options`` are passed to the renderer class (e.g. ``samples`` or ``look``
    for ``BlenderRenderer``).
    """
    if not isinstance(renderer, str):
        raise TypeError("renderer must be 'auto' or a renderer name")
    if renderer != "auto" and renderer not in DEFAULT_ORDER:
        raise ValueError(f"unknown renderer {renderer!r}; expected 'auto' or one of {DEFAULT_ORDER}")
    order = DEFAULT_ORDER if renderer == "auto" else (renderer,)
    reasons: list[str] = []
    for name in order:
        if not _module_available(name):
            reasons.append(f"{name}: not importable")
            continue
        try:
            return _RENDERERS[name](model, cameras, height, width, appearance=appearance, **options)
        except ImportError as exc:
            if renderer != "auto":
                raise RendererUnavailable(f"renderer {name!r} is unavailable: {exc}") from exc
            reasons.append(f"{name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - auto mode falls through to the next candidate
            if renderer != "auto":
                raise
            reasons.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RendererUnavailable("; ".join(reasons))


# ---------------------------------------------------------------------------
# Appearance and HDRI assets
# ---------------------------------------------------------------------------
def normalize_appearance(appearance: Any) -> dict[str, Any] | None:
    """Return a complete appearance dict, or ``None`` when disabled."""
    if appearance is None or appearance is False:
        return None
    if appearance is True or appearance == "default":
        return dict(DEFAULT_APPEARANCE)
    if isinstance(appearance, str):
        raise ValueError(f"appearance must be a mapping, 'default', None or False; got {appearance!r}")
    if not isinstance(appearance, Mapping):
        raise TypeError(f"appearance must be a mapping, 'default', None or False; got {type(appearance).__name__}")
    merged = dict(DEFAULT_APPEARANCE)
    merged.update({key: value for key, value in appearance.items() if value is not None})
    merged["hdri"] = str(merged["hdri"])
    for key in ("strength", "exposure", "rotation_deg"):
        merged[key] = float(merged[key])
        if not math.isfinite(merged[key]):
            raise ValueError(f"appearance[{key!r}] must be finite")
    if merged["strength"] <= 0:
        raise ValueError("appearance['strength'] must be positive")
    return merged


def appearance_from_episode(ep_meta: Any) -> dict[str, Any] | None:
    """Extract ``ep_meta["scene"]["diversity"]["appearance"]`` if present."""
    if not isinstance(ep_meta, Mapping):
        return None
    scene = ep_meta.get("scene")
    if not isinstance(scene, Mapping):
        return None
    diversity = scene.get("diversity")
    if not isinstance(diversity, Mapping):
        return None
    appearance = diversity.get("appearance")
    return dict(appearance) if isinstance(appearance, Mapping) else None


def hdri_dir() -> Path:
    override = os.environ.get("FOUNDRY_HDRI_DIR")
    if override:
        return Path(override).expanduser()
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "assets" / "hdri"
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[5] / "assets" / "hdri"


def hdri_path(name: str | os.PathLike[str]) -> Path:
    direct = Path(os.fspath(name)).expanduser()
    if direct.is_absolute() or direct.exists():
        return direct
    candidate = hdri_dir() / direct.name
    if not candidate.is_file():
        raise FileNotFoundError(
            f"HDRI {name!r} not found at {candidate}; put it in assets/hdri or set FOUNDRY_HDRI_DIR"
        )
    return candidate


@functools.lru_cache(maxsize=16)
def _load_hdri_cached(path: str) -> np.ndarray:
    array = _decode_rgbe(Path(path).read_bytes())
    array.setflags(write=False)
    return array


def load_hdri(path: str | os.PathLike[str]) -> np.ndarray:
    """Decode a Radiance RGBE ``.hdr`` file into float32 linear RGB (H, W, 3)."""
    return _load_hdri_cached(str(Path(path).resolve()))


def _decode_rgbe(raw: bytes) -> np.ndarray:
    pos = 0

    def read_line(pos: int) -> tuple[bytes, int]:
        end = raw.find(b"\n", pos)
        if end < 0:
            raise ValueError("truncated .hdr header")
        return raw[pos:end].strip(), end + 1

    magic, pos = read_line(pos)
    if not magic.startswith(b"#?"):
        raise ValueError("not a Radiance .hdr file")
    while True:
        line, pos = read_line(pos)
        if line == b"":
            break
        if line.startswith(b"FORMAT=") and line != b"FORMAT=32-bit_rle_rgbe":
            raise ValueError(f"unsupported .hdr format: {line!r}")
    resolution, pos = read_line(pos)
    parts = resolution.split()
    if len(parts) != 4 or parts[0] != b"-Y" or parts[2] != b"+X":
        raise ValueError(f"unsupported .hdr resolution line: {resolution!r}")
    height, width = int(parts[1]), int(parts[3])

    pixels = np.empty((height, width, 4), dtype=np.uint8)
    total = len(raw)
    for y in range(height):
        rle = (
            8 <= width <= 0x7FFF
            and pos + 4 <= total
            and raw[pos] == 2
            and raw[pos + 1] == 2
            and (raw[pos + 2] & 0x80) == 0
        )
        if rle:
            if (raw[pos + 2] << 8 | raw[pos + 3]) != width:
                raise ValueError(f"bad .hdr scanline width at row {y}")
            pos += 4
            row = pixels[y]
            for channel in range(4):
                x = 0
                while x < width:
                    code = raw[pos]
                    pos += 1
                    if code > 128:
                        count = code - 128
                        if x + count > width:
                            raise ValueError("bad .hdr run length")
                        row[x : x + count, channel] = raw[pos]
                        pos += 1
                    else:
                        count = code
                        if count == 0 or x + count > width or pos + count > total:
                            raise ValueError("bad .hdr literal run")
                        row[x : x + count, channel] = np.frombuffer(raw, np.uint8, count, pos)
                        pos += count
                    x += count
        else:
            chunk = width * 4
            if pos + chunk > total:
                raise ValueError("truncated .hdr pixel data")
            pixels[y] = np.frombuffer(raw, np.uint8, chunk, pos).reshape(width, 4)
            pos += chunk

    exponent = pixels[..., 3].astype(np.float32)
    scale = np.zeros_like(exponent)
    nonzero = exponent > 0
    scale[nonzero] = np.exp2(exponent[nonzero] - 136.0)
    return pixels[..., :3].astype(np.float32) * scale[..., None]


def equirect_to_cubemap(equirect: np.ndarray, face: int, rotation_deg: float = 0.0) -> np.ndarray:
    """Resample an equirectangular (H, W, 3) map into 6 cube faces (6, face, face, 3).

    Face order and orientation follow MuJoCo / Filament cubemaps
    (``height = 6 * width``): +X, -X, +Z(zenith), -Z(nadir), -Y, +Y in MuJoCo's
    z-up world frame.  ``rotation_deg`` rotates the environment content
    counter-clockwise about +Z (seen from above): a feature originally at
    direction ``d`` appears at ``Rz(rotation_deg) @ d``.
    """
    src_h, src_w = equirect.shape[:2]
    coords = (2.0 * (np.arange(face, dtype=np.float64) + 0.5) / float(face)) - 1.0
    sc, tc = np.meshgrid(coords, -coords, indexing="xy")  # tc: top row = +1
    ones = np.ones_like(sc)
    gl_faces = (
        (ones, tc, -sc),   # +X
        (-ones, tc, sc),   # -X
        (sc, ones, -tc),   # +Y_gl = +Z world (zenith)
        (sc, -ones, tc),   # -Y_gl = -Z world (nadir)
        (sc, tc, ones),    # +Z_gl = -Y world
        (-sc, tc, -ones),  # -Z_gl = +Y world
    )
    rot = math.radians(float(rotation_deg))
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    out = np.empty((6, face, face, 3), dtype=np.float32)
    for index, (gx, gy, gz) in enumerate(gl_faces):
        inv = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
        # OpenGL cubemap (y up) -> MuJoCo world (z up)
        mx, my, mz = gx * inv, -gz * inv, gy * inv
        if rot:
            # view ray -> original environment direction (content rotated +rot about Z)
            mx, my = cos_r * mx + sin_r * my, -sin_r * mx + cos_r * my
        azimuth = np.mod(np.arctan2(my, mx), 2.0 * np.pi)
        elevation = np.arcsin(np.clip(mz, -1.0, 1.0))
        fx = azimuth / (2.0 * np.pi) * src_w - 0.5
        fy = (0.5 - elevation / np.pi) * src_h - 0.5
        x0f = np.floor(fx)
        y0f = np.floor(fy)
        tx = (fx - x0f)[..., None]
        ty = (fy - y0f)[..., None]
        x0 = np.mod(x0f.astype(np.int64), src_w)
        x1 = np.mod(x0 + 1, src_w)
        y0 = np.clip(y0f.astype(np.int64), 0, src_h - 1)
        y1 = np.clip(y0 + 1, 0, src_h - 1)
        top = equirect[y0, x0] * (1.0 - tx) + equirect[y0, x1] * tx
        bottom = equirect[y1, x0] * (1.0 - tx) + equirect[y1, x1] * tx
        out[index] = top * (1.0 - ty) + bottom * ty
    return out


@functools.lru_cache(maxsize=32)
def hdri_cubemap_bytes(
    path: str, face: int = _HDRI_FACE, rotation_deg: float = 0.0, exposure: float = 0.0
) -> tuple[bytes, float]:
    """Tone-map an HDRI into 8-bit linear cubemap bytes for ``mjrf``.

    Returns ``(bytes, mean_linear)`` where ``bytes`` is the 6-face image in
    MuJoCo cubemap layout (``height = 6 * width``, RGB8, linear) and
    ``mean_linear`` is the mean of the tone-mapped linear values (used to
    normalise the image-light intensity).
    """
    equirect = load_hdri(path)
    cube = equirect_to_cubemap(equirect, int(face), float(rotation_deg))
    exposed = np.maximum(cube, 0.0) * (2.0 ** float(exposure))
    mapped = exposed / (1.0 + exposed)  # Reinhard; keeps bright windows from clipping flat
    quantised = np.round(np.clip(mapped, 0.0, 1.0) * 255.0).astype(np.uint8)
    return quantised.tobytes(), float(mapped.mean())


# ---------------------------------------------------------------------------
# Classic MuJoCo OpenGL renderer
# ---------------------------------------------------------------------------
class MujocoRenderer:
    """``mujoco.Renderer`` behind the frame-renderer interface (no appearance)."""

    name = "mujoco"

    def __init__(
        self, model: Any, cameras: Sequence[str], height: int = 224, width: int = 224,
        *, appearance: Any = "default",
    ) -> None:
        import mujoco

        self._renderer = mujoco.Renderer(model, int(height), int(width))

    def update_scene(self, data: Any, camera: Any) -> None:
        self._renderer.update_scene(data, camera=camera)

    def render(self) -> np.ndarray:
        return self._renderer.render()

    def close(self) -> None:
        self._renderer.close()


# ---------------------------------------------------------------------------
# MuJoCo Filament (mjrf)
# ---------------------------------------------------------------------------
def _import_mjrf():
    import mujoco  # noqa: F401
    from mujoco import mjrf
    from mujoco.rendering.filament import renderer as fr

    try:
        import mujoco.studio.window  # noqa: F401  registers filament:/ VFS providers
    except ImportError:
        pass
    return mjrf, fr


class MjrfRenderer:
    """MuJoCo's Filament PBR renderer (``mujoco.mjrf``) with HDRI appearance.

    Each distinct appearance uploads one cubemap texture (~1.2 MB) and one
    image light; mjrf exposes no resource free, so a long-lived renderer keeps
    them for its lifetime (bounded by the number of unique appearances).
    """

    name = "mjrf"

    def __init__(
        self, model: Any, cameras: Sequence[str], height: int = 224, width: int = 224,
        *, appearance: Any = "default",
    ) -> None:
        mjrf, fr = _import_mjrf()
        import mujoco

        self._mujoco = mujoco
        self._mjrf = mjrf
        self._model = model
        self._height, self._width = int(height), int(width)
        self._ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL))
        self._renderer = fr.Renderer(self._ctx)
        self._scene = self._renderer.scene("scene")
        self._scene.configure_from_model(model)
        self._resources = mjrf.ModelResources(self._ctx, model)
        self._model_lights = mjrf.ModelLights(self._scene, self._resources)
        self._renderables = mjrf.ModelRenderables(self._scene, self._resources)
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1.0
        option.geomgroup[3] = 0.0  # collision geoms stay hidden, like the classic renderer
        self._renderables.set_options(option)
        self._buffer = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        self._renderer.target("out", self._buffer)
        self._view = fr.View(scene="scene", target="out", headlight=False)
        self._cameras: dict[str, Any] = {}
        self._textures: list[Any] = []
        self._image_light: Any = None
        self._applied: tuple[Any, ...] | None = None
        self.apply_appearance(appearance)

    def _camera(self, camera: Any) -> Any:
        if not isinstance(camera, str):
            return camera
        if camera not in self._cameras:
            mujoco = self._mujoco
            cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cam_id < 0:
                raise ValueError(f"camera {camera!r} not found in the model")
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = cam_id
            self._cameras[camera] = cam
        return self._cameras[camera]

    def apply_appearance(self, appearance: Any) -> None:
        """Set (or replace) the HDRI skybox + environment light; None keeps the scene as is."""
        app = normalize_appearance(appearance)
        if app is None:
            return
        key = (app["hdri"], app["strength"], app["exposure"], app["rotation_deg"])
        if key == self._applied:
            return
        path = str(hdri_path(app["hdri"]).resolve())
        cube, mean_linear = hdri_cubemap_bytes(
            path, _HDRI_FACE, float(app["rotation_deg"]), float(app["exposure"])
        )
        mjrf = self._mjrf
        config = mjrf.TextureConfig()
        config.format = mjrf.PixelFormat.PIXEL_FORMAT_RGB8
        config.sampler_type = mjrf.SamplerType.TEXTURE_CUBE
        config.width = _HDRI_FACE
        config.height = 6 * _HDRI_FACE
        config.color_space = mjrf.ColorSpace.COLORSPACE_LINEAR
        texture = self._ctx.create_texture(config)
        tex_data = mjrf.TextureData()
        tex_data.set_image(cube)
        texture.upload(tex_data)
        self._scene.set_skybox(texture)
        params = mjrf.LightParams()
        params.type = mjrf.LightType.LIGHT_IMAGE
        params.texture = texture
        params.intensity = (
            _MJRF_IMAGE_LIGHT * float(app["strength"]) * (_MJRF_REFERENCE_MEAN / max(mean_linear, 1e-3))
        )
        light = self._ctx.create_light(params)
        if self._image_light is not None:
            self._scene.remove_light(self._image_light)
        self._scene.add_light(light)
        self._image_light = light
        self._textures.append(texture)
        self._applied = key

    def begin_episode(self, ep_meta: Any) -> None:
        appearance = appearance_from_episode(ep_meta)
        if appearance is not None:
            self.apply_appearance(appearance)

    def update_scene(self, data: Any, camera: Any) -> None:
        self._view.camera = self._mujoco.mjv_camera2GLCamera(self._model, data, self._camera(camera))
        self._model_lights.update(data)
        self._renderables.update(data)

    def render(self) -> np.ndarray:
        self._renderer.render([self._view])
        return self._buffer.copy()

    def close(self) -> None:
        self._view = None
        self._renderer = None
        self._scene = None
        self._textures = []
        self._image_light = None


# ---------------------------------------------------------------------------
# Blender Cycles (bpy)
# ---------------------------------------------------------------------------
_GEOM_PLANE = 0
_GEOM_SPHERE = 2
_GEOM_CAPSULE = 3
_GEOM_ELLIPSOID = 4
_GEOM_CYLINDER = 5
_GEOM_BOX = 6
_GEOM_MESH = 7


def _bpy_modules() -> tuple[Any, Any, Any]:
    try:
        import bpy
        from mathutils import Matrix, Vector
    except ImportError as exc:
        raise ImportError("the blender renderer needs the 'bpy' module (pip install bpy)") from exc
    return bpy, Matrix, Vector


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgba_to_linear(rgba: Sequence[float]) -> tuple[float, float, float, float]:
    r, g, b, a = (float(v) for v in rgba)
    return _srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), a


def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _world_matrix(matrix_cls: Any, pos: Any, rot: np.ndarray) -> Any:
    r = np.asarray(rot, dtype=float).reshape(3, 3)
    return matrix_cls(
        (
            (r[0, 0], r[0, 1], r[0, 2], float(pos[0])),
            (r[1, 0], r[1, 1], r[1, 2], float(pos[1])),
            (r[2, 0], r[2, 1], r[2, 2], float(pos[2])),
            (0.0, 0.0, 0.0, 1.0),
        )
    )


def _mesh_from_arrays(bpy: Any, name: str, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None = None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.validate()
    if uvs is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        flat = uvs.reshape(-1, 2)
        for i, uv in enumerate(flat):
            layer.data[i].uv = (float(uv[0]), float(uv[1]))
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def _build_mesh_geom(bpy: Any, model: Any, geom_id: int, flip_v: bool):
    mid = int(model.geom_dataid[geom_id])
    vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64).reshape(-1, 3)
    fadr, fnum = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
    faces = np.asarray(model.mesh_face[fadr : fadr + fnum], dtype=np.int64).reshape(-1, 3)
    uvs = None
    tcadr, tcnum = int(model.mesh_texcoordadr[mid]), int(model.mesh_texcoordnum[mid])
    if tcnum > 0:
        texcoord = np.asarray(model.mesh_texcoord[tcadr : tcadr + tcnum], dtype=np.float64).reshape(-1, 2)
        face_tc = np.asarray(model.mesh_facetexcoord[fadr : fadr + fnum], dtype=np.int64).reshape(-1, 3)
        if face_tc.max() >= tcnum:
            face_tc = face_tc - tcadr
        uvs = texcoord[np.clip(face_tc, 0, tcnum - 1)].copy()
        if flip_v:
            uvs[..., 1] = 1.0 - uvs[..., 1]
    return _mesh_from_arrays(bpy, f"mesh_{mid}", verts, faces, uvs)


def _build_box(bpy: Any, half: Sequence[float]):
    hx, hy, hz = (float(v) for v in half)
    verts = np.array(
        [[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=float,
    )
    faces = np.array(
        [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]],
        dtype=np.int64,
    )
    mesh = bpy.data.meshes.new("box")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    return mesh


def _build_plane(bpy: Any, half_side: float):
    s = float(half_side)
    mesh = bpy.data.meshes.new("plane")
    mesh.from_pydata([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], [], [[0, 1, 2, 3]])
    mesh.update()
    return mesh


def _lathe(bpy: Any, name: str, profile: Sequence[tuple[float, float]], segments: int):
    """Revolve a (radius, z) profile (top to bottom, ends may be poles r=0) around Z."""
    verts: list[list[float]] = []
    rings: list[list[int] | None] = []
    for radius, z in profile:
        if radius <= 1e-12:
            rings.append(None)
            pole = len(verts)
            verts.append([0.0, 0.0, float(z)])
            rings[-1] = [pole]
        else:
            ring = []
            for i in range(segments):
                angle = 2.0 * math.pi * i / segments
                ring.append(len(verts))
                verts.append([float(radius) * math.cos(angle), float(radius) * math.sin(angle), float(z)])
            rings.append(ring)
    faces: list[list[int]] = []
    for upper, lower in zip(rings[:-1], rings[1:]):
        if upper is None or lower is None:
            continue
        if len(upper) == 1 and len(lower) == 1:
            continue
        for i in range(segments):
            j = (i + 1) % segments
            if len(upper) == 1:
                faces.append([upper[0], lower[j], lower[i]])
            elif len(lower) == 1:
                faces.append([upper[i], upper[j], lower[0]])
            else:
                faces.append([upper[i], upper[j], lower[j], lower[i]])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def _build_cylinder(bpy: Any, radius: float, half_height: float, segments: int = 96):
    """Closed cylinder: side wall plus top/bottom caps (the lathe profile alone is hollow)."""
    r, h = float(radius), float(half_height)
    verts: list[list[float]] = []
    for z in (-h, h):
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            verts.append([r * math.cos(angle), r * math.sin(angle), z])
    verts += [[0.0, 0.0, -h], [0.0, 0.0, h]]
    faces: list[list[int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, segments + j, segments + i])
        faces.append([2 * segments, j, i])
        faces.append([2 * segments + 1, segments + i, segments + j])
    mesh = bpy.data.meshes.new("cylinder")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def _build_sphere(bpy: Any, radius: float, segments: int = 48):
    profile = []
    rings = 24
    for k in range(rings + 1):
        theta = math.pi * k / rings
        r = radius * math.sin(theta)
        z = radius * math.cos(theta)
        profile.append((r if 1e-9 < k < rings else 0.0, z))
    return _lathe(bpy, "sphere", profile, segments)


def _build_capsule(bpy: Any, radius: float, half_length: float, segments: int = 48):
    profile = [(0.0, half_length + radius)]
    cap_rings = 8
    for k in range(1, cap_rings + 1):
        theta = (math.pi / 2.0) * k / cap_rings
        profile.append((radius * math.sin(theta), half_length + radius * math.cos(theta)))
        if k == cap_rings:
            profile.append((radius, half_length))
            profile.append((radius, -half_length))
    for k in range(cap_rings, 0, -1):
        theta = (math.pi / 2.0) * k / cap_rings
        profile.append((radius * math.sin(theta), -(half_length + radius * math.cos(theta))))
    profile.append((0.0, -(half_length + radius)))
    return _lathe(bpy, "capsule", profile, segments)


class BlenderRenderer:
    """Cycles path-tracing renderer built directly from the compiled ``MjModel``.

    Mirrors the "showcase" look of the render-compare experiment: PBR materials
    from the model's texture roles, scene-referred AgX view transform, and the
    HDRI appearance as a world environment (or a neutral gradient sky when no
    appearance is active).  Only visual geoms (geom group != 3) are built.
    """

    name = "blender"

    def __init__(
        self, model: Any, cameras: Sequence[str], height: int = 224, width: int = 224,
        *, appearance: Any = "default", samples: int = 32, view_transform: str = "AgX",
        look: str = "AgX - Punchy", world_strength: float = 0.4, sun_energy: float = 0.0,
        uv_flip_v: bool = True,
    ) -> None:
        import mujoco

        bpy, Matrix, _Vector = _bpy_modules()
        self._mujoco = mujoco
        self._bpy = bpy
        self._Matrix = Matrix
        self._model = model
        self._height, self._width = int(height), int(width)
        self._world_strength = float(world_strength)
        self._tmp_dir = tempfile.mkdtemp(prefix="foundry_blender_")
        self._frame_path = str(Path(self._tmp_dir) / "frame.png")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        self._scene = bpy.context.scene
        self._objects: list[tuple[Any, int]] = []
        self._build_objects(model, uv_flip_v)
        self._build_camera()
        self._world = bpy.data.worlds.new("World")
        self._world.use_nodes = True
        self._scene.world = self._world
        self._set_world(None, self._world_strength, 0.0)
        if sun_energy > 0:
            self._build_sun(float(sun_energy))
        self._configure_cycles(int(samples), view_transform, look)
        self.apply_appearance(appearance)

    # -- scene construction -------------------------------------------------
    def _build_objects(self, model: Any, flip_v: bool) -> None:
        bpy = self._bpy
        mujoco = self._mujoco
        mat_cache: dict[tuple[Any, ...], Any] = {}
        for g in range(model.ngeom):
            if int(model.geom_group[g]) == 3:
                continue
            gtype = int(model.geom_type[g])
            mat_id = int(model.geom_matid[g])
            rgba = [float(v) for v in model.geom_rgba[g]]
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            if gtype == _GEOM_MESH:
                mesh = _build_mesh_geom(bpy, model, g, flip_v)
                obj_name = f"geom_{g}_" + (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) or ""
                )
            elif gtype == _GEOM_BOX:
                mesh = _build_box(bpy, model.geom_size[g])
                obj_name = gname
            elif gtype == _GEOM_PLANE:
                mesh = _build_plane(bpy, float(model.geom_size[g][0]))
                obj_name = gname
            elif gtype == _GEOM_CYLINDER:
                mesh = _build_cylinder(bpy, float(model.geom_size[g][0]), float(model.geom_size[g][1]))
                obj_name = gname
            elif gtype == _GEOM_SPHERE:
                mesh = _build_sphere(bpy, float(model.geom_size[g][0]))
                obj_name = gname
            elif gtype == _GEOM_CAPSULE:
                mesh = _build_capsule(bpy, float(model.geom_size[g][0]), float(model.geom_size[g][1]))
                obj_name = gname
            else:  # ellipsoid, hfield, sdf, ...
                print(f"blender renderer: skipping geom {g} of type {gtype}")
                continue

            if mat_id >= 0:
                mkey: tuple[Any, ...] = ("mat", mat_id)
                if mkey not in mat_cache:
                    mat_cache[mkey] = self._textured_material(mat_id, model, f"mujoco_mat_{mat_id}")
                material = mat_cache[mkey]
            else:
                mkey = ("rgba", tuple(round(v, 4) for v in rgba))
                if mkey not in mat_cache:
                    mat_cache[mkey] = self._plain_material(f"rgba_{g}", _rgba_to_linear(rgba))
                material = mat_cache[mkey]

            obj = bpy.data.objects.new(obj_name, mesh)
            obj.data.materials.append(material)
            self._scene.collection.objects.link(obj)
            obj.matrix_world = _world_matrix(
                self._Matrix, model.geom_pos[g], _quat_to_mat(model.geom_quat[g])
            )
            self._objects.append((obj, g))

    def _texture_paths(self, model: Any, mat_id: int) -> dict[int, str]:
        mujoco = self._mujoco
        out: dict[int, str] = {}
        for role, tid in enumerate(model.mat_texid[mat_id]):
            if tid < 0:
                continue
            adr = int(model.tex_pathadr[tid])
            out[role] = model.paths[adr:].split(b"\0")[0].decode()
        return out

    def _image_node(self, nt: Any, path: str, colorspace: str, x: float, y: float) -> Any:
        bpy = self._bpy
        image = bpy.data.images.load(path, check_existing=True)
        image.colorspace_settings.name = colorspace
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = image
        node.location = (x, y)
        return node

    def _textured_material(self, mat_id: int, model: Any, name: str) -> Any:
        bpy = self._bpy
        mujoco = self._mujoco
        role_rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        role_occlusion = int(mujoco.mjtTextureRole.mjTEXROLE_OCCLUSION)
        role_roughness = int(mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS)
        role_metallic = int(mujoco.mjtTextureRole.mjTEXROLE_METALLIC)
        role_normal = int(mujoco.mjtTextureRole.mjTEXROLE_NORMAL)
        material = bpy.data.materials.new(name=name)
        material.use_nodes = True
        nt = material.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = _rgba_to_linear(model.mat_rgba[mat_id])
        paths = self._texture_paths(model, mat_id)
        if role_rgb in paths:
            albedo = self._image_node(nt, paths[role_rgb], "sRGB", -520, 300)
            nt.links.new(albedo.outputs["Color"], bsdf.inputs["Base Color"])
        if role_metallic in paths:
            metal = self._image_node(nt, paths[role_metallic], "Non-Color", -520, 0)
            nt.links.new(metal.outputs["Color"], bsdf.inputs["Metallic"])
        else:
            bsdf.inputs["Metallic"].default_value = float(model.mat_metallic[mat_id])
        if role_roughness in paths:
            rough = self._image_node(nt, paths[role_roughness], "Non-Color", -520, -300)
            nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = float(model.mat_roughness[mat_id])
        if role_normal in paths:
            normal_tex = self._image_node(nt, paths[role_normal], "Non-Color", -720, -600)
            normal_map = nt.nodes.new("ShaderNodeNormalMap")
            normal_map.location = (-360, -600)
            nt.links.new(normal_tex.outputs["Color"], normal_map.inputs["Color"])
            nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
        if role_occlusion in paths:
            occlusion = self._image_node(nt, paths[role_occlusion], "Non-Color", -720, 150)
            mix = nt.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs["Fac"].default_value = 1.0
            nt.links.new(albedo.outputs["Color"], mix.inputs["Color1"])
            nt.links.new(occlusion.outputs["Color"], mix.inputs["Color2"])
            nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
        return material

    def _plain_material(self, name: str, rgba: tuple[float, float, float, float], roughness: float = 0.45) -> Any:
        bpy = self._bpy
        material = bpy.data.materials.new(name=name)
        material.use_nodes = True
        bsdf = material.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (float(rgba[0]), float(rgba[1]), float(rgba[2]), 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = 0.0
        if len(rgba) > 3 and float(rgba[3]) < 0.999:
            bsdf.inputs["Alpha"].default_value = float(rgba[3])
        return material

    def _build_camera(self) -> None:
        bpy = self._bpy
        self._cam_data = bpy.data.cameras.new("renderer_camera")
        self._cam_data.sensor_fit = "VERTICAL"
        self._cam_data.sensor_height = 24.0
        self._cam_data.clip_start = 0.02
        self._cam_data.clip_end = 100.0
        self._cam_obj = bpy.data.objects.new("renderer_camera", self._cam_data)
        self._scene.collection.objects.link(self._cam_obj)
        self._scene.camera = self._cam_obj

    def _build_sun(self, sun_energy: float) -> None:
        bpy = self._bpy
        sun_data = bpy.data.lights.new("key_sun", "SUN")
        sun_data.energy = float(sun_energy)
        sun_data.angle = math.radians(9.0)
        sun = bpy.data.objects.new("key_sun", sun_data)
        self._scene.collection.objects.link(sun)
        direction = np.array([0.18, 0.42, -1.0])
        direction = direction / np.linalg.norm(direction)
        zs = -direction
        xs = np.cross(np.array([0.0, 0.0, 1.0]), zs)
        xs = xs / np.linalg.norm(xs)
        ys = np.cross(zs, xs)
        sun.matrix_world = _world_matrix(self._Matrix, np.array([0.3, -0.4, 2.0]), np.column_stack([xs, ys, zs]))

    def _set_world(self, hdri: str | None, strength: float, rotation_deg: float) -> None:
        bpy = self._bpy
        nt = self._world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        background = nt.nodes.new("ShaderNodeBackground")
        background.inputs["Strength"].default_value = float(strength)
        nt.links.new(background.outputs["Background"], out.inputs["Surface"])
        if hdri:
            env = nt.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(hdri), check_existing=True)
            env.projection = "EQUIRECTANGULAR"
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            mapping = nt.nodes.new("ShaderNodeMapping")
            # Blender's world equirect lookup has its own yaw/mirror convention
            # (measured on a direction-encoded HDRI: scale (1, -1, 1) and
            # z-rotation (180 deg + rotation_deg) makes view azimuth a sample
            # azimuth (a - rotation_deg), matching MjrfRenderer and load_hdri).
            mapping.inputs["Scale"].default_value = (1.0, -1.0, 1.0)
            mapping.inputs["Rotation"].default_value = (
                0.0, 0.0, math.radians(180.0 + float(rotation_deg)),
            )
            nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
            nt.links.new(env.outputs["Color"], background.inputs["Color"])
            return
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tex_coord.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], background.inputs["Color"])
        elements = ramp.color_ramp.elements
        elements[0].position = 0.0
        elements[0].color = (0.20, 0.20, 0.21, 1.0)
        elements[1].position = 0.5
        elements[1].color = (0.95, 0.93, 0.88, 1.0)
        extra = elements.new(0.62)
        extra.color = (0.80, 0.85, 0.95, 1.0)
        extra = elements.new(0.9)
        extra.color = (0.55, 0.66, 0.86, 1.0)

    def _configure_cycles(self, samples: int, view_transform: str, look: str) -> None:
        bpy = self._bpy
        scene = self._scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        forced = os.environ.get("CYCLES_DEVICE", "").upper()
        candidates = (
            [forced] if forced
            else (["OPTIX", "CUDA", "METAL"] if sys.platform != "darwin" else ["METAL"])
        )
        for device_type in candidates:
            try:
                prefs.compute_device_type = device_type
                prefs.get_devices()
                gpus = [dev for dev in prefs.devices if dev.type == device_type]
            except Exception as exc:  # noqa: BLE001
                print("cycles GPU setup failed for", device_type, ":", exc)
                continue
            if gpus:
                for dev in prefs.devices:
                    dev.use = dev.type == device_type
                print("cycles GPU:", device_type, [dev.name for dev in gpus])
                break
        else:
            print("cycles: no GPU device found, falling back to CPU")
            scene.cycles.device = "CPU"
        scene.cycles.samples = int(samples)
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:  # noqa: BLE001
            pass
        if scene.cycles.device == "GPU":
            try:
                scene.cycles.denoising_use_gpu = True
            except Exception as exc:  # noqa: BLE001
                print("cycles: GPU denoising not enabled:", exc)
        scene.render.use_persistent_data = True
        scene.render.resolution_x = self._width
        scene.render.resolution_y = self._height
        scene.render.resolution_percentage = 100
        scene.render.film_transparent = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = view_transform
        try:
            scene.view_settings.look = look
        except Exception as exc:  # noqa: BLE001
            print("look not set:", look, exc)
        scene.view_settings.exposure = 0.0

    # -- appearance / per-episode hooks --------------------------------------
    def apply_appearance(self, appearance: Any) -> None:
        app = normalize_appearance(appearance)
        if app is None:
            self._set_world(None, self._world_strength, 0.0)
            self._scene.view_settings.exposure = 0.0
            return
        self._set_world(str(hdri_path(app["hdri"]).resolve()), float(app["strength"]), float(app["rotation_deg"]))
        self._scene.view_settings.exposure = float(app["exposure"])

    def begin_episode(self, ep_meta: Any) -> None:
        appearance = appearance_from_episode(ep_meta)
        if appearance is not None:
            self.apply_appearance(appearance)

    # -- per-frame ------------------------------------------------------------
    def _update_camera(self, data: Any, camera: Any) -> None:
        mujoco = self._mujoco
        if isinstance(camera, str):
            cam_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cam_id < 0:
                raise ValueError(f"camera {camera!r} not found in the model")
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = cam_id
        else:
            cam = camera
        pose = _camera_pose(mujoco, self._model, data, cam)
        pos, forward, up, fovy_deg = pose
        z = -forward / np.linalg.norm(forward)
        y = up - np.dot(up, z) * z
        y = y / np.linalg.norm(y)
        x = np.cross(y, z)
        self._cam_obj.matrix_world = _world_matrix(self._Matrix, pos, np.column_stack([x, y, z]))
        self._cam_data.lens = 12.0 / math.tan(math.radians(fovy_deg) / 2.0)

    def update_scene(self, data: Any, camera: Any) -> None:
        for obj, geom_id in self._objects:
            obj.matrix_world = _world_matrix(
                self._Matrix, data.geom_xpos[geom_id], data.geom_xmat[geom_id].reshape(3, 3)
            )
        self._update_camera(data, camera)

    def render(self) -> np.ndarray:
        bpy = self._bpy
        self._scene.render.filepath = self._frame_path
        bpy.ops.render.render(write_still=True)
        from PIL import Image

        with Image.open(self._frame_path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()

    def close(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


def _camera_pose(mujoco: Any, model: Any, data: Any, cam: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(pos, forward, up, fovy_deg) as the MuJoCo renderers see ``cam``."""
    scene = mujoco.MjvScene(model, maxgeom=1000)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene
    )
    gl_camera = scene.camera[0]
    forward = np.array(gl_camera.forward, dtype=float)
    forward = forward / np.linalg.norm(forward)
    up = np.array(gl_camera.up, dtype=float)
    if cam.type == mujoco.mjtCamera.mjCAMERA_FREE:
        # gl_camera.pos is unreliable for small distances; the free-camera
        # position is lookat - distance * forward by definition.
        lookat = np.array([cam.lookat[0], cam.lookat[1], cam.lookat[2]], dtype=float)
        pos = lookat - float(cam.distance) * forward
        fovy = float(model.vis.global_.fovy)
    else:
        pos = np.array(gl_camera.pos, dtype=float)
        fixed = cam.type == mujoco.mjtCamera.mjCAMERA_FIXED
        fovy = float(model.cam_fovy[cam.fixedcamid]) if fixed else float(model.vis.global_.fovy)
    return pos, forward, up, fovy


_RENDERERS: dict[str, type] = {
    "mjrf": MjrfRenderer,
    "blender": BlenderRenderer,
    "mujoco": MujocoRenderer,
}
