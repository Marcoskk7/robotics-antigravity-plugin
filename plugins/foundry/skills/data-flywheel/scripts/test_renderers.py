"""Tests for pluggable frame renderers (``renderers.py``), appearance and HDRI decoding."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mujoco

import renderers
from replay import CameraRecorder, compose_renders

TOY_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="side_cam" pos="0 -1.6 0.9" xyaxes="1 0 0 0 0 1" fovy="60"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.55 0.55 0.6 1"/>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom name="arm_geom" type="capsule" size="0.04 0.2" pos="0 0 -0.15" rgba="0.8 0.2 0.15 1"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge" gear="1" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


def _toy_model():
    return mujoco.MjSpec.from_string(TOY_XML).compile()


def _free_camera():
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.8]
    cam.distance = 2.0
    cam.azimuth = 90.0
    cam.elevation = -15.0
    return cam


def _toy_state():
    model = _toy_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


# -- HDRI decoding -----------------------------------------------------------
def _rgbe_file(width: int, height: int, pixels: np.ndarray, *, rle: bool) -> bytes:
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {height} +X {width}\n".encode()
    body = bytearray()
    for y in range(height):
        if rle:
            body += bytes([2, 2, width >> 8, width & 0xFF])
            for channel in range(4):
                row = pixels[y, :, channel]
                x = 0
                while x < width:
                    run = min(127, width - x)
                    body += bytes([run]) + row[x : x + run].tobytes()
                    x += run
        else:
            body += pixels[y].tobytes()
    return header + bytes(body)


def test_decode_rgbe_rle_and_flat(tmp_path):
    rle_px = np.zeros((2, 8, 4), dtype=np.uint8)
    rle_px[..., 0], rle_px[..., 1], rle_px[..., 2], rle_px[..., 3] = 10, 20, 40, 136
    rle_px[1, 3] = [200, 50, 25, 137]
    rle_px[0, 0] = [255, 255, 255, 0]  # exponent 0 -> black
    rle_path = tmp_path / "rle.hdr"
    rle_path.write_bytes(_rgbe_file(8, 2, rle_px, rle=True))
    image = renderers.load_hdri(rle_path)
    assert image.shape == (2, 8, 3) and image.dtype == np.float32
    assert np.allclose(image[0, 1], [10.0, 20.0, 40.0])
    assert np.allclose(image[1, 3], [400.0, 100.0, 50.0])
    assert np.allclose(image[0, 0], 0.0)

    flat_px = np.zeros((2, 3, 4), dtype=np.uint8)
    flat_px[..., 0], flat_px[..., 3] = 100, 137  # value 200
    flat_px[1, 2] = [1, 2, 3, 136]
    flat_path = tmp_path / "flat.hdr"
    flat_path.write_bytes(_rgbe_file(3, 2, flat_px, rle=False))
    flat = renderers.load_hdri(flat_path)
    assert flat.shape == (2, 3, 3)
    assert np.allclose(flat[0, 0], [200.0, 0.0, 0.0])
    assert np.allclose(flat[1, 2], [1.0, 2.0, 3.0])


def test_decode_hdri_rejects_bad_files(tmp_path):
    path = tmp_path / "bad.hdr"
    path.write_bytes(b"not an hdr file\n")
    with pytest.raises(ValueError):
        renderers.load_hdri(path)
    path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 1 +X 1\n\x00\x00\x00\x00")
    with pytest.raises(ValueError):
        renderers.load_hdri(path)


# -- equirect -> cubemap -----------------------------------------------------
def _direction_equirect(width: int = 512, height: int = 256) -> np.ndarray:
    """Equirect map whose RGB is the world direction (cos el cos az, cos el sin az, sin el)."""
    cols = (np.arange(width) + 0.5) / width * 2.0 * np.pi
    rows = np.pi / 2.0 - (np.arange(height) + 0.5) / height * np.pi
    az, el = np.meshgrid(cols, rows)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1).astype(
        np.float32
    )


def test_equirect_to_cubemap_face_orientation():
    cube = renderers.equirect_to_cubemap(_direction_equirect(), 16)
    assert cube.shape == (6, 16, 16, 3)
    # the face centre lies between pixels 7 and 8 at face size 16
    centers = cube[:, 7:9, 7:9].reshape(6, 4, 3).mean(axis=1)
    expected = np.array(
        [
            [1.0, 0.0, 0.0],   # +X
            [-1.0, 0.0, 0.0],  # -X
            [0.0, 0.0, 1.0],   # +Z (zenith)
            [0.0, 0.0, -1.0],  # -Z (nadir)
            [0.0, -1.0, 0.0],  # -Y
            [0.0, 1.0, 0.0],   # +Y
        ]
    )
    assert np.allclose(centers, expected, atol=0.02)
    # face rows run top-down in elevation: top middle of the +X face leans up
    assert cube[0, 2, 8, 2] > 0.3
    assert cube[0, 13, 8, 2] < -0.3
    # horizontal orientation: columns of the +X face advance towards +Y
    assert cube[0, 8, 13, 1] > 0.3
    assert cube[0, 8, 2, 1] < -0.3


def test_equirect_to_cubemap_rotation_about_z():
    turned = renderers.equirect_to_cubemap(_direction_equirect(), 16, rotation_deg=90.0)
    centers = turned[:, 7:9, 7:9].reshape(6, 4, 3).mean(axis=1)
    # +90 deg turns content counter-clockwise about +Z: what was at -Y now
    # faces +X, what was at +X now faces +Y; zenith stays put.
    assert np.allclose(centers[0], [0.0, -1.0, 0.0], atol=0.02)
    assert np.allclose(centers[5], [1.0, 0.0, 0.0], atol=0.02)
    assert np.allclose(centers[2], [0.0, 0.0, 1.0], atol=0.02)


def test_hdri_cubemap_bytes_shape_and_range():
    path = str(renderers.hdri_path("kiara_interior_1k.hdr"))
    data, mean = renderers.hdri_cubemap_bytes(path, 32, 0.0, 0.35)
    assert len(data) == 6 * 32 * 32 * 3
    assert 0.0 < mean < 1.0
    assert renderers.hdri_path("kiara_interior_1k.hdr").is_file()
    with pytest.raises(FileNotFoundError):
        renderers.hdri_path("does_not_exist_1k.hdr")


# -- appearance --------------------------------------------------------------
def test_normalize_appearance():
    assert renderers.normalize_appearance(None) is None
    assert renderers.normalize_appearance(False) is None
    assert renderers.normalize_appearance("default") == renderers.DEFAULT_APPEARANCE
    assert renderers.normalize_appearance(True) == renderers.DEFAULT_APPEARANCE
    assert renderers.normalize_appearance({}) == renderers.DEFAULT_APPEARANCE
    custom = renderers.normalize_appearance(
        {"hdri": "small_workshop_1k.hdr", "strength": 2, "exposure": -0.5}
    )
    assert custom == {
        "hdri": "small_workshop_1k.hdr",
        "strength": 2.0,
        "exposure": -0.5,
        "rotation_deg": 0.0,
    }
    with pytest.raises(ValueError):
        renderers.normalize_appearance("bogus")
    with pytest.raises(TypeError):
        renderers.normalize_appearance(3)
    with pytest.raises(ValueError):
        renderers.normalize_appearance({"strength": 0.0})
    with pytest.raises(ValueError):
        renderers.normalize_appearance({"exposure": float("nan")})


def test_appearance_from_episode():
    effective = {"hdri": "small_workshop_1k.hdr", "strength": 1.0, "exposure": 0.0, "rotation_deg": 12.5}
    ep_meta = {"scene": {"diversity": {"appearance": effective, "adatempo": {}}}}
    assert renderers.appearance_from_episode(ep_meta) == effective
    assert renderers.appearance_from_episode(None) is None
    assert renderers.appearance_from_episode({}) is None
    assert renderers.appearance_from_episode({"scene": {}}) is None
    assert renderers.appearance_from_episode({"scene": {"diversity": {"adatempo": {}}}}) is None


# -- factory / selection -----------------------------------------------------
class _FakeRenderer:
    def __init__(self, model, cameras, height, width, *, appearance="default", **options):
        self.model, self.cameras = model, cameras
        self.height, self.width = int(height), int(width)
        self.appearance, self.options = appearance, options
        self.name = self.__class__.name

    def update_scene(self, data, camera):
        self.last_camera = camera

    def render(self):
        return np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def close(self):
        self.closed = True


def _fake_class(name: str, *, fail: Exception | None = None):
    class Fake(_FakeRenderer):
        pass

    Fake.name = name

    if fail is not None:

        def __init__(self, *args, **kwargs):
            raise fail

        Fake.__init__ = __init__
    return Fake


def test_resolve_and_make_renderer_selection(monkeypatch):
    def available(available_names):
        return lambda name: name in available_names

    monkeypatch.setattr(renderers, "_module_available", available({"mjrf", "blender", "mujoco"}))
    assert renderers.resolve("auto") == "mjrf"
    monkeypatch.setattr(renderers, "_module_available", available({"blender", "mujoco"}))
    assert renderers.resolve("auto") == "blender"
    monkeypatch.setattr(renderers, "_module_available", available({"mujoco"}))
    assert renderers.resolve("auto") == "mujoco"
    monkeypatch.setattr(renderers, "_module_available", available(set()))
    with pytest.raises(renderers.RendererUnavailable):
        renderers.resolve("auto")
    with pytest.raises(renderers.RendererUnavailable):
        renderers.resolve("mjrf")
    with pytest.raises(ValueError):
        renderers.resolve("opengl")

    monkeypatch.setattr(renderers, "_module_available", available({"mjrf", "blender", "mujoco"}))
    monkeypatch.setattr(
        renderers, "_RENDERERS",
        {
            "mjrf": _fake_class("mjrf", fail=RuntimeError("no GL context")),
            "blender": _fake_class("blender"),
            "mujoco": _fake_class("mujoco"),
        },
    )
    chosen = renderers.make_renderer(None, (), 32, 48, renderer="auto", appearance=None)
    assert chosen.name == "blender"
    assert (chosen.height, chosen.width) == (32, 48)
    assert chosen.appearance is None
    # an explicit renderer propagates construction errors
    with pytest.raises(RuntimeError, match="no GL context"):
        renderers.make_renderer(None, (), 32, 48, renderer="mjrf")
    with pytest.raises(ValueError):
        renderers.make_renderer(None, (), 32, 48, renderer="opengl")
    with pytest.raises(TypeError):
        renderers.make_renderer(None, (), 32, 48, renderer=object())


def test_available_reports_known_names(monkeypatch):
    assert renderers.available("nope") is False
    monkeypatch.setattr(renderers, "_module_available", lambda name: name == "mujoco")
    assert renderers.available("mujoco") is True
    assert renderers.available("mjrf") is False


# -- CameraRecorder / replay hooks ------------------------------------------
class _DuckRenderer:
    name = "duck"

    def __init__(self):
        self.calls: list[tuple[str, object]] = []
        self.episodes: list[object] = []
        self.closed = False

    def update_scene(self, data, camera):
        self.calls.append(("update_scene", camera))

    def render(self):
        return np.full((6, 4, 3), len(self.calls), dtype=np.uint8)

    def begin_episode(self, ep_meta):
        self.episodes.append(ep_meta)

    def close(self):
        self.closed = True


def test_camera_recorder_uses_duck_typed_renderer():
    model = _toy_model()
    data = mujoco.MjData(model)
    duck = _DuckRenderer()
    recorder = CameraRecorder(model, ("side_cam",), 6, 4, renderer=duck)
    assert recorder.renderer is duck and recorder.renderer_name == "duck"
    recorder.begin_episode({"seed": 3})
    model_ = model
    recorder(model_, data, 0)
    recorder(model_, data, 1)
    frames = recorder.take()
    assert set(frames) == {"side_cam"}
    assert frames["side_cam"].shape == (2, 6, 4, 3) and frames["side_cam"].dtype == np.uint8
    assert duck.episodes == [{"seed": 3}]
    assert [call[1] for call in duck.calls] == ["side_cam", "side_cam"]
    recorder.close()
    assert duck.closed is True


def test_compose_renders_forwards_begin_episode():
    assert compose_renders(None, None) is None
    calls: list[tuple[str, object]] = []
    episodes: list[object] = []

    def first(model, data, step):
        calls.append(("first", step))

    first.begin_episode = episodes.append

    def second(model, data, step):
        calls.append(("second", step))

    assert compose_renders(first) is first
    combined = compose_renders(first, second)
    model = _toy_model()
    data = mujoco.MjData(model)
    combined.begin_episode({"scene": {}})
    combined(model, data, 0)
    assert episodes == [{"scene": {}}]
    assert calls == [("first", 0), ("second", 0)]


def test_camera_recorder_rejects_bad_inputs():
    model = _toy_model()
    with pytest.raises(ValueError):
        CameraRecorder(model, (), 8, 8, renderer=_DuckRenderer())
    with pytest.raises(ValueError):
        CameraRecorder(model, ("missing_cam",), 8, 8, renderer=_DuckRenderer())
    with pytest.raises(ValueError):
        CameraRecorder(model, ("side_cam",), 8, 8, renderer="opengl")


def test_replay_forwards_episode_meta_to_renderer(tmp_path):
    from collect import collect_dataset
    from replay import replay_file
    from task import ExpertStep, Task

    variant = {
        "hdri": "small_workshop_1k.hdr", "strength": 1.0, "exposure": 0.0, "rotation_deg": 12.5,
    }

    def build():
        spec = mujoco.MjSpec.from_string(TOY_XML)
        return spec.compile(), None, {"model_xml": spec.to_xml()}

    def initialize(model, robot, properties, seed):
        data = mujoco.MjData(model)
        data.qpos[0] = 0.05 + 0.01 * seed
        mujoco.mj_forward(model, data)
        return data, {"seed": seed, "diversity": {"appearance": dict(variant)}}

    def expert(model, data, robot, properties, scene):
        for _ in range(4):
            yield ExpertStep(name="push", ctrl=np.array([0.2]), extra=None)

    def state(model, data, robot):
        return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}

    task = Task(
        name="mini", instruction="mini task", control_dt=0.02,
        build=build, initialize=initialize, expert=expert, state=state,
        cameras=("side_cam",),
    )
    built = task.build()
    path = tmp_path / "mini.hdf5"
    collect_dataset(task, [0], path, build_result=built)
    duck = _DuckRenderer()
    recorder = CameraRecorder(built[0], ("side_cam",), 6, 4, renderer=duck)
    _, report, demo = replay_file(task, built, path, "demo_0", render=recorder)
    frames = recorder.take()["side_cam"]
    recorder.close()
    assert report["accepted"] is True
    assert duck.episodes == [demo["ep_meta"]]
    assert duck.episodes[0]["scene"]["diversity"]["appearance"] == variant
    assert frames.shape == (4, 6, 4, 3) and frames.dtype == np.uint8
    assert duck.closed is True


# -- real backends (skipped when the backend is not installed) ---------------
def _assert_valid_frame(frame: np.ndarray, height: int, width: int) -> None:
    assert frame.shape == (height, width, 3)
    assert frame.dtype == np.uint8
    assert frame.std() > 1.0, "rendered frame is uniform"


def test_mujoco_renderer_wraps_classic_renderer():
    model, data = _toy_state()
    try:
        renderer = renderers.MujocoRenderer(model, ("side_cam",), 48, 64, appearance=None)
    except Exception as exc:  # noqa: BLE001 - no GL backend in this environment
        pytest.skip(f"mujoco.Renderer unavailable: {exc}")
    try:
        renderer.update_scene(data, camera="side_cam")
        frame = renderer.render()
        _assert_valid_frame(frame, 48, 64)
    finally:
        renderer.close()


def test_mjrf_renderer_renders_and_applies_appearance():
    pytest.importorskip("mujoco.mjrf")
    model, data = _toy_state()
    try:
        none_renderer = renderers.MjrfRenderer(model, ("side_cam",), 48, 64, appearance=None)
    except Exception as exc:  # noqa: BLE001 - OpenGL/Filament unavailable
        pytest.skip(f"mjrf unavailable: {exc}")
    try:
        none_renderer.update_scene(data, camera="side_cam")
        plain = none_renderer.render()
    finally:
        none_renderer.close()
    _assert_valid_frame(plain, 48, 64)

    renderer = renderers.MjrfRenderer(model, ("side_cam",), 48, 64, appearance="default")
    try:
        renderer.update_scene(data, camera="side_cam")
        first = renderer.render()
        _assert_valid_frame(first, 48, 64)
        assert not np.array_equal(first, plain)
        # same appearance is cached and re-rendering stays within dither noise
        renderer.update_scene(data, camera="side_cam")
        again = renderer.render()
        assert float(np.abs(again.astype(int) - first.astype(int)).mean()) < 2.0
        renderer.begin_episode(
            {"scene": {"diversity": {"appearance": {
                "hdri": "small_workshop_1k.hdr", "strength": 1.0, "exposure": 0.0, "rotation_deg": 0.0,
            }}}}
        )
        renderer.update_scene(data, camera="side_cam")
        second = renderer.render()
        _assert_valid_frame(second, 48, 64)
        assert not np.array_equal(second, first)
        renderer.update_scene(data, camera=_free_camera())
        free = renderer.render()
        _assert_valid_frame(free, 48, 64)
    finally:
        renderer.close()


def test_blender_renderer_renders_fixed_and_free_cameras():
    pytest.importorskip("bpy")
    model, data = _toy_state()
    renderer = renderers.BlenderRenderer(
        model, ("side_cam",), 32, 40, appearance="default", samples=1, sun_energy=0.0
    )
    try:
        renderer.update_scene(data, camera="side_cam")
        fixed = renderer.render()
        _assert_valid_frame(fixed, 32, 40)
        renderer.update_scene(data, camera=_free_camera())
        free = renderer.render()
        _assert_valid_frame(free, 32, 40)
        assert not np.array_equal(fixed, free)
        renderer.begin_episode(
            {"scene": {"diversity": {"appearance": {
                "hdri": "small_workshop_1k.hdr", "strength": 1.0, "exposure": 0.0, "rotation_deg": 0.0,
            }}}}
        )
        assert renderer._scene.view_settings.exposure == pytest.approx(0.0)
        environment = renderer._world.node_tree.nodes["Environment Texture"]
        assert "small_workshop_1k.hdr" in environment.image.filepath
        assert renderer._scene.render.use_persistent_data is True
        if renderer._scene.cycles.device == "GPU":
            assert renderer._scene.cycles.denoising_use_gpu is True
    finally:
        renderer.close()


# -- Blender mesh builders ----------------------------------------------------
def test_cylinder_is_closed_with_end_caps():
    pytest.importorskip("bpy")
    bpy = renderers._bpy_modules()[0]
    segments = 16
    mesh = renderers._build_cylinder(bpy, 0.5, 0.25, segments)
    # one side quad per segment plus two cap triangles per segment
    assert len(mesh.polygons) == 3 * segments
    edge_faces: dict[tuple[int, int], int] = {}
    for poly in mesh.polygons:
        for key in poly.edge_keys:
            edge_faces[key] = edge_faces.get(key, 0) + 1
    assert edge_faces and all(count == 2 for count in edge_faces.values())
    zs = [v.co.z for v in mesh.vertices]
    assert max(zs) == pytest.approx(0.25) and min(zs) == pytest.approx(-0.25)


def test_mesh_geom_flips_v_for_every_corner(monkeypatch):
    captured: dict[str, np.ndarray] = {}

    def fake_mesh(bpy, name, verts, faces, uvs=None):
        captured["uvs"] = uvs

    monkeypatch.setattr(renderers, "_mesh_from_arrays", fake_mesh)
    model = SimpleNamespace(
        geom_dataid=np.array([0]),
        mesh_vertadr=np.array([0]),
        mesh_vertnum=np.array([3]),
        mesh_vert=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        mesh_faceadr=np.array([0]),
        mesh_facenum=np.array([1]),
        mesh_face=np.array([[0, 1, 2]]),
        mesh_texcoordadr=np.array([0]),
        mesh_texcoordnum=np.array([3]),
        mesh_texcoord=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        mesh_facetexcoord=np.array([[0, 1, 2]]),
    )
    renderers._build_mesh_geom(object(), model, 0, flip_v=True)
    assert np.allclose(captured["uvs"][..., 0], [0.1, 0.3, 0.5])
    assert np.allclose(captured["uvs"][..., 1], [0.8, 0.6, 0.4])
    renderers._build_mesh_geom(object(), model, 0, flip_v=False)
    assert np.allclose(captured["uvs"][..., 1], [0.2, 0.4, 0.6])
