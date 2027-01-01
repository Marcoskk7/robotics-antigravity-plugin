#!/usr/bin/env python3
"""Headless clay preview renderer for benchmark_categories (MUJOCO_GL=osmesa).

Each call compiles a temporary MJCF because mesh sets differ between calls.
"""
import os
import tempfile
from pathlib import Path

if os.environ.get("MUJOCO_GL") in ("osmesa", "egl"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

W, H, FOVY = 420, 360, 35.0
BG = np.array([138, 150, 168], np.uint8)
VIEW = np.array([1.0, -1.0, 0.75]) / np.linalg.norm([1.0, -1.0, 0.75])


def _vec(values):
    return " ".join(f"{float(v):.6g}" for v in values)


def _camera(verts):
    fwd = -VIEW
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    x, y, z = verts @ right, verts @ up, verts @ VIEW
    center = right * (x.max() + x.min()) / 2 + up * (y.max() + y.min()) / 2
    tan_y = np.tan(np.radians(FOVY) / 2)
    tan_x = tan_y * W / H
    fit = max((x.max() - x.min()) / 2 / tan_x, (y.max() - y.min()) / 2 / tan_y, 1e-3)
    dist = 1.12 * fit + z.max()
    return center + VIEW * dist, right, up


def render(meshes: dict[str, trimesh.Trimesh], target: Path) -> None:
    meshes = [m for m in meshes.values() if len(m.vertices) and len(m.faces)]
    if not meshes:
        raise ValueError("nothing to render")
    verts = np.vstack([np.asarray(m.vertices, float) for m in meshes])
    low, high = verts.min(0), verts.max(0)
    mid, scale = (low + high) / 2, 1.0 / max(float((high - low).max()), 1e-9)
    pos, right, up = _camera((verts - mid) * scale)
    with tempfile.TemporaryDirectory() as tmp:
        assets, geoms = [], []
        for i, mesh in enumerate(meshes):
            path = Path(tmp) / f"m{i}.stl"
            scaled = (np.asarray(mesh.vertices, float) - mid) * scale
            trimesh.Trimesh(scaled, np.asarray(mesh.faces, int), process=False).export(path, file_type="stl")
            assets.append(f'<mesh name="m{i}" file="{path}" inertia="shell"/>')
            geoms.append(f'<geom type="mesh" mesh="m{i}" material="clay" contype="0" conaffinity="0"/>')
        xml = f"""<mujoco model="clay_preview">
  <statistic extent="2" center="0 0 0"/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <headlight ambient=".28 .28 .28" diffuse=".22 .22 .22" specular="0 0 0"/>
    <quality shadowsize="0"/>
  </visual>
  <asset>
    <material name="clay" rgba=".76 .72 .68 1" specular=".04" shininess=".05" reflectance="0"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <light directional="true" castshadow="false" dir="-.55 .35 -.75" diffuse=".55 .54 .52" specular=".03 .03 .03"/>
    <light directional="true" castshadow="false" dir=".75 .6 -.25" diffuse=".2 .21 .23" specular="0 0 0"/>
    <camera name="view" pos="{_vec(pos)}" xyaxes="{_vec(right)} {_vec(up)}" fovy="{FOVY}"/>
    {''.join(geoms)}
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=H, width=W)
    try:
        renderer.update_scene(data, camera="view")
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="view")
        background = renderer.render()[..., 0] < 0
    finally:
        renderer.close()
    rgb[background] = BG
    Image.fromarray(rgb, "RGB").save(Path(target), "JPEG", quality=92)
