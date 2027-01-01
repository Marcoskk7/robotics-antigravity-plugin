import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

SIZE = 512
VIEWS = {"default": (120.0, -25.0), "front": (90.0, -28.0), "back": (-90.0, -28.0), "top": (90.0, -89.9)}


def _bounds(model, data, parts):
    meshes = list(parts.values()) if isinstance(parts, dict) else list(parts)
    verts = np.concatenate([np.asarray(m.vertices, float) for m in meshes])
    if model.nbody > 1:
        verts = verts @ data.xmat[1].reshape(3, 3).T + data.xpos[1]
    lo, hi = verts.min(0), verts.max(0)
    if not np.isfinite([lo, hi]).all():
        raise ValueError("Invalid mesh bounds")
    return lo, hi


def render(model, parts, path, multiview=False, *, data=None, bounds=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if multiview:
        # Keep ambient fill for dark surfaces. Never accumulate exposure changes.
        from copy import copy
        model = copy(model)
        model.vis.headlight.diffuse[:] *= .60
        model.light_diffuse[:] *= .57
        model.light_specular[:] *= .35
    data = mujoco.MjData(model) if data is None else data
    mujoco.mj_forward(model, data)
    lo, hi = _bounds(model, data, parts) if bounds is None else bounds
    center = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-3)
    fovy = float(model.vis.global_.fovy)
    distance = 1.1 * radius / math.sin(math.radians(fovy / 2))
    floor = 20 * radius + 1.0
    extent = max(float(model.stat.extent), 1e-6)
    model.vis.map.znear = max(distance - 1.5 * radius, 1e-3 * radius) / extent
    model.vis.map.zfar = (distance + 2 * floor) / extent
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), SIZE)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), SIZE)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = distance
    keys = ("front", "back", "top") if multiview else ("default",)
    out = {}
    with mujoco.Renderer(model, SIZE, SIZE) as renderer:
        for key in keys:
            camera.azimuth, camera.elevation = VIEWS[key]
            renderer.update_scene(data, camera=camera)
            if multiview:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            target = path if key == "default" else path.with_name(f"{path.stem}_{key}{path.suffix or '.png'}")
            Image.fromarray(renderer.render()).save(target)
            out[key] = target
    return out


def render_poses(model, parts, path, fractions, multiview=False):
    """Frame the transformed visual meshes for each normalized joint position."""
    from copy import copy

    hinge, slide = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
    joints = [j for j in range(model.njnt)
              if model.jnt_limited[j] and int(model.jnt_type[j]) in (hinge, slide)]
    if not joints:
        return {}

    poses = [(f"pose_{v:g}_{i}", v) for i, v in enumerate(fractions)]
    for label, value in poses:
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"Pose fraction for {label!r} must be in [0, 1]")

    model = copy(model)
    plane, mesh = int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_MESH)
    geom_type = model.geom_type
    visual = np.flatnonzero((model.geom_group == 1) & (geom_type != plane))
    if not len(visual):
        visual = np.flatnonzero((model.geom_group != 3) & (geom_type != plane)
                                & (model.geom_bodyid != 0) & (model.geom_rgba[:, 3] > 0))
    if not len(visual):
        raise ValueError("No visual geoms to frame")

    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    local = []
    for geom in visual:
        if geom_type[geom] == mesh:
            mesh_id = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh_id]
            local.append(np.asarray(model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]], float))
        else:
            local.append(model.geom_aabb[geom, :3] + corners * model.geom_aabb[geom, 3:])

    def points(data):
        pts = np.concatenate([verts @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                              for geom, verts in zip(visual, local)])
        if not np.isfinite(pts).all():
            raise ValueError("Invalid posed geom bounds")
        return pts

    free = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    path = Path(path)
    out = {}
    for label, value in poses:
        data = mujoco.MjData(model)
        for joint in joints:
            low, high = model.jnt_range[joint]
            data.qpos[model.jnt_qposadr[joint]] = low + value * (high - low)
        mujoco.mj_forward(model, data)
        pts = points(data)
        if len(free) == 1 and pts[:, 2].min() < 0:
            data.qpos[model.jnt_qposadr[free[0]] + 2] -= pts[:, 2].min()
            mujoco.mj_forward(model, data)
            pts = points(data)
        target = path.with_name(f"{path.stem}_{label}.png")
        out[label] = render(model, parts, target, multiview, data=data, bounds=(pts.min(0), pts.max(0)))
    return out
