"""Pytest checks for xArm6 + UFACTORY Gripper default scene layout, camera and lights."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mujoco
import numpy as np
import pytest

from xarm_robot import robot_spec
from xarm_scene_defaults import apply_scene_defaults, load_scene_defaults, look_at_xyaxes

VARIANTS = ("single", "dual")
WIDTH, HEIGHT = 640, 480


def _project(model, data, cam_id, point):
    rotation = data.cam_xmat[cam_id].reshape(3, 3)
    local = rotation.T @ (np.asarray(point, dtype=float) - data.cam_xpos[cam_id])
    depth = -local[2]
    assert depth > 0.0
    focal = 0.5 * HEIGHT / np.tan(np.radians(float(model.cam_fovy[cam_id])) / 2.0)
    return WIDTH / 2.0 + focal * local[0] / depth, HEIGHT / 2.0 - focal * local[1] / depth, depth


def _mesh_bounds(model, data, body_id):
    points = []
    for geom_id in range(model.ngeom):
        mesh_id = model.geom_dataid[geom_id]
        if model.geom_bodyid[geom_id] != body_id or mesh_id < 0:
            continue
        start = model.mesh_vertadr[mesh_id]
        count = model.mesh_vertnum[mesh_id]
        vertices = model.mesh_vert[start:start + count]
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        points.append(vertices @ rotation.T + data.geom_xpos[geom_id])
    all_points = np.vstack(points)
    return all_points.min(axis=0), all_points.max(axis=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_layout_matches_asset_bases_and_table(variant):
    layout = load_scene_defaults(variant)
    model = robot_spec(variant).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for base in layout["bases"]:
        body = model.body(base["name"])
        np.testing.assert_allclose(data.xpos[body.id], base["pos"], atol=1e-4)

    table = layout["table"]
    assert table["source"] in ("asset-intake", "model")
    bounds = table["bounds"]
    x0, x1 = bounds["x"]
    y0, y1 = bounds["y"]
    z0, z1 = bounds["z"]
    assert z0 < z1
    assert table["top_z"] == pytest.approx(z1)
    depth = x1 - x0
    for base in layout["bases"]:
        assert x0 < base["pos"][0] < x1
        assert y0 < base["pos"][1] < y1
        # Robot bases stand near the rear edge, never at the table centre.
        assert base["pos"][0] - x0 <= 0.25 * depth

    workspace = layout["workspace"]
    assert x0 <= workspace["x"][0] < workspace["x"][1] <= x1
    assert y0 <= workspace["y"][0] < workspace["y"][1] <= y1
    assert z1 <= workspace["z"][0] < workspace["z"][1]

    if table["source"] == "model":
        low, high = _mesh_bounds(model, data, model.body("base_link").id)
        np.testing.assert_allclose(low, [x0, y0, z0], atol=1e-3)
        np.testing.assert_allclose(high, [x1, y1, z1], atol=1e-3)
    else:
        assert variant == "single"


@pytest.mark.parametrize("variant", VARIANTS)
def test_apply_scene_defaults_adds_only_camera_and_lights(variant):
    layout = load_scene_defaults(variant)
    before = robot_spec(variant).compile()

    spec = robot_spec(variant)
    apply_scene_defaults(spec, variant)
    model = spec.compile()

    # The table contract is declarative only: no table box (or any other geom)
    # may be added or replaced, including the dual model's built-in table and bodies.
    assert model.ngeom == before.ngeom
    assert model.nbody == before.nbody
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table") < 0
    np.testing.assert_array_equal(model.geom_type, before.geom_type)
    np.testing.assert_allclose(model.geom_size, before.geom_size)
    np.testing.assert_allclose(model.geom_pos, before.geom_pos)
    if variant == "dual":
        assert layout["table"]["source"] == "model"

    assert model.ncam == before.ncam + 1
    assert model.nlight == before.nlight + len(layout["lights"])
    camera = layout["camera"]
    cam_id = model.camera(camera["name"]).id
    assert float(model.cam_fovy[cam_id]) == pytest.approx(camera["fovy"])

    for light in layout["lights"]:
        light_id = model.light(light["name"]).id
        assert model.light_type[light_id] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        np.testing.assert_allclose(model.light_diffuse[light_id], light["diffuse"])
    assert sum(model.light_diffuse[model.light(light["name"]).id].max() for light in layout["lights"]) >= 1.0


@pytest.mark.parametrize("variant", VARIANTS)
def test_apply_is_idempotent(variant):
    once = robot_spec(variant)
    apply_scene_defaults(once, variant)
    first = once.compile()

    twice = robot_spec(variant)
    apply_scene_defaults(twice, variant)
    apply_scene_defaults(twice, variant)
    second = twice.compile()

    assert (second.ngeom, second.ncam, second.nlight, second.nbody) == (
        first.ngeom, first.ncam, first.nlight, first.nbody
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_default_camera_looks_at_workspace_and_frames_objects(variant):
    layout = load_scene_defaults(variant)
    spec = robot_spec(variant)
    apply_scene_defaults(spec, variant)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    camera = layout["camera"]
    cam_id = model.camera(camera["name"]).id
    rotation = data.cam_xmat[cam_id].reshape(3, 3)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    expected_forward = np.asarray(camera["lookat"], dtype=float) - np.asarray(camera["pos"], dtype=float)
    expected_forward /= np.linalg.norm(expected_forward)
    np.testing.assert_allclose(-rotation[:, 2], expected_forward, atol=1e-6)

    workspace = layout["workspace"]
    for x in workspace["x"]:
        for y in workspace["y"]:
            for z in workspace["z"]:
                u, v, _ = _project(model, data, cam_id, (x, y, z))
                assert 0.0 <= u <= WIDTH and 0.0 <= v <= HEIGHT

    center_xy = (sum(workspace["x"]) / 2.0, sum(workspace["y"]) / 2.0)
    grasp_z = workspace["z"][0] + 0.05
    u0, v0, _ = _project(model, data, cam_id, (*center_xy, grasp_z))
    u1, v1, _ = _project(model, data, cam_id, (*center_xy, grasp_z + 0.10))
    assert np.hypot(u1 - u0, v1 - v0) >= 22.0  # 10 cm upright object spans >= 4.6% of 480p height


def test_custom_layout_and_look_at_validation():
    layout = copy.deepcopy(load_scene_defaults("single"))
    layout["camera"]["fovy"] = 55.0
    spec = robot_spec("single")
    apply_scene_defaults(spec, layout=layout)
    model = spec.compile()
    assert float(model.cam_fovy[model.camera(layout["camera"]["name"]).id]) == pytest.approx(55.0)

    axes = np.asarray(look_at_xyaxes([0.10, -1.00, 0.80], [0.33, 0.0, 0.08]))
    x_axis, y_axis = axes[:3], axes[3:]
    assert np.linalg.norm(x_axis) == pytest.approx(1.0)
    assert np.linalg.norm(y_axis) == pytest.approx(1.0)
    assert np.dot(x_axis, y_axis) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        look_at_xyaxes([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        load_scene_defaults("triple")

    bad_table = copy.deepcopy(load_scene_defaults("single"))
    bad_table["table"]["source"] = "handmade-box"
    with pytest.raises(ValueError):
        apply_scene_defaults(robot_spec("single"), layout=bad_table)
