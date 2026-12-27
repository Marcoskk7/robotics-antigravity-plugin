"""Tests for generic-asset task hooks and the adaptive GraspGenX sampler.

Model-dependent tests use the cached SimReady can MJCF and are skipped when
the cache is missing; the GraspGenX service is always replaced by a fake.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[3]
for _relative in (
    "asset-intake/scripts",
    "airbot-play-g2/scripts",
    "data-flywheel/scripts",
    "diversity/scripts",
):
    _path = str(SKILLS / _relative)
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.append(str(HERE))

import graspgenx  # noqa: E402
import graspgenx_task  # noqa: E402
from closed_loop_common import CAN_MJCF_CACHE_NAME, load_can_task_module  # noqa: E402
from simready_assets import cache_root  # noqa: E402


def _cached_asset_dir() -> Path | None:
    path = cache_root() / "simready" / CAN_MJCF_CACHE_NAME
    ready = (
        (path / "properties.json").is_file()
        and ((path / "can.xml").is_file() or (path / "model.xml").is_file())
        and (path / "meshes" / "can_visual.obj").is_file()
    )
    return path if ready else None


def _reachable_status(timeout_ms: int = 1500) -> graspgenx.Status:
    return graspgenx.Status(True, True, "127.0.0.1", 5566, "reachable (test)")


def _baseline_tcp_pose(asset_dir: Path) -> np.ndarray:
    properties = json.loads((asset_dir / "properties.json").read_text())
    task = load_can_task_module().make_task(asset_dir)
    model, robot, props = task.build()
    _, scene = task.initialize(model, robot, props, 0)
    can_xy = np.asarray(scene["can_xy_m"], dtype=np.float64)
    grasp_z = float(scene["table_z_m"]) + float(properties["bbox_size_m"][2]) * 0.65
    pose = np.eye(4)
    pose[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    pose[:3, 3] = [can_xy[0], can_xy[1], grasp_z]
    return pose


def test_make_task_defaults_unchanged():
    module = load_can_task_module()
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    task = module.make_task(asset_dir)
    assert task.name == "airbot-can"
    assert task.instruction == module.INSTRUCTION
    assert set(task.asset_revisions) == {"airbot_play_g2", "simready_can"}


def test_make_task_generic_parameters():
    module = load_can_task_module()
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    properties = json.loads((asset_dir / "properties.json").read_text())
    bbox = properties["bbox_size_m"]
    task = module.make_task(
        asset_dir,
        name="airbot-generic",
        mass_range=None,
        instruction="pick up the object and place it upright on the green target",
        judge_radius_m=0.5 * max(bbox[0], bbox[1]),
        judge_height_m=bbox[2],
    )
    assert task.name == "airbot-generic"
    assert task.instruction == "pick up the object and place it upright on the green target"
    model, robot, build_properties = task.build()
    assert model.body("asset/can").name == "asset/can"
    assert model.geom("asset/can_collision").name == "asset/can_collision"
    assert model.joint("asset/can_free").name == "asset/can_free"
    data, scene = task.initialize(model, robot, build_properties, 0)
    adr = model.jnt_qposadr[model.joint("asset/can_free").id]
    expected_z = module.TABLE_Z + bbox[2] / 2 + 0.001
    assert data.qpos[adr + 2] == pytest.approx(expected_z)
    assert set(scene) >= {"can_xy_m", "can_yaw_rad", "target_xy_m", "target_radius_m", "table_z_m"}


def test_make_scorer_passes_geometry_to_frozen_judge(tmp_path):
    module = load_can_task_module()
    judge_dir = tmp_path / "judge"
    judge_dir.mkdir()
    (judge_dir / "judge.py").write_text(
        "class V:\n"
        "    def __init__(self, scene):\n"
        "        self.success = True\n"
        "        self.conditions = {'ok': True}\n"
        "        self.values = {'radius': scene['can_radius_m'], 'height': scene['can_height_m']}\n"
        "\n"
        "def judge(arrays, scene):\n"
        "    return V(scene)\n"
    )
    digest = hashlib.sha256((judge_dir / "judge.py").read_bytes()).hexdigest()
    (judge_dir / "FROZEN.sha256").write_text(f"{digest}  judge.py\n")

    names = ["table", "target_zone", "asset/can_collision", "asset/can_visual", "robot"]
    scene = {"target_xy_m": [0.0, 0.0], "table_z_m": 0.0}

    default_score, _ = module.make_scorer(judge_dir)
    verdict = default_score({}, names, scene)
    assert verdict["values"] == pytest.approx({"radius": 0.02995, "height": 0.122})

    custom_score, _ = module.make_scorer(
        judge_dir, judge_radius_m=0.06, judge_height_m=0.20
    )
    verdict = custom_score({}, names, scene)
    assert verdict["values"] == pytest.approx({"radius": 0.06, "height": 0.20})

    for bad in ({"judge_radius_m": 0.0}, {"judge_height_m": float("nan")}, {"judge_radius_m": True}):
        with pytest.raises(ValueError):
            module.make_scorer(judge_dir, **bad)


def test_make_task_rejects_invalid_judge_dimensions(tmp_path):
    module = load_can_task_module()
    (tmp_path / "properties.json").write_text(json.dumps({"revision": "r"}))
    with pytest.raises(ValueError):
        module.make_task(tmp_path, judge_radius_m=-0.1)
    with pytest.raises(ValueError):
        module.make_task(tmp_path, judge_height_m=float("inf"))


def test_adaptive_base_config_scales_with_bbox():
    defaults = dict(graspgenx_task.DEFAULT_CONFIG)
    small = graspgenx_task.adaptive_base_config(
        Path("/nonexistent"),
        {"bbox_size_m": [0.0599, 0.0599, 0.1216]},
    )
    assert small == defaults
    large = graspgenx_task.adaptive_base_config(
        Path("/nonexistent"),
        {"bbox_size_m": [0.10, 0.16, 0.20]},
    )
    assert large["max_radial_m"] == pytest.approx(0.08)
    assert large["max_abs_zrel_m"] == pytest.approx(0.10)
    for key in set(defaults) - {"max_radial_m", "max_abs_zrel_m"}:
        assert large[key] == defaults[key]


def test_adaptive_ladder_relaxes_in_three_steps():
    ladder = graspgenx_task.adaptive_config_ladder(
        Path("/nonexistent"), {"bbox_size_m": [0.06, 0.06, 0.12]}
    )
    assert len(ladder) == 3
    base, relaxed, widest = ladder
    assert base["min_pitch_deg"] == 80.0 and base["min_toward"] == 0.3
    assert relaxed["min_pitch_deg"] == 70.0
    assert relaxed["min_toward"] == pytest.approx(0.2)
    assert relaxed["max_radial_m"] == pytest.approx(base["max_radial_m"] * 1.3)
    assert relaxed["max_abs_zrel_m"] == pytest.approx(base["max_abs_zrel_m"] * 1.3)
    assert relaxed["min_confidence"] == 0.7
    assert widest["min_confidence"] == 0.6
    assert widest["max_radial_m"] == pytest.approx(relaxed["max_radial_m"])


def test_adaptive_base_config_reads_properties_json(tmp_path):
    with pytest.raises(FileNotFoundError):
        graspgenx_task.adaptive_base_config(tmp_path)
    (tmp_path / "properties.json").write_text(
        json.dumps({"bbox_size_m": [0.10, 0.10, 0.16]})
    )
    cfg = graspgenx_task.adaptive_base_config(tmp_path)
    assert cfg["max_radial_m"] == pytest.approx(0.05)
    assert cfg["max_abs_zrel_m"] == pytest.approx(0.08)
    with pytest.raises(ValueError):
        graspgenx_task.adaptive_base_config(tmp_path, {"bbox_size_m": [0.1, -1, 0.2]})


def test_adaptive_sampler_first_rung_records_config(monkeypatch):
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    module = load_can_task_module()
    task = module.make_task(asset_dir)
    model, robot, properties = task.build()
    data, scene = task.initialize(model, robot, properties, 0)
    pose = _baseline_tcp_pose(asset_dir)
    calls = []

    def fake_infer(point_cloud, gripper_name="airbot_g2", **kwargs):
        calls.append(kwargs)
        return np.stack([pose]), np.array([0.9])

    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(graspgenx, "infer_tcp_grasp_poses", fake_infer)
    sampler = graspgenx_task.make_adaptive_sampler(asset_dir)
    variant = sampler(model, data, robot, properties, scene, 0, 0, dict(graspgenx_task.DEFAULT_CONFIG))
    assert len(calls) == 1
    assert variant["adaptive_step"] == 0
    assert variant["infer_calls"] == 1
    assert variant["adaptive_config"]["max_radial_m"] == pytest.approx(0.03)
    assert variant["adaptive_config"]["max_abs_zrel_m"] == pytest.approx(0.065)
    assert json.loads(json.dumps(variant)) == variant


def test_adaptive_sampler_falls_back_to_lower_confidence(monkeypatch):
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    module = load_can_task_module()
    task = module.make_task(asset_dir)
    model, robot, properties = task.build()
    data, scene = task.initialize(model, robot, properties, 0)
    pose = _baseline_tcp_pose(asset_dir)
    calls = []

    def fake_infer(point_cloud, gripper_name="airbot_g2", **kwargs):
        calls.append(kwargs)
        return np.stack([pose]), np.array([0.65])

    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(graspgenx, "infer_tcp_grasp_poses", fake_infer)
    sampler = graspgenx_task.make_adaptive_sampler(asset_dir)
    variant = sampler(model, data, robot, properties, scene, 0, 0, None)
    assert len(calls) == 3
    assert variant["adaptive_step"] == 2
    assert variant["infer_calls"] == 3
    assert variant["adaptive_config"]["min_confidence"] == pytest.approx(0.6)
    assert variant["confidence"] == pytest.approx(0.65)


def test_adaptive_sampler_raises_after_ladder_exhausted(monkeypatch):
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    module = load_can_task_module()
    task = module.make_task(asset_dir)
    model, robot, properties = task.build()
    data, scene = task.initialize(model, robot, properties, 0)
    calls = []

    def fake_infer(point_cloud, gripper_name="airbot_g2", **kwargs):
        calls.append(kwargs)
        return np.empty((0, 4, 4)), np.empty((0,))

    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(graspgenx, "infer_tcp_grasp_poses", fake_infer)
    sampler = graspgenx_task.make_adaptive_sampler(asset_dir)
    with pytest.raises(RuntimeError, match="adaptive GraspGenX sampler failed"):
        sampler(model, data, robot, properties, scene, 0, 0, None)
    assert len(calls) == 3


def test_adaptive_sampler_stops_immediately_when_service_unavailable(monkeypatch):
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    module = load_can_task_module()
    task = module.make_task(asset_dir)
    model, robot, properties = task.build()
    data, scene = task.initialize(model, robot, properties, 0)

    def fail_status(timeout_ms=1500):
        return graspgenx.Status(True, False, "127.0.0.1", 5566, "unreachable (test)")

    monkeypatch.setattr(graspgenx, "status", fail_status)
    sampler = graspgenx_task.make_adaptive_sampler(asset_dir)
    with pytest.raises(RuntimeError, match="unavailable"):
        sampler(model, data, robot, properties, scene, 0, 0, None)


def test_adaptive_sampler_requires_mesh(tmp_path):
    with pytest.raises(FileNotFoundError):
        graspgenx_task.make_adaptive_sampler(tmp_path)
