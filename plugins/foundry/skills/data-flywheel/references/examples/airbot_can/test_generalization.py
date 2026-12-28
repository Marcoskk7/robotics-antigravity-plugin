"""Tests for generic-asset task hooks (instruction, mass range, judge geometry).

Model-dependent tests use the cached SimReady can MJCF and are skipped when
the cache is missing.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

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
