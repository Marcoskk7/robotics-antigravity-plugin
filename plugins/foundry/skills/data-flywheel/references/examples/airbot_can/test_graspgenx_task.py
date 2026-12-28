"""Offline tests for the airbot_can GraspGenX sampler and expert integration.

No real GraspGenX service is used: ``infer_tcp_grasp_poses`` and ``status`` are
monkeypatched.  Model-dependent tests use the cached SimReady can MJCF and are
skipped when the cache is missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[3]
# Keep the foundry pipeline modules first (as closed_loop_common does), then HERE.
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

import adatempo  # noqa: E402
import diversity  # noqa: E402
import graspgenx  # noqa: E402  (diversity/scripts/graspgenx.py)
import graspgenx_task  # noqa: E402
import mimicgen  # noqa: E402
from closed_loop_common import CAN_MJCF_CACHE_NAME, load_can_task_module  # noqa: E402
from simready_assets import cache_root  # noqa: E402

def _reachable_status(timeout_ms: int = 1500) -> graspgenx.Status:
    return graspgenx.Status(True, True, "127.0.0.1", 5566, "reachable (test)")


def _unreachable_status(timeout_ms: int = 1500) -> graspgenx.Status:
    return graspgenx.Status(True, False, "127.0.0.1", 5566, "unreachable (test)")


def _cached_asset_dir() -> Path | None:
    path = cache_root() / "simready" / CAN_MJCF_CACHE_NAME
    ready = (
        (path / "properties.json").is_file()
        and ((path / "can.xml").is_file() or (path / "model.xml").is_file())
        and (path / "meshes" / "can_visual.obj").is_file()
    )
    return path if ready else None


@pytest.fixture(scope="module")
def can_fixture():
    asset_dir = _cached_asset_dir()
    if asset_dir is None:
        pytest.skip("cached can asset not available")
    module = load_can_task_module()
    task = module.make_task(asset_dir)
    build_result = task.build()
    model, robot, properties = build_result
    data, scene = task.initialize(model, robot, properties, 0)
    return SimpleNamespace(
        asset_dir=asset_dir,
        module=module,
        task=task,
        build_result=build_result,
        model=model,
        robot=robot,
        properties=properties,
        data=data,
        scene=scene,
    )


def _baseline_tcp_pose(fixture) -> np.ndarray:
    """TCP pose of the nominal top-down grasp (probe-verified executable)."""
    can_xy = np.asarray(fixture.scene["can_xy_m"], dtype=np.float64)
    grasp_z = float(fixture.scene["table_z_m"]) + (
        float(fixture.properties["bbox_size_m"][2]) * 0.65
    )
    pose = np.eye(4)
    pose[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    pose[:3, 3] = [can_xy[0], can_xy[1], grasp_z]
    return pose


def _side_pose() -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pose[:3, 3] = [0.5, 0.5, 0.2]
    return pose


def test_default_config_matches_spec():
    assert graspgenx_task.DEFAULT_CONFIG == {
        "gripper_name": "airbot_g2",
        "num_grasps": 1000,
        "min_confidence": 0.7,
        "pregrasp_offset_m": 0.10,
        "min_clearance_m": 0.0,
        "ik_residual_max": 1e-3,
        "point_count": 3000,
        "min_seated": 0,
    }


def test_normalise_config_merges_and_validates():
    merged = graspgenx_task._normalise_config({"min_seated": 16, "num_grasps": 500})
    assert merged["min_seated"] == 16
    assert merged["num_grasps"] == 500 and isinstance(merged["num_grasps"], int)
    assert merged["gripper_name"] == "airbot_g2"
    assert graspgenx_task._normalise_config(None) == graspgenx_task.DEFAULT_CONFIG
    with pytest.raises(ValueError):
        graspgenx_task._normalise_config({"bogus": 1})
    for bad in (
        {"num_grasps": 0},
        {"num_grasps": True},
        {"point_count": -1},
        {"min_confidence": float("nan")},
        {"min_clearance_m": "0.1"},
        {"pregrasp_offset_m": -0.1},
        {"ik_residual_max": 0.0},
        {"gripper_name": ""},
        {"min_seated": -1},
        {"min_seated": 1.5},
        {"min_pitch_deg": 80.0},  # removed: seating replaces pose thresholds
    ):
        with pytest.raises(ValueError):
            graspgenx_task._normalise_config(bad)
    with pytest.raises(TypeError):
        graspgenx_task._normalise_config([])


def test_load_obj_triangulates_and_rejects_bad_files(tmp_path):
    obj = tmp_path / "quad.obj"
    obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\n"
    )
    verts, faces = graspgenx_task.load_obj(obj)
    assert verts.shape == (4, 3)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3]]

    negative = tmp_path / "neg.obj"
    negative.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -1 -2 -3\n")
    with pytest.raises(ValueError):
        graspgenx_task.load_obj(negative)

    empty = tmp_path / "empty.obj"
    empty.write_text("v 0 0 0\n")
    with pytest.raises(ValueError):
        graspgenx_task.load_obj(empty)


def test_sampler_returns_json_variant_with_expected_fields(can_fixture, monkeypatch):
    pose = _baseline_tcp_pose(can_fixture)
    side = _side_pose()
    poses = np.stack([side, pose, pose])
    confidences = np.array([0.95, 0.9, 0.65])
    calls = []

    def fake_infer(
        point_cloud,
        gripper_name="airbot_g2",
        *,
        num=1000,
        top_k=None,
        tcp_offset_m=0.145,
        timeout_ms=60000,
    ):
        calls.append(
            {
                "pc": np.asarray(point_cloud).copy(),
                "gripper_name": gripper_name,
                "num": num,
                "tcp_offset_m": tcp_offset_m,
            }
        )
        return poses.copy(), confidences.copy()

    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(graspgenx, "infer_tcp_grasp_poses", fake_infer)
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)

    variant = sampler(
        can_fixture.model,
        can_fixture.data,
        can_fixture.robot,
        can_fixture.properties,
        can_fixture.scene,
        0,
        0,
        {},
    )

    assert calls[0]["gripper_name"] == "airbot_g2"
    assert calls[0]["num"] == 1000
    assert calls[0]["tcp_offset_m"] == pytest.approx(0.145)
    cloud = calls[0]["pc"]
    assert cloud.shape == (3000, 3)
    can_xy = np.asarray(can_fixture.scene["can_xy_m"])
    centre = 0.5 * (cloud.min(axis=0) + cloud.max(axis=0))
    assert np.allclose(centre[:2], can_xy, atol=2e-3)
    assert centre[2] == pytest.approx(
        can_fixture.scene["table_z_m"]
        + float(can_fixture.properties["bbox_size_m"][2]) / 2.0
        + 0.001,
        abs=2e-3,
    )

    assert variant["kind"] == "graspgenx"
    # Seating keeps R bit-exact and only advances along the approach axis.
    seated = np.asarray(variant["tcp_pose"])
    assert np.array_equal(seated[:3, :3], pose[:3, :3])
    assert np.allclose(variant["raw_tcp_pose"], pose)
    advance = pose[:3, 3] - seated[:3, 3]  # approach = world -Z
    assert np.allclose(advance[:2], 0.0, atol=1e-12)
    assert advance[2] == pytest.approx(variant["seating"]["delta_m"])
    assert variant["seating"]["mode"] == "seated"
    assert 0.0 < variant["seating"]["delta_m"] <= 0.030 + 1e-9
    assert variant["seating"]["pad_z_m"] <= 0.005
    assert np.allclose(variant["approach"], [0.0, 0.0, -1.0])
    assert variant["confidence"] == pytest.approx(0.9)
    assert variant["pitch_deg"] == pytest.approx(90.0)
    assert variant["pregrasp_offset_m"] == pytest.approx(0.10)
    assert variant["n_candidates"] == 3
    assert variant["n_above_confidence"] == 2
    assert variant["n_seated"] == 1
    assert variant["n_topup"] == 0
    assert variant["n_validated"] == 1
    assert variant["candidate_index"] == 1
    assert variant["candidate_rank"] == 0
    assert "n_pose_filtered" not in variant
    validation = variant["validation"]
    assert validation["ik_max_residual"] <= 1e-3
    assert validation["place_ik_max_residual"] <= 1e-3
    assert validation["min_gripper_table_m"] >= 0.0
    assert validation["min_gripper_can_m"] >= 0.0
    assert validation["place_min_gripper_table_m"] >= 0.0
    assert variant["can_pose"]["yaw_rad"] == pytest.approx(can_fixture.scene["can_yaw_rad"])
    assert variant["point_cloud"] == {"n_points": 3000, "mesh": "meshes/can_visual.obj"}
    assert json.loads(json.dumps(variant)) == variant

    # Same fake candidates + same (seed, attempt) give the same choice.
    repeat = sampler(
        can_fixture.model,
        can_fixture.data,
        can_fixture.robot,
        can_fixture.properties,
        can_fixture.scene,
        0,
        0,
        {},
    )
    assert repeat["tcp_pose"] == variant["tcp_pose"]
    assert repeat["candidate_index"] == variant["candidate_index"]


def test_sampler_early_stops_after_enough_validated(can_fixture, monkeypatch):
    pose = _baseline_tcp_pose(can_fixture)
    count = graspgenx_task.TARGET_VALIDATED + 8
    poses = np.stack([pose] * count)
    confidences = np.full(count, 0.9)
    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(
        graspgenx,
        "infer_tcp_grasp_poses",
        lambda *args, **kwargs: (poses.copy(), confidences.copy()),
    )
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)
    variant = sampler(
        can_fixture.model,
        can_fixture.data,
        can_fixture.robot,
        can_fixture.properties,
        can_fixture.scene,
        7,
        2,
        {},
    )
    assert variant["n_above_confidence"] == count
    assert variant["n_checked"] == graspgenx_task.TARGET_VALIDATED
    assert variant["n_validated"] == graspgenx_task.TARGET_VALIDATED
    assert variant["pool_size"] == graspgenx_task.TARGET_VALIDATED


def test_sampler_raises_when_service_unavailable(can_fixture, monkeypatch):
    def fail_infer(*args, **kwargs):
        raise AssertionError("infer must not be called when unreachable")

    monkeypatch.setattr(graspgenx, "status", _unreachable_status)
    monkeypatch.setattr(graspgenx, "infer_tcp_grasp_poses", fail_infer)
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)
    with pytest.raises(RuntimeError, match="unavailable"):
        sampler(
            can_fixture.model,
            can_fixture.data,
            can_fixture.robot,
            can_fixture.properties,
            can_fixture.scene,
            0,
            0,
            {},
        )


def test_sampler_raises_on_empty_low_confidence_or_unseatable(can_fixture, monkeypatch):
    pose = _baseline_tcp_pose(can_fixture)
    side = _side_pose()
    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)

    def run(poses, confidences):
        monkeypatch.setattr(
            graspgenx,
            "infer_tcp_grasp_poses",
            lambda *args, **kwargs: (poses, confidences),
        )
        return sampler(
            can_fixture.model,
            can_fixture.data,
            can_fixture.robot,
            can_fixture.properties,
            can_fixture.scene,
            0,
            0,
            {},
        )

    with pytest.raises(RuntimeError, match="no grasp candidates"):
        run(np.empty((0, 4, 4)), np.empty((0,)))
    with pytest.raises(RuntimeError, match="confidence filter"):
        run(np.stack([pose]), np.array([0.5]))
    # Unreachable side pose: rejected by seating (no pose threshold involved).
    with pytest.raises(RuntimeError, match="seating/IK/clearance"):
        run(np.stack([side]), np.array([0.95]))


def test_sampler_raises_when_nothing_passes_validation(can_fixture, monkeypatch):
    pose = _baseline_tcp_pose(can_fixture)
    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(
        graspgenx,
        "infer_tcp_grasp_poses",
        lambda *args, **kwargs: (np.stack([pose]), np.array([0.9])),
    )
    monkeypatch.setattr(
        graspgenx_task,
        "_validate_candidate",
        lambda *args, **kwargs: (None, "ik_grasp"),
    )
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)
    with pytest.raises(RuntimeError, match="seating/IK/clearance validation"):
        sampler(
            can_fixture.model,
            can_fixture.data,
            can_fixture.robot,
            can_fixture.properties,
            can_fixture.scene,
            0,
            0,
            {},
        )


def test_make_sampler_requires_mesh(tmp_path):
    with pytest.raises(FileNotFoundError):
        graspgenx_task.make_sampler(tmp_path)


class _RecordingRobot:
    tcp = 0
    q = np.array([0, 1, 2])
    arm_ctrl = np.array([0, 1, 2])
    grip_ctrl = 3
    rotation = np.diag([-1.0, 1.0, -1.0])
    open_ctrl = 0.04
    close_ctrl = -0.01

    def __init__(self):
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def ik(self, target, rotation, previous_q):
        self.calls.append((np.asarray(target, dtype=float).copy(), np.asarray(rotation, dtype=float).copy()))
        return np.zeros(3), 0.0


class _FakeData:
    def __init__(self, initial_tcp=(0.30, 0.0, 0.18)):
        self.site_xpos = np.array([initial_tcp], dtype=float)
        self.qpos = np.zeros(3)


@pytest.fixture
def expert_fixture(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("airbot_expert")
    (tmp / "properties.json").write_text(json.dumps({"revision": "test"}))
    module = load_can_task_module()
    task = module.make_task(tmp)
    robot = _RecordingRobot()
    data = _FakeData()
    model = SimpleNamespace(nu=4)
    properties = {"bbox_size_m": [0.06, 0.06, 0.122]}
    scene = {"can_xy_m": [0.29, 0.07], "target_xy_m": [0.30, -0.10], "table_z_m": 0.0}
    return module, task, model, data, robot, properties, scene


def _graspgenx_variant(anchor: np.ndarray, angle: float = 0.5) -> dict:
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag(
        [-1.0, 1.0, -1.0]
    )
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = anchor
    return {
        "kind": "graspgenx",
        "tcp_pose": pose.tolist(),
        "approach": pose[:3, 2].tolist(),
        "confidence": 0.9,
        "pitch_deg": 90.0,
        "pregrasp_offset_m": 0.10,
    }


def test_expert_graspgenx_schedule_and_orientation(expert_fixture):
    module, task, model, data, robot, properties, scene = expert_fixture
    anchor = np.array([0.29, 0.07, 0.079])
    variant = _graspgenx_variant(anchor)
    grasp_rotation = np.asarray(variant["tcp_pose"])[:3, :3]
    diverse_scene = {**scene, diversity.DIVERSITY_KEY: {"graspgenx": variant}}
    steps = list(task.expert(model, data, robot, properties, diverse_scene))

    initial_tcp = data.site_xpos[robot.tcp].copy()
    nominal = module.plan(
        initial_tcp,
        scene["can_xy_m"],
        scene["target_xy_m"],
        properties["bbox_size_m"][2],
        scene["table_z_m"],
        robot.open_ctrl,
        robot.close_ctrl,
    )
    expected_schedule = module.graspgenx_schedule(
        nominal, variant, scene["can_xy_m"], scene["target_xy_m"]
    )
    expected_steps = list(module.commands(expected_schedule))
    assert len(steps) == 740 == len(expected_steps)

    phase_runs = []
    for step in steps:
        if not phase_runs or phase_runs[-1] != step.name:
            phase_runs.append(step.name)
    assert phase_runs == [
        "approach", "descend", "close", "lift", "transfer",
        "lower", "release", "retreat", "settle",
    ]

    approach_index = 0
    for step, (_, name, target, _grip), (call_target, call_rot) in zip(
        steps, expected_steps, robot.calls
    ):
        assert step.name == name
        assert np.allclose(step.extra["tcp_target_m"], target)
        assert np.allclose(call_target, target)
        assert step.extra["ik_residual"] == 0.0
        if name == "approach":
            blend = module.smooth((approach_index + 1) / 100)
            approach_index += 1
            assert np.allclose(
                call_rot,
                graspgenx.slerp_rotation(robot.rotation, grasp_rotation, blend),
            )
        else:
            assert np.allclose(call_rot, grasp_rotation)

    # Endpoints: pregrasp, grasp, vertical lift, place eccentricity, retreat.
    grasp = anchor
    pregrasp = anchor - 0.10 * np.array([0.0, 0.0, -1.0])
    lift = anchor + np.array([0.0, 0.0, 0.10])
    place = np.array([0.30, -0.10, 0.079 + 0.002])
    transfer = place + np.array([0.0, 0.0, 0.10])
    targets = [step.extra["tcp_target_m"] for step in steps]
    assert np.allclose(targets[99], pregrasp)  # approach end
    assert np.allclose(targets[189], grasp)  # descend end
    assert np.allclose(targets[249], grasp)  # close end
    assert np.allclose(targets[339], lift)  # lift end
    assert np.allclose(targets[459], transfer)  # transfer end
    assert np.allclose(targets[549], place)  # lower end
    assert np.allclose(targets[599], place)  # release end
    assert np.allclose(targets[689], transfer)  # retreat end
    assert np.allclose(targets[739], transfer)  # settle end
    # The last approach step has reached the sampled orientation exactly.
    assert np.allclose(robot.calls[99][1], grasp_rotation)


def test_expert_graspgenx_with_mimicgen_and_adatempo_order(expert_fixture):
    module, task, model, data, robot, properties, scene = expert_fixture
    anchor = np.array([0.29, 0.07, 0.079])
    variant = _graspgenx_variant(anchor, angle=-0.7)
    grasp_rotation = np.asarray(variant["tcp_pose"])[:3, :3]
    motion_config = {
        "pregrasp_height_m": [0.06, 0.18],
        "approach_offset_xy_m": {"radius": [0.0, 0.03]},
        "lift_height_m": [0.06, 0.18],
        "transfer_height_m": [0.06, 0.18],
        "transfer_detour_xy_m": {"radius": [0.02, 0.08]},
        "waypoint_noise_sigma_m": 0.002,
        "noise_clip_m": 0.006,
    }
    tempo_config = {
        "phase_steps": {
            "approach": 100, "descend": 90, "close": 60, "lift": 90,
            "transfer": 120, "lower": 90, "release": 50, "retreat": 90, "settle": 50,
        },
        "free_phases": ["approach", "lift", "transfer", "retreat", "settle"],
        "contact_phases": ["descend", "close", "lower", "release"],
        "free_multiplier_range": [0.70, 1.40],
        "contact_multiplier_range": [0.85, 1.15],
        "min_steps": 20,
        "dwell": {"after": "close", "name": "grasp_hold", "max_steps": 25},
    }
    motion = mimicgen.sample(5, 0, motion_config)
    tempo = adatempo.sample(5, 0, tempo_config)
    diverse_scene = {
        **scene,
        diversity.DIVERSITY_KEY: {
            "graspgenx": variant,
            "mimicgen": motion,
            "adatempo": tempo,
        },
    }
    steps = list(task.expert(model, data, robot, properties, diverse_scene))

    initial_tcp = data.site_xpos[robot.tcp].copy()
    nominal = module.plan(
        initial_tcp,
        scene["can_xy_m"],
        scene["target_xy_m"],
        properties["bbox_size_m"][2],
        scene["table_z_m"],
        robot.open_ctrl,
        robot.close_ctrl,
    )
    composed = adatempo.retime(
        mimicgen.transform(
            module.graspgenx_schedule(nominal, variant, scene["can_xy_m"], scene["target_xy_m"]),
            motion,
            control_dt=module.CONTROL_DT,
        ),
        tempo,
        control_dt=module.CONTROL_DT,
    )
    expected = list(module.commands(composed))
    assert len(steps) == 740 == len(expected)
    assert any(step.name == "grasp_hold" for step in steps)
    approach_count = round(
        next(item[1] for item in composed if item[0] == "approach") / module.CONTROL_DT
    )
    approach_index = 0
    for step, (_, name, target, _grip), (call_target, call_rot) in zip(
        steps, expected, robot.calls
    ):
        assert step.name == name
        assert np.allclose(step.extra["tcp_target_m"], target)
        assert np.allclose(call_target, target)
        if name == "approach":
            blend = module.smooth((approach_index + 1) / approach_count)
            approach_index += 1
            assert np.allclose(
                call_rot,
                graspgenx.slerp_rotation(robot.rotation, grasp_rotation, blend),
            )
        else:
            assert np.allclose(call_rot, grasp_rotation)


def test_expert_graspgenx_ignored_by_transform_fn(expert_fixture):
    module, task, model, data, robot, properties, scene = expert_fixture
    anchor = np.array([0.29, 0.07, 0.079])
    variant = _graspgenx_variant(anchor)
    diverse_scene = {**scene, diversity.DIVERSITY_KEY: {"graspgenx": variant}}
    transform_fn = lambda schedule: module.transform(schedule, "outside_target")  # noqa: E731

    baseline = list(
        task.expert(
            model, _FakeData(), _RecordingRobot(), properties, scene, transform_fn=transform_fn
        )
    )
    robot = _RecordingRobot()
    diverse = list(
        task.expert(model, data, robot, properties, diverse_scene, transform_fn=transform_fn)
    )
    assert len(baseline) == len(diverse) == 740
    for left, right, (call_target, call_rot) in zip(baseline, diverse, robot.calls):
        assert left.name == right.name
        assert np.allclose(left.extra["tcp_target_m"], right.extra["tcp_target_m"])
        assert np.allclose(call_target, right.extra["tcp_target_m"])
        assert np.allclose(call_rot, robot.rotation)


def test_graspgenx_schedule_rejects_bad_variant():
    module = load_can_task_module()
    nominal = module.plan(
        np.zeros(3), [0.29, 0.07], [0.30, -0.10], 0.122, 0.0, 0.04, -0.01
    )
    with pytest.raises(ValueError):
        module.graspgenx_schedule(
            nominal, {"tcp_pose": np.eye(3).tolist()}, [0.29, 0.07], [0.30, -0.10]
        )
    with pytest.raises(ValueError):
        module.graspgenx_schedule(
            nominal,
            {
                "tcp_pose": np.eye(4).tolist(),
                "approach": [0.0, 0.0, 0.0],
                "pregrasp_offset_m": 0.1,
            },
            [0.29, 0.07],
            [0.30, -0.10],
        )


def test_collect_graspgenx_episode_passes_replay_and_judge(can_fixture, monkeypatch, tmp_path):
    from dataset import create_file, demo_name, read_meta

    import collect
    from replay import replay_file

    pose = _baseline_tcp_pose(can_fixture)
    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(
        graspgenx,
        "infer_tcp_grasp_poses",
        lambda *args, **kwargs: (np.stack([pose]), np.array([0.9])),
    )
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)
    spec = {"graspgenx": dict(graspgenx_task.DEFAULT_CONFIG)}
    wrapped = diversity.wrap_task(
        can_fixture.task, spec, attempt=0, external_samplers={"graspgenx": sampler}
    )
    path = tmp_path / "graspgenx.hdf5"
    template_env = collect.env_args(can_fixture.task, can_fixture.build_result)
    template_meta = collect.dataset_meta(can_fixture.task, can_fixture.build_result)
    with create_file(path, env_args=template_env, meta=template_meta) as file:
        collect.collect_episode(
            wrapped,
            0,
            file,
            demo_name(0),
            build_result=can_fixture.build_result,
        )
    meta = read_meta(path)
    entry = meta["episodes"][0]
    stored = entry["scene"][diversity.DIVERSITY_KEY]["graspgenx"]
    assert stored["kind"] == "graspgenx"
    assert stored["n_validated"] == 1
    assert entry["max_ik_residual"] <= 1e-3

    arrays, report, _demo = replay_file(
        can_fixture.task, can_fixture.build_result, path, entry["demo"], meta
    )
    assert report["accepted"] is True
    scorer, _hashes = can_fixture.module.make_scorer()
    verdict = scorer(arrays, meta["geometry_names"], entry["scene"])
    assert verdict["success"], verdict


def _seat_stub(mode_by_index):
    """Fake ``_seat_one``: ``mode_by_index[i]`` is "ok", "seat" or "base"."""

    def fake(model, data, robot, pose, confidence):
        key = int(round(float(confidence) * 1000)) % 1000
        mode = mode_by_index[key]
        if mode == "ok":
            seating = {"mode": "seated", "delta_m": 0.01, "pad_z_m": -0.01}
            return (np.asarray(pose, dtype=np.float64), seating), ""
        if mode == "seat":
            return None, "seat:shallow_pad_z"
        return None, "base:ik"

    return fake


def _run_sampler(can_fixture, monkeypatch, modes, config):
    pose = _baseline_tcp_pose(can_fixture)
    count = len(modes)
    poses = np.stack([pose] * count)
    # Encode the candidate index in the confidence so the stub can look it up.
    confidences = 0.9 + np.arange(count) / 1000.0
    monkeypatch.setattr(graspgenx, "status", _reachable_status)
    monkeypatch.setattr(
        graspgenx,
        "infer_tcp_grasp_poses",
        lambda *args, **kwargs: (poses.copy(), confidences.copy()),
    )
    keyed = {int(round(c * 1000)) % 1000: m for c, m in zip(confidences, modes)}
    monkeypatch.setattr(graspgenx_task, "_seat_one", _seat_stub(keyed))
    sampler = graspgenx_task.make_sampler(can_fixture.asset_dir)
    return sampler(
        can_fixture.model,
        can_fixture.data,
        can_fixture.robot,
        can_fixture.properties,
        can_fixture.scene,
        3,
        0,
        config,
    )


def test_sampler_default_never_tops_up(can_fixture, monkeypatch):
    modes = ["ok", "seat", "seat", "seat", "base"]
    variant = _run_sampler(can_fixture, monkeypatch, modes, {})
    assert variant["min_seated"] == 0
    assert variant["n_seated"] == 1
    assert variant["n_topup"] == 0
    assert variant["pool_size"] == 1
    assert variant["seating"]["mode"] == "seated"
    assert variant["rejections"] == {"base:ik": 1, "seat:shallow_pad_z": 3}


def test_sampler_tops_up_only_when_min_seated_set(can_fixture, monkeypatch):
    modes = ["ok", "seat", "seat", "seat", "base"]
    variant = _run_sampler(can_fixture, monkeypatch, modes, {"min_seated": 3})
    assert variant["min_seated"] == 3
    assert variant["n_seated"] == 1
    assert variant["n_topup"] == 2  # only open-feasible ("seat:") rejects, never "base:"
    assert variant["pool_size"] == 3
    assert variant["seating"]["mode"] in ("seated", "topup_unseated")


def test_sampler_min_seated_raises_pool_target(can_fixture, monkeypatch):
    count = graspgenx_task.TARGET_VALIDATED + 6
    variant = _run_sampler(can_fixture, monkeypatch, ["ok"] * count, {"min_seated": 16})
    assert variant["n_seated"] == 16
    assert variant["n_topup"] == 0
    assert variant["n_checked"] == 16


def test_sampler_with_no_seated_and_no_topup_raises(can_fixture, monkeypatch):
    with pytest.raises(RuntimeError, match="seat:shallow_pad_z"):
        _run_sampler(can_fixture, monkeypatch, ["seat", "seat", "base"], {})
