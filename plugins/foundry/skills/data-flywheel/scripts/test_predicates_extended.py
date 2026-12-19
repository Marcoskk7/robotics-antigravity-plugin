"""谓词库扩展测试：observed_window / upright / on_table / still 谓词。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predicates import PREDICATES, slice_episode
from test_predicates import (
    POSE_CASES,
    invalid_pose_arrays,
    make_arrays,
    make_pose_arrays,
    make_scene,
    quat_x,
)


def test_observed_window_boundaries_and_gap():
    arrays = make_pose_arrays([[0, 0, 0]] * 3, time_s=[0.0, 0.1, 0.2])
    def call(**kwargs):
        arguments = {"min_duration_s": 0.2, "max_sample_gap_s": 0.1}
        arguments.update(kwargs)
        return PREDICATES["observed_window"](arrays, {}, **arguments)
    assert call() is True
    assert call(min_duration_s=0.2 + 1e-6) is False
    assert call(max_sample_gap_s=0.1 - 1e-6) is False
    gap = make_pose_arrays([[0, 0, 0]] * 3, time_s=[0.0, 0.1, 0.200001])
    assert PREDICATES["observed_window"](
        gap, {}, min_duration_s=0.2, max_sample_gap_s=0.1
    ) is False


@pytest.mark.parametrize("case", [
    "short", "missing_time", "nan_time", "time_order", "gap_zero", "negative_duration",
])
def test_observed_window_rejects_bad_inputs(case):
    arrays = make_pose_arrays([[0, 0, 0], [0, 0, 0]], time_s=[0.0, 0.1])
    kwargs = {"min_duration_s": 0.1, "max_sample_gap_s": 0.1}
    if case == "short":
        arrays = make_pose_arrays([[0, 0, 0]])
    elif case == "missing_time":
        del arrays["time_s"]
    elif case == "nan_time":
        arrays["time_s"][0] = np.nan
    elif case == "time_order":
        arrays["time_s"] = np.array([0.1, 0.0])
    elif case == "gap_zero":
        kwargs["max_sample_gap_s"] = 0.0
    else:
        kwargs["min_duration_s"] = -0.1
    with pytest.raises(ValueError):
        PREDICATES["observed_window"](arrays, {}, **kwargs)


def test_upright_tilt_boundaries_and_single_sample():
    for angle_deg, limit, expected in [
        (0.0, 0.0, True),
        (10.0, 10.0, True),
        (10.001, 10.0, False),
        (180.0, 10.0, False),
    ]:
        arrays = make_pose_arrays([[0, 0, 0]] * 2, quats=quat_x(np.radians(angle_deg)))
        assert PREDICATES["upright"](arrays, {}, max_tilt_deg=limit) is expected
    assert PREDICATES["upright"](
        make_pose_arrays([[0, 0, 0]]), {}, max_tilt_deg=0.0
    ) is True
    mixed = make_pose_arrays(
        [[0, 0, 0]] * 2, quats=np.array([quat_x(0.0), quat_x(np.radians(20.0))])
    )
    assert PREDICATES["upright"](mixed, {}, max_tilt_deg=10.0) is False


@pytest.mark.parametrize("case", [c for c in POSE_CASES if c != "short"])
def test_upright_rejects_bad_pose(case):
    with pytest.raises(ValueError):
        PREDICATES["upright"](invalid_pose_arrays(case), {}, max_tilt_deg=10.0)


@pytest.mark.parametrize("value", [-1.0, float("nan"), True])
def test_upright_rejects_bad_threshold(value):
    with pytest.raises(ValueError):
        PREDICATES["upright"](
            make_pose_arrays([[0, 0, 0], [0, 0, 0]]), {}, max_tilt_deg=value
        )


def test_on_table_checks_bottom_and_single_sample():
    scene = make_scene()
    on_table = lambda arrays, **kwargs: PREDICATES["on_table"](arrays, scene, **kwargs)
    assert on_table(make_pose_arrays([[0, 0, 0.05]] * 2), tolerance_m=0.001) is True
    boundary = make_pose_arrays([[0, 0, 0.053]] * 2)
    assert on_table(boundary, tolerance_m=0.003) is True
    assert on_table(boundary, tolerance_m=0.002999) is False
    tilted = make_pose_arrays([[0, 0, 0.02]] * 2, quats=quat_x(np.pi / 2))
    assert on_table(tilted, tolerance_m=0.001) is True
    raised = make_pose_arrays([[0, 0, 0.06]] * 2)
    assert on_table(raised, tolerance_m=0.001, clearance_m=0.01) is True
    assert on_table(make_pose_arrays([[0, 0, 0.05]]), tolerance_m=0.001) is True
    off = make_pose_arrays([[0, 0, 0.05], [0, 0, 0.052]])
    assert on_table(off, tolerance_m=0.001) is False


@pytest.mark.parametrize("case", [c for c in POSE_CASES if c != "short"])
def test_on_table_rejects_bad_pose(case):
    with pytest.raises(ValueError):
        PREDICATES["on_table"](
            invalid_pose_arrays(case), make_scene(), tolerance_m=0.001
        )


def test_upright_and_on_table_reject_bad_scene_and_thresholds():
    pose = make_pose_arrays([[0, 0, 0], [0, 0, 0]])
    for overrides in (
        {"tolerance_m": -0.1},
        {"tolerance_m": float("nan")},
        {"tolerance_m": True},
        {"clearance_m": -0.1},
    ):
        arguments = {"tolerance_m": 0.001}
        arguments.update(overrides)
        with pytest.raises(ValueError):
            PREDICATES["on_table"](pose, make_scene(), **arguments)
    for key in ("table_z_m", "can_radius_m", "can_height_m"):
        scene = make_scene()
        del scene[key]
        with pytest.raises(ValueError):
            PREDICATES["on_table"](pose, scene, tolerance_m=0.001)


def _motion(positions, velocity, *, time_s=None, quats=None,
            pose_key="can_pose", velocity_key="can_velocity"):
    arrays = make_pose_arrays(
        positions, time_s=time_s, quats=quats, pose_key=pose_key
    )
    arrays[velocity_key] = np.asarray(velocity, dtype=np.float64)
    return arrays


def test_linear_still_velocity_and_center_step_boundaries():
    zero = np.zeros((2, 6))
    still = _motion([[0, 0, 0]] * 2, zero)
    assert PREDICATES["linear_still"](still, {}, max_speed_m_s=0.005) is True
    velocity_edge = zero.copy()
    velocity_edge[:, 3] = 0.005
    arrays = _motion([[0, 0, 0]] * 2, velocity_edge)
    assert PREDICATES["linear_still"](arrays, {}, max_speed_m_s=0.005) is True
    velocity_edge[:, 3] = 0.005 + 1e-6
    arrays = _motion([[0, 0, 0]] * 2, velocity_edge)
    assert PREDICATES["linear_still"](arrays, {}, max_speed_m_s=0.005) is False
    moving = _motion([[0, 0, 0], [0.001, 0, 0]], zero, time_s=[0.0, 0.1])
    assert PREDICATES["linear_still"](moving, {}, max_speed_m_s=0.01) is True
    assert PREDICATES["linear_still"](moving, {}, max_speed_m_s=0.009) is False
    rotating = zero.copy()
    rotating[:, 0] = 10.0
    arrays = _motion([[0, 0, 0]] * 2, rotating)
    assert PREDICATES["linear_still"](arrays, {}, max_speed_m_s=0.0) is True
    alias = _motion([[0, 0, 0]] * 2, zero,
                    pose_key="object_pose", velocity_key="object_velocity")
    assert PREDICATES["linear_still"](alias, {}, max_speed_m_s=0.005) is True


def test_angular_still_velocity_and_quat_step_boundaries():
    zero = np.zeros((2, 6))
    identity = np.array([quat_x(0.0), quat_x(0.0)])
    still = _motion([[0, 0, 0]] * 2, zero, quats=identity)
    assert PREDICATES["angular_still"](still, {}, max_speed_rad_s=0.05) is True
    edge = _motion([[0, 0, 0]] * 2, zero,
                   quats=np.array([quat_x(0.0), quat_x(0.005)]))
    assert PREDICATES["angular_still"](edge, {}, max_speed_rad_s=0.05) is True
    over = _motion([[0, 0, 0]] * 2, zero,
                   quats=np.array([quat_x(0.0), quat_x(0.005 + 1e-6)]))
    assert PREDICATES["angular_still"](over, {}, max_speed_rad_s=0.05) is False
    sign_flip = _motion([[0, 0, 0]] * 2, zero,
                        quats=np.array([quat_x(0.0), -quat_x(0.005)]))
    assert PREDICATES["angular_still"](sign_flip, {}, max_speed_rad_s=0.05) is True
    velocity_edge = zero.copy()
    velocity_edge[:, 0] = 0.05
    arrays = _motion([[0, 0, 0]] * 2, velocity_edge, quats=identity)
    assert PREDICATES["angular_still"](arrays, {}, max_speed_rad_s=0.05) is True
    velocity_edge[:, 0] = 0.05 + 1e-6
    arrays = _motion([[0, 0, 0]] * 2, velocity_edge, quats=identity)
    assert PREDICATES["angular_still"](arrays, {}, max_speed_rad_s=0.05) is False
    translating = zero.copy()
    translating[:, 3:] = 10.0
    arrays = _motion([[0, 0, 0]] * 2, translating, quats=identity)
    assert PREDICATES["angular_still"](arrays, {}, max_speed_rad_s=0.0) is True


@pytest.mark.parametrize("name,kwarg", [
    ("linear_still", "max_speed_m_s"),
    ("angular_still", "max_speed_rad_s"),
])
@pytest.mark.parametrize("case", POSE_CASES)
def test_still_predicates_reject_bad_pose(name, kwarg, case):
    with pytest.raises(ValueError):
        PREDICATES[name](invalid_pose_arrays(case), {}, **{kwarg: 0.05})


@pytest.mark.parametrize("name,kwarg", [
    ("linear_still", "max_speed_m_s"),
    ("angular_still", "max_speed_rad_s"),
])
def test_still_predicates_reject_bad_velocity_and_threshold(name, kwarg):
    pose = make_pose_arrays([[0, 0, 0], [0, 0, 0]])
    with pytest.raises(ValueError):
        PREDICATES[name](pose, {}, **{kwarg: 0.05})
    bad_velocity = dict(pose, can_velocity=np.zeros((2, 5)))
    with pytest.raises(ValueError):
        PREDICATES[name](bad_velocity, {}, **{kwarg: 0.05})
    nan_velocity = np.zeros((2, 6))
    nan_velocity[0, 0] = np.nan
    with pytest.raises(ValueError):
        PREDICATES[name](dict(pose, can_velocity=nan_velocity), {}, **{kwarg: 0.05})
    for value in (-0.1, float("nan"), True):
        with pytest.raises(ValueError):
            PREDICATES[name](
                dict(pose, can_velocity=np.zeros((2, 6))), {}, **{kwarg: value}
            )


def test_slice_episode_windows_pose_contacts_and_fields():
    arrays = _motion([[0, 0, 0]] * 3, np.zeros((3, 6)))
    contacts = make_arrays(
        [[], [((1, 5), -0.001, 0.05)], []], time_s=arrays["time_s"].copy()
    )
    arrays.update(contacts)
    arrays["door_angle_rad"] = np.array([0.0, 0.1, 0.2])
    sliced = slice_episode(arrays, 1, 3, fields=("door_angle_rad",))
    assert sliced["time_s"].shape == (2,)
    assert sliced["can_pose"].shape == (2, 7)
    assert sliced["can_velocity"].shape == (2, 6)
    assert np.array_equal(sliced["contact_offsets"], [0, 1, 1])
    assert sliced["contact_pairs"].shape == (1, 2)
    assert np.array_equal(sliced["door_angle_rad"], [0.1, 0.2])
    assert arrays["time_s"].shape == (3,)
    with pytest.raises(ValueError):
        slice_episode(arrays, -1)
    with pytest.raises(ValueError):
        slice_episode(arrays, 0, 4)
    with pytest.raises(ValueError):
        slice_episode(arrays, 0, 1, fields=("missing",))
    malformed = dict(arrays)
    del malformed["contact_forces"]
    with pytest.raises(ValueError):
        slice_episode(malformed, 0)
    for bad_offsets, pair_count in (
        (np.array([1, 1, 1, 1]), 1),
        (np.array([0, 0, 0, 2]), 1),
        (np.array([0, 1, 0, 1]), 1),
    ):
        bad = dict(arrays, contact_offsets=bad_offsets)
        bad["contact_pairs"] = np.arange(pair_count * 2).reshape(-1, 2)
        bad["contact_distances_m"] = np.zeros(pair_count)
        bad["contact_forces"] = np.zeros((pair_count, 6))
        with pytest.raises(ValueError):
            slice_episode(bad, 1, 2)


# ---- 审查修复回归测试（2026-12-19） ----

GAP = 0.1
SUSTAINED = ("lifted", "in_region", "inside", "grasped", "contact")


def _pad_scene(**overrides):
    scene = make_scene(gripper_pad_geom_ids=[{1}, {2}], can_geom_ids={5})
    scene.update(overrides)
    return scene


def _sustained_call(name, arrays, scene, **kwargs):
    defaults = {
        "lifted": {"clearance_m": 0.01},
        "in_region": {"region_radius_m": 0.10},
        "inside": {},
        "grasped": {"contact_distance_m": 0.0, "normal_force_n": 0.02},
        "contact": {"geom_ids_a": (1,), "geom_ids_b": (5,),
                    "contact_distance_m": 0.0, "normal_force_n": 0.02},
    }[name]
    return PREDICATES[name](arrays, scene, **{**defaults, **kwargs})


def _sustained_arrays(time_s):
    n = len(time_s)
    arrays = make_pose_arrays([[0.0, 0.0, 0.06]] * n, time_s=time_s)
    both_pads = [((1, 5), -0.001, 0.05), ((2, 5), -0.001, 0.05)]
    arrays.update(make_arrays([both_pads] * n, time_s=time_s))
    return arrays


@pytest.mark.parametrize("name", SUSTAINED)
def test_sustained_predicates_require_max_sample_gap(name):
    with pytest.raises(TypeError):
        _sustained_call(name, _sustained_arrays([0.0, 0.1]), _pad_scene())


@pytest.mark.parametrize("name", SUSTAINED)
def test_sustained_run_breaks_at_sample_gap(name):
    arrays = _sustained_arrays([0.0, 0.1, 0.6])
    scene = _pad_scene()
    call = lambda **kw: _sustained_call(name, arrays, scene, **kw)
    assert call(max_sample_gap_s=GAP, min_duration_s=0.1) is True
    assert call(max_sample_gap_s=GAP, min_duration_s=0.1 + 1e-6) is False
    assert call(max_sample_gap_s=0.5, min_duration_s=0.6) is True
    assert call(max_sample_gap_s=0.5 - 1e-6, min_duration_s=0.6) is False


@pytest.mark.parametrize("name", SUSTAINED)
@pytest.mark.parametrize("gap", [0.0, -0.1, float("nan"), True, "bad"])
def test_sustained_predicates_reject_bad_max_sample_gap(name, gap):
    with pytest.raises(ValueError):
        _sustained_call(name, _sustained_arrays([0.0, 0.1]), _pad_scene(),
                        max_sample_gap_s=gap)


@pytest.mark.parametrize("name", ("lifted", "in_region", "inside"))
def test_per_frame_predicates_accept_single_sample(name):
    arrays = make_pose_arrays([[0.0, 0.0, 0.06]])
    scene = make_scene()
    assert _sustained_call(name, arrays, scene, max_sample_gap_s=GAP) is True
    assert _sustained_call(
        name, arrays, scene, max_sample_gap_s=GAP, min_duration_s=0.01
    ) is False


def test_grasped_requires_every_pad_group():
    scene = _pad_scene()
    call = lambda frames: _sustained_call(
        "grasped", make_arrays(frames), scene, max_sample_gap_s=GAP
    )
    one_pad = [((1, 5), -0.001, 0.05)]
    both = [((1, 5), -0.001, 0.05), ((5, 2), -0.001, 0.05)]
    arm_and_pad = [((1, 5), -0.001, 0.05), ((3, 5), -0.001, 0.05)]
    weak_second = [((1, 5), -0.001, 0.05), ((2, 5), -0.001, 0.01)]
    assert call([one_pad, one_pad]) is False
    assert call([arm_and_pad, arm_and_pad]) is False
    assert call([weak_second, weak_second]) is False
    assert call([[], both]) is True
    multi = _pad_scene(gripper_pad_geom_ids=[{1, 7}, {2, 8}])
    frames = [[((7, 5), -0.001, 0.05), ((8, 5), -0.001, 0.05)]] * 2
    assert _sustained_call(
        "grasped", make_arrays(frames), multi, max_sample_gap_s=GAP
    ) is True


@pytest.mark.parametrize("overrides", [
    {"gripper_pad_geom_ids": None},
    {"gripper_pad_geom_ids": [{1}]},
    {"gripper_pad_geom_ids": [{1}, set()]},
    {"gripper_pad_geom_ids": [{1, 2}, {2}]},
    {"gripper_pad_geom_ids": [{1}, {5}]},
    {"gripper_pad_geom_ids": 1},
    {"gripper_pad_geom_ids": [1, 2]},
], ids=["missing", "single_group", "empty_group", "overlapping_groups",
        "overlaps_object", "non_collection", "flat_ids"])
def test_grasped_rejects_bad_pad_groups(overrides):
    scene = _pad_scene(**overrides)
    if scene["gripper_pad_geom_ids"] is None:
        del scene["gripper_pad_geom_ids"]
    with pytest.raises(ValueError):
        _sustained_call("grasped", _sustained_arrays([0.0, 0.1]), scene,
                        max_sample_gap_s=GAP)


def test_grasped_no_longer_reads_robot_geom_ids():
    scene = make_scene(can_geom_ids={5}, robot_geom_ids={1, 2})
    del scene["gripper_pad_geom_ids"]
    with pytest.raises(ValueError):
        _sustained_call("grasped", _sustained_arrays([0.0, 0.1]), scene,
                        max_sample_gap_s=GAP)


@pytest.mark.parametrize("overrides", [
    {"normal_force_n": -0.01},
    {"normal_force_n": True},
    {"contact_distance_m": True},
    {"min_duration_s": True},
], ids=["negative_force", "bool_force", "bool_distance", "bool_duration"])
def test_contact_rejects_negative_force_and_bool_thresholds(overrides):
    with pytest.raises(ValueError):
        _sustained_call("contact", _sustained_arrays([0.0, 0.1]), _pad_scene(),
                        max_sample_gap_s=GAP, **overrides)


def test_contact_accepts_negative_distance_threshold():
    arrays = make_arrays([[((1, 5), -0.002, 0.05)]] * 2)
    call = lambda d: _sustained_call(
        "contact", arrays, {}, max_sample_gap_s=GAP, contact_distance_m=d
    )
    assert call(-0.002) is True
    assert call(-0.002 - 1e-6) is False


def test_inside_rejects_unsatisfiable_margin_and_region_radius_alias():
    arrays = make_pose_arrays([[0.0, 0.0, 0.05]] * 2)
    call = lambda scene, **kw: _sustained_call(
        "inside", arrays, scene, max_sample_gap_s=GAP, **kw
    )
    assert call(make_scene(), boundary_margin_m=0.08) is True
    with pytest.raises(ValueError):
        call(make_scene(), boundary_margin_m=0.081)
    alias = make_scene(region_radius_m=0.10)
    del alias["target_radius_m"]
    with pytest.raises(ValueError):
        call(alias)


def test_angular_still_resolves_tiny_rotation_steps():
    arrays = _motion([[0, 0, 0]] * 2, np.zeros((2, 6)), time_s=[0.0, 0.1],
                     quats=np.array([quat_x(0.0), quat_x(2e-8)]))
    assert PREDICATES["angular_still"](arrays, {}, max_speed_rad_s=2.1e-7) is True
    assert PREDICATES["angular_still"](arrays, {}, max_speed_rad_s=1.9e-7) is False


def test_upright_rejects_tilt_limit_above_180():
    arrays = make_pose_arrays([[0, 0, 0]] * 2, quats=quat_x(np.pi))
    assert PREDICATES["upright"](arrays, {}, max_tilt_deg=180.0) is True
    with pytest.raises(ValueError):
        PREDICATES["upright"](arrays, {}, max_tilt_deg=180.1)
