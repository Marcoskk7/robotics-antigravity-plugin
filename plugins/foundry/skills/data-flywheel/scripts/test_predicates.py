"""谓词库基础测试：10 个谓词的行为、边界、非法输入与不可变性。"""

from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predicates import PREDICATES

CANDIDATE_NAMES = {
    "lifted", "in_region", "inside", "grasped", "contact",
    "observed_window", "upright", "on_table", "linear_still", "angular_still",
}
POSE_CASES = [
    "missing_pose",
    "missing_time",
    "pose_shape",
    "short",
    "nan_pose",
    "inf_time",
    "time_order",
    "quat_norm",
]


def test_registry_lists_candidate_predicates():
    assert set(PREDICATES) == CANDIDATE_NAMES
    assert all(callable(function) for function in PREDICATES.values())


def test_predicates_have_signature_and_docstring():
    for name, function in PREDICATES.items():
        signature = inspect.signature(function)
        parameters = list(signature.parameters.values())
        assert [p.name for p in parameters[:2]] == ["episode_arrays", "scene"], name
        assert any(p.kind is p.KEYWORD_ONLY for p in parameters), name
        docstring = function.__doc__
        assert docstring, name
        assert "状态字段" in docstring and "边界" in docstring, name


def test_no_skeleton_placeholders_remain():
    for name, function in PREDICATES.items():
        assert "NotImplementedError" not in inspect.getsource(function), name


def make_arrays(frames, *, time_s=None):
    """frames: list of per-frame contact rows (pair, distance, normal_force)."""
    if time_s is None:
        time_s = np.arange(len(frames), dtype=np.float64) * 0.02
    offsets = [0]
    pairs, distances, forces = [], [], []
    for entries in frames:
        for pair, distance, normal_force in entries:
            pairs.append(pair)
            distances.append(distance)
            forces.append([normal_force, 0.0, 0.0, 0.0, 0.0, 0.0])
        offsets.append(len(pairs))
    return {
        "time_s": np.asarray(time_s, dtype=np.float64),
        "contact_offsets": np.asarray(offsets, dtype=np.int64),
        "contact_pairs": np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        "contact_distances_m": np.asarray(distances, dtype=np.float64),
        "contact_forces": np.asarray(forces, dtype=np.float64).reshape(-1, 6),
    }


def call_contact(arrays, **overrides):
    arguments = {
        "geom_ids_a": (1,),
        "geom_ids_b": (2,),
        "contact_distance_m": 0.0,
        "normal_force_n": 0.02,
        "max_sample_gap_s": 1.0,
    }
    arguments.update(overrides)
    return PREDICATES["contact"](arrays, {"unused": True}, **arguments)


def test_contact_matches_pair_in_either_order_and_default_duration():
    arrays = make_arrays([[], [((1, 2), -0.001, 0.10)]])
    assert call_contact(arrays) is True
    assert call_contact(arrays, geom_ids_a={2}, geom_ids_b=[1]) is True
    assert call_contact(arrays, geom_ids_a={1}, geom_ids_b={3}) is False
    assert call_contact(make_arrays([[], []])) is False


def test_contact_requires_same_row_to_satisfy_distance_and_force():
    frames = [[
        ((1, 2), -0.001, 0.01),
        ((1, 2), 0.01, 0.10),
    ], []]
    assert call_contact(make_arrays(frames)) is False
    assert call_contact(make_arrays([[((1, 2), -0.001, 0.03)], []])) is True


def test_contact_distance_and_force_boundaries():
    at_distance = make_arrays([[((1, 2), 0.001, 0.10)], []])
    assert call_contact(at_distance, contact_distance_m=0.001) is True
    over_distance = make_arrays([[((1, 2), 0.001 + 1e-6, 0.10)], []])
    assert call_contact(over_distance, contact_distance_m=0.001) is False
    at_force = make_arrays([[((1, 2), -0.001, 0.02)], []])
    assert call_contact(at_force) is False
    over_force = make_arrays([[((1, 2), -0.001, 0.02 + 1e-6)], []])
    assert call_contact(over_force) is True
    negative_force = make_arrays([[((1, 2), -0.001, -0.10)], []])
    assert call_contact(negative_force) is True


def test_contact_duration_uses_longest_consecutive_run():
    arrays = make_arrays(
        [[], [((1, 2), -0.001, 0.10)], [((1, 2), -0.001, 0.10)], []],
        time_s=[0.0, 0.1, 0.2, 0.3],
    )
    assert call_contact(arrays, min_duration_s=0.1) is True
    assert call_contact(arrays, min_duration_s=0.1 + 1e-6) is False

    single = make_arrays([[], [((1, 2), -0.001, 0.10)]], time_s=[0.0, 0.1])
    assert call_contact(single) is True
    assert call_contact(single, min_duration_s=0.01) is False

    separated = make_arrays(
        [[], [((1, 2), -0.001, 0.10)], [], [((1, 2), -0.001, 0.10)]],
        time_s=[0.0, 0.1, 0.2, 0.3],
    )
    assert call_contact(separated, min_duration_s=0.05) is False


def test_contact_does_not_mutate_inputs():
    arrays = make_arrays([[], [((1, 2), -0.001, 0.10)], [((1, 2), -0.001, 0.10)]])
    before = {key: value.copy() for key, value in arrays.items()}
    assert call_contact(arrays, min_duration_s=0.02) is True
    for key, expected in before.items():
        np.testing.assert_array_equal(arrays[key], expected)


def _valid_arrays():
    return make_arrays([[], [((1, 2), -0.001, 0.10)]])


def _missing(key):
    def mutate(arrays):
        del arrays[key]
    return mutate


def _replace(key, value):
    def mutate(arrays):
        arrays[key] = value
    return mutate


@pytest.mark.parametrize("mutate", [
    _missing("time_s"),
    _missing("contact_offsets"),
    _missing("contact_pairs"),
    _missing("contact_distances_m"),
    _missing("contact_forces"),
    _replace("time_s", np.array([[0.0], [0.02]])),
    _replace("time_s", np.array([0.0, 0.0])),
    _replace("time_s", np.array([0.0, np.nan])),
    _replace("contact_offsets", np.array([0, 1])),
    _replace("contact_offsets", np.array([1, 1, 1])),
    _replace("contact_offsets", np.array([0, 2, 1])),
    _replace("contact_offsets", np.array([0.0, 1.0, 1.0])),
    _replace("contact_pairs", np.array([[1, 2, 3]])),
    _replace("contact_pairs", np.array([[1.0, 2.0]])),
    _replace("contact_pairs", np.array([[-1, 2]])),
    _replace("contact_distances_m", np.array([-0.001, 0.0])),
    _replace("contact_distances_m", np.array([np.nan])),
    _replace("contact_forces", np.zeros((1, 5))),
    _replace("contact_forces", np.array([[np.inf, 0, 0, 0, 0, 0]])),
], ids=[
    "missing_time", "missing_offsets", "missing_pairs", "missing_distances",
    "missing_forces", "time_wrong_shape", "time_not_increasing", "time_nan",
    "offsets_short", "offsets_bad_start", "offsets_decreasing", "offsets_float",
    "pairs_wrong_shape", "pairs_float", "pairs_negative", "distances_length",
    "distances_nan", "forces_wrong_shape", "forces_inf",
])
def test_contact_rejects_malformed_arrays(mutate):
    with pytest.raises(ValueError):
        call_contact(mutate(_valid_arrays()))


def test_contact_requires_at_least_two_states():
    arrays = make_arrays([[((1, 2), -0.001, 0.10)]])
    with pytest.raises(ValueError):
        call_contact(arrays)


@pytest.mark.parametrize("overrides", [
    {"geom_ids_a": []},
    {"geom_ids_b": []},
    {"geom_ids_a": [-1]},
    {"geom_ids_a": [1.0]},
    {"geom_ids_a": [True]},
    {"geom_ids_a": ["1"]},
    {"geom_ids_a": 1},
    {"geom_ids_a": {1, 2}, "geom_ids_b": {2, 3}},
    {"contact_distance_m": float("nan")},
    {"normal_force_n": float("inf")},
    {"normal_force_n": "bad"},
    {"min_duration_s": -0.1},
], ids=[
    "empty_a", "empty_b", "negative_geom", "float_geom", "bool_geom", "str_geom",
    "non_collection", "overlap", "nan_distance", "inf_force", "bad_force_type",
    "negative_duration",
])
def test_contact_rejects_bad_arguments(overrides):
    with pytest.raises(ValueError):
        call_contact(_valid_arrays(), **overrides)


def quat_x(radians):
    half = radians / 2.0
    return np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float64)


def make_pose_arrays(positions, *, time_s=None, quats=None, pose_key="can_pose"):
    positions = np.asarray(positions, dtype=np.float64)
    n = len(positions)
    if time_s is None:
        time_s = np.arange(n, dtype=np.float64) * 0.1
    if quats is None:
        quats = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    else:
        quats = np.asarray(quats, dtype=np.float64)
        if quats.ndim == 1:
            quats = np.tile(quats, (n, 1))
    return {
        "time_s": np.asarray(time_s, dtype=np.float64),
        pose_key: np.concatenate([positions, quats], axis=1),
    }


def make_scene(**overrides):
    scene = {
        "table_z_m": 0.0,
        "target_xy_m": [0.0, 0.0],
        "target_radius_m": 0.10,
        "can_radius_m": 0.02,
        "can_height_m": 0.10,
        "gripper_pad_geom_ids": [{1}, {2}],
        "can_geom_ids": {5, 6},
    }
    scene.update(overrides)
    return scene


def call_lifted(arrays, scene=None, **overrides):
    arguments = {"clearance_m": 0.01, "max_sample_gap_s": 1.0}
    arguments.update(overrides)
    return PREDICATES["lifted"](arrays, make_scene() if scene is None else scene, **arguments)


def call_in_region(arrays, scene=None, **overrides):
    arguments = {"region_radius_m": 0.10, "max_sample_gap_s": 1.0}
    arguments.update(overrides)
    return PREDICATES["in_region"](arrays, make_scene() if scene is None else scene, **arguments)


def call_inside(arrays, scene=None, **overrides):
    arguments = {"max_sample_gap_s": 1.0}
    arguments.update(overrides)
    return PREDICATES["inside"](arrays, make_scene() if scene is None else scene, **arguments)


def call_grasped(arrays, scene=None, **overrides):
    arguments = {"contact_distance_m": 0.0, "normal_force_n": 0.02, "max_sample_gap_s": 1.0}
    arguments.update(overrides)
    return PREDICATES["grasped"](arrays, make_scene() if scene is None else scene, **arguments)


def invalid_pose_arrays(case):
    arrays = make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    if case == "missing_pose":
        del arrays["can_pose"]
    elif case == "missing_time":
        del arrays["time_s"]
    elif case == "pose_shape":
        arrays["can_pose"] = np.zeros((2, 6))
    elif case == "short":
        arrays = make_pose_arrays([[0.0, 0.0, 0.0]])
    elif case == "nan_pose":
        arrays["can_pose"][0, 2] = np.nan
    elif case == "inf_time":
        arrays["time_s"][1] = np.inf
    elif case == "time_order":
        arrays["time_s"] = np.array([0.0, 0.0])
    elif case == "quat_norm":
        arrays["can_pose"][:, 3:] *= 2.0
    else:
        raise AssertionError(case)
    return arrays


def test_lifted_checks_cylinder_bottom_and_duration():
    on_table = make_pose_arrays([[0.0, 0.0, 0.05], [0.0, 0.0, 0.05]])
    assert call_lifted(on_table) is False
    boundary = make_pose_arrays([[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]])
    assert call_lifted(boundary) is True
    assert call_lifted(boundary, min_duration_s=0.1) is True
    assert call_lifted(boundary, min_duration_s=0.1 + 1e-6) is False
    below = make_pose_arrays([[0.0, 0.0, 0.059], [0.0, 0.0, 0.059]])
    assert call_lifted(below) is False


def test_lifted_uses_table_height_and_cylinder_tilt():
    horizontal = make_pose_arrays(
        [[0.0, 0.0, 0.03], [0.0, 0.0, 0.03]], quats=quat_x(np.pi / 2)
    )
    assert call_lifted(horizontal, clearance_m=0.01) is True
    assert call_lifted(horizontal, clearance_m=0.010001) is False
    inverted = make_pose_arrays(
        [[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]], quats=quat_x(np.pi)
    )
    assert call_lifted(inverted) is True
    raised = make_pose_arrays([[0.0, 0.0, 0.56], [0.0, 0.0, 0.56]])
    assert call_lifted(raised, make_scene(table_z_m=0.5)) is True
    low = make_pose_arrays([[0.0, 0.0, 0.54], [0.0, 0.0, 0.54]])
    assert call_lifted(low, make_scene(table_z_m=0.5)) is False


def test_lifted_accepts_any_run_and_rejects_single_frame_spike():
    spike = make_pose_arrays(
        [[0.0, 0.0, 0.05], [0.0, 0.0, 0.06], [0.0, 0.0, 0.05]],
        time_s=[0.0, 0.1, 0.2],
    )
    assert call_lifted(spike) is True
    assert call_lifted(spike, min_duration_s=0.01) is False
    sustained = make_pose_arrays(
        [[0.0, 0.0, 0.05], [0.0, 0.0, 0.06], [0.0, 0.0, 0.06], [0.0, 0.0, 0.05]],
        time_s=[0.0, 0.1, 0.2, 0.3],
    )
    assert call_lifted(sustained, min_duration_s=0.1) is True
    assert call_lifted(sustained, min_duration_s=0.1 + 1e-6) is False


def test_lifted_accepts_object_aliases():
    pose = make_pose_arrays(
        [[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]], pose_key="object_pose"
    )
    scene = make_scene()
    del scene["can_radius_m"], scene["can_height_m"]
    scene.update(object_radius_m=0.02, object_height_m=0.10)
    assert call_lifted(pose, scene, clearance_m=0.01) is True


@pytest.mark.parametrize("case", [c for c in POSE_CASES if c != "short"])
def test_lifted_rejects_invalid_pose_arrays(case):
    with pytest.raises(ValueError):
        call_lifted(invalid_pose_arrays(case), make_scene())


@pytest.mark.parametrize("key", ["table_z_m", "can_radius_m", "can_height_m"])
def test_lifted_requires_scene_fields(key):
    scene = make_scene()
    del scene[key]
    with pytest.raises(ValueError):
        call_lifted(make_pose_arrays([[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]]), scene)


@pytest.mark.parametrize("overrides", [
    {"table_z_m": float("nan")},
    {"table_z_m": True},
    {"can_radius_m": 0.0},
    {"can_radius_m": float("inf")},
    {"can_height_m": -0.1},
])
def test_lifted_rejects_bad_scene_values(overrides):
    with pytest.raises(ValueError):
        call_lifted(make_pose_arrays([[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]]),
                    make_scene(**overrides))


@pytest.mark.parametrize("overrides", [
    {"clearance_m": -0.01},
    {"clearance_m": float("nan")},
    {"clearance_m": True},
    {"min_duration_s": -0.1},
    {"min_duration_s": float("inf")},
    {"min_duration_s": "bad"},
])
def test_lifted_rejects_bad_thresholds(overrides):
    with pytest.raises(ValueError):
        call_lifted(make_pose_arrays([[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]]), **overrides)


def test_in_region_checks_center_boundary_and_radius_parameter():
    scene = make_scene(target_xy_m=[0.3, -0.1], target_radius_m=0.01)
    at_edge = make_pose_arrays([[0.4, -0.1, 0.0], [0.4, -0.1, 0.0]])
    assert call_in_region(at_edge, scene, region_radius_m=0.1) is True
    assert call_in_region(at_edge, scene, region_radius_m=0.1 - 1e-6) is False
    centered = make_pose_arrays([[0.34, -0.1, 0.5], [0.34, -0.1, -2.0]])
    assert call_in_region(centered, scene, region_radius_m=0.05) is True
    inverted = make_pose_arrays(
        [[0.3, -0.1, 50.0], [0.3, -0.1, -50.0]], quats=quat_x(np.pi)
    )
    assert call_in_region(inverted, scene, region_radius_m=0.1) is True


def test_in_region_uses_any_consecutive_run():
    scene = make_scene(target_xy_m=[0.0, 0.0])
    arrays = make_pose_arrays(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        time_s=[0.0, 0.1, 0.2, 0.3],
    )
    assert call_in_region(arrays, scene, region_radius_m=0.1, min_duration_s=0.1) is True
    assert call_in_region(
        arrays, scene, region_radius_m=0.1, min_duration_s=0.1 + 1e-6
    ) is False
    gap = make_pose_arrays(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        time_s=[0.0, 0.1, 0.2],
    )
    assert call_in_region(gap, scene, region_radius_m=0.1, min_duration_s=0.05) is False


def test_in_region_accepts_object_pose_alias():
    arrays = make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], pose_key="object_pose")
    assert call_in_region(arrays, make_scene(), region_radius_m=0.1) is True


@pytest.mark.parametrize("case", [c for c in POSE_CASES if c != "short"])
def test_in_region_rejects_invalid_pose_arrays(case):
    with pytest.raises(ValueError):
        call_in_region(invalid_pose_arrays(case), make_scene(), region_radius_m=0.1)


@pytest.mark.parametrize("target", [
    None, [0.0], [0.0, float("nan")], [0.0, 0.0, 0.0], "bad",
])
def test_in_region_rejects_bad_target(target):
    scene = make_scene(target_xy_m=target)
    with pytest.raises(ValueError):
        call_in_region(make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                       scene, region_radius_m=0.1)


def test_in_region_requires_target_xy():
    scene = make_scene()
    del scene["target_xy_m"]
    with pytest.raises(ValueError):
        call_in_region(make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                       scene, region_radius_m=0.1)


@pytest.mark.parametrize("overrides", [
    {"region_radius_m": 0.0},
    {"region_radius_m": -0.1},
    {"region_radius_m": float("nan")},
    {"region_radius_m": True},
    {"min_duration_s": -0.1},
    {"min_duration_s": float("inf")},
])
def test_in_region_rejects_bad_thresholds(overrides):
    with pytest.raises(ValueError):
        call_in_region(make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), **overrides)


def test_inside_covers_full_cylinder_projection_and_margin():
    arrays = make_pose_arrays([[0.08, 0.0, 0.05], [0.08, 0.0, 0.05]])
    assert call_inside(arrays) is True
    assert call_inside(arrays, boundary_margin_m=0.005) is False
    near = make_pose_arrays([[0.075, 0.0, 0.0], [0.075, 0.0, 0.0]])
    assert call_inside(near, boundary_margin_m=0.005) is True
    over = make_pose_arrays([[0.080001, 0.0, 0.0], [0.080001, 0.0, 0.0]])
    assert call_inside(over) is False


def test_inside_expands_projection_when_tilted():
    horizontal = quat_x(np.pi / 2)
    boundary = make_pose_arrays(
        [[0.03, 0.0, 0.05], [0.03, 0.0, 0.05]], quats=horizontal
    )
    assert call_inside(boundary) is True
    beyond = make_pose_arrays(
        [[0.030001, 0.0, 0.05], [0.030001, 0.0, 0.05]], quats=horizontal
    )
    assert call_inside(beyond) is False
    tilted_60 = make_pose_arrays(
        [[0.03, 0.0, 0.0], [0.03, 0.0, 0.0]], quats=quat_x(np.pi / 3)
    )
    assert call_inside(tilted_60) is True
    negative = make_pose_arrays(
        [[0.03, 0.0, 0.05], [0.03, 0.0, 0.05]], quats=-horizontal
    )
    assert call_inside(negative) is True


def test_inside_uses_any_consecutive_run():
    arrays = make_pose_arrays(
        [[0.2, 0.0, 0.0], [0.03, 0.0, 0.0], [0.03, 0.0, 0.0], [0.2, 0.0, 0.0]],
        time_s=[0.0, 0.1, 0.2, 0.3],
    )
    assert call_inside(arrays, min_duration_s=0.1) is True
    assert call_inside(arrays, min_duration_s=0.1 + 1e-6) is False
    spike = make_pose_arrays(
        [[0.2, 0.0, 0.0], [0.03, 0.0, 0.0], [0.2, 0.0, 0.0]],
        time_s=[0.0, 0.1, 0.2],
    )
    assert call_inside(spike, min_duration_s=0.01) is False


def test_inside_accepts_object_aliases():
    scene = make_scene()
    del scene["can_radius_m"], scene["can_height_m"]
    scene.update(object_radius_m=0.02, object_height_m=0.10)
    arrays = make_pose_arrays([[0.08, 0.0, 0.0], [0.08, 0.0, 0.0]], pose_key="object_pose")
    assert call_inside(arrays, scene) is True


@pytest.mark.parametrize("case", [c for c in POSE_CASES if c != "short"])
def test_inside_rejects_invalid_pose_arrays(case):
    with pytest.raises(ValueError):
        call_inside(invalid_pose_arrays(case), make_scene())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda scene: scene.pop("target_xy_m"),
        lambda scene: scene.pop("target_radius_m"),
        lambda scene: scene.update(target_radius_m=0.0),
        lambda scene: scene.update(target_radius_m=float("nan")),
        lambda scene: scene.pop("can_radius_m"),
        lambda scene: scene.update(can_radius_m=0.0),
        lambda scene: scene.pop("can_height_m"),
        lambda scene: scene.update(can_height_m=-0.1),
    ],
    ids=[
        "missing_target_xy", "missing_target_radius", "zero_target_radius",
        "nan_target_radius", "missing_object_radius", "zero_object_radius",
        "missing_object_height", "negative_object_height",
    ],
)
def test_inside_rejects_bad_scene(mutate):
    scene = make_scene()
    mutate(scene)
    with pytest.raises(ValueError):
        call_inside(make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), scene)


@pytest.mark.parametrize("overrides", [
    {"boundary_margin_m": -0.01},
    {"boundary_margin_m": float("nan")},
    {"boundary_margin_m": True},
    {"min_duration_s": -0.1},
    {"min_duration_s": float("inf")},
])
def test_inside_rejects_bad_thresholds(overrides):
    with pytest.raises(ValueError):
        call_inside(make_pose_arrays([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), **overrides)


def test_grasped_requires_sustained_robot_object_load_bearing_contact():
    frames = [
        [((5, 1), -0.001, 0.05), ((2, 6), -0.001, 0.05)],
        [((1, 5), -0.001, 0.05), ((6, 2), -0.001, 0.05)],
    ]
    arrays = make_arrays(frames, time_s=[0.0, 0.1])
    assert call_grasped(arrays) is True
    assert call_grasped(arrays, min_duration_s=0.1) is True
    assert call_grasped(arrays, min_duration_s=0.1 + 1e-6) is False


def test_grasped_ignores_other_pairs_and_non_load_bearing_rows():
    frames = [[
        ((1, 2), -0.001, 0.10),
        ((5, 6), -0.001, 0.10),
        ((1, 7), -0.001, 0.10),
        ((1, 5), -0.001, 0.01),
        ((1, 5), 0.001, 0.10),
        ((2, 6), -0.001, 0.10),
    ], []]
    arrays = make_arrays(frames)
    assert call_grasped(arrays) is False
    assert call_grasped(arrays, contact_distance_m=0.001) is True
    assert call_grasped(arrays, contact_distance_m=0.001 - 1e-6) is False


def test_grasped_uses_scene_ownership_aliases():
    arrays = make_arrays([[((1, 5), -0.001, 0.05), ((2, 5), -0.001, 0.05)], []])
    scene_alias = make_scene()
    del scene_alias["can_geom_ids"]
    scene_alias["object_geom_ids"] = {5}
    assert call_grasped(arrays, scene_alias) is True
    scene_override = make_scene(object_geom_ids={7})
    assert call_grasped(arrays, scene_override) is False


def test_grasped_rejects_missing_or_invalid_ownership():
    arrays = make_arrays([[], [((1, 5), -0.001, 0.05)]])
    missing_robot = make_scene()
    del missing_robot["gripper_pad_geom_ids"]
    missing_object = make_scene()
    del missing_object["can_geom_ids"]
    bad_scenes = [
        missing_robot,
        missing_object,
        make_scene(gripper_pad_geom_ids=[set(), {2}]),
        make_scene(gripper_pad_geom_ids=[{1, 5}, {2}], can_geom_ids={5, 6}),
        make_scene(gripper_pad_geom_ids=[{1.0}, {2.0}]),
    ]
    for scene in bad_scenes:
        with pytest.raises(ValueError):
            call_grasped(arrays, scene)


def test_grasped_rejects_bad_contacts_and_thresholds():
    arrays = make_arrays([[], [((1, 5), -0.001, 0.05)]])
    missing = make_arrays([[], [((1, 5), -0.001, 0.05)]])
    del missing["contact_pairs"]
    with pytest.raises(ValueError):
        call_grasped(missing)
    with pytest.raises(ValueError):
        call_grasped(arrays, min_duration_s=-0.1)
    with pytest.raises(ValueError):
        call_grasped(arrays, normal_force_n=float("nan"))
    with pytest.raises(ValueError):
        call_grasped(arrays, contact_distance_m=float("inf"))


def _combined_arrays():
    arrays = make_pose_arrays([[0.0, 0.0, 0.06], [0.0, 0.0, 0.06]])
    arrays["can_velocity"] = np.zeros((2, 6))
    contact_arrays = make_arrays(
        [[], [((1, 5), -0.001, 0.05)]], time_s=arrays["time_s"].copy()
    )
    arrays.update(contact_arrays)
    return arrays


@pytest.mark.parametrize("name", sorted(CANDIDATE_NAMES))
def test_predicates_do_not_mutate_inputs(name):
    arrays = _combined_arrays()
    scene = make_scene(target_xy_m=[0.0, 0.0], target_radius_m=0.10)
    arrays_before = {key: value.copy() for key, value in arrays.items()}
    scene_before = copy.deepcopy(scene)
    if name == "lifted":
        PREDICATES[name](arrays, scene, clearance_m=0.01, max_sample_gap_s=1.0)
    elif name == "in_region":
        PREDICATES[name](arrays, scene, region_radius_m=0.10, max_sample_gap_s=1.0)
    elif name == "inside":
        PREDICATES[name](arrays, scene, max_sample_gap_s=1.0)
    elif name == "grasped":
        PREDICATES[name](arrays, scene, contact_distance_m=0.0, normal_force_n=0.02,
                         max_sample_gap_s=1.0)
    elif name == "contact":
        PREDICATES[name](arrays, scene, geom_ids_a=(1,), geom_ids_b=(5,),
                         contact_distance_m=0.0, normal_force_n=0.02,
                         max_sample_gap_s=1.0)
    elif name == "observed_window":
        PREDICATES[name](arrays, scene, min_duration_s=0.05, max_sample_gap_s=0.2)
    elif name == "upright":
        PREDICATES[name](arrays, scene, max_tilt_deg=10.0)
    elif name == "on_table":
        PREDICATES[name](arrays, scene, tolerance_m=0.02)
    elif name == "linear_still":
        PREDICATES[name](arrays, scene, max_speed_m_s=0.01)
    else:
        PREDICATES[name](arrays, scene, max_speed_rad_s=0.05)
    assert set(arrays) == set(arrays_before)
    for key, expected in arrays_before.items():
        np.testing.assert_array_equal(arrays[key], expected)
    assert scene == scene_before
