"""运行：.venv/bin/python -m pytest -q -s test_judge.py。

合成 fixture 只输出标签与分布，不预设必须成功。
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from judge import RELEASE_FORCE_N, judge


ROOT = Path(__file__).resolve().parent
FROZEN_JUDGE_SHA256 = "d98194f40fd97a6bdc85d1fd7760b85379466ae622e3411f8b032f9dc5115917"
REQUIRED_ARRAYS = ("time_s", "can_pose", "can_velocity", "contact_offsets", "contact_pairs",
                   "contact_distances_m", "contact_forces")


def episode(x=0.0, tilt_deg=0.0, yaw=0.0, lift=0.05, rest_bottom=0.0):
    """2 秒轨迹：桌面起始、持续抬起、移动、落下，最后 0.8 秒不动。"""
    scene = dict(target_xy_m=[0.0, 0.0], table_z_m=0.0,
                 can_radius_m=0.02995, can_height_m=0.122,
                 robot_geom_ids={11, 12}, can_geom_ids={30, 31})
    t = np.arange(101) * 0.02
    a = np.radians(tilt_deg) / 2
    quat = np.array([np.cos(yaw / 2) * np.cos(a), -np.sin(yaw / 2) * np.sin(a),
                     np.cos(yaw / 2) * np.sin(a), np.sin(yaw / 2) * np.cos(a)])
    pose = np.zeros((len(t), 7))
    pose[:, 0] = -0.2 + (x + 0.2) * np.clip((t - 0.3) / 0.4, 0, 1)
    clearance = lift * np.minimum(np.clip(t / 0.2, 0, 1), np.clip((1.2 - t) / 0.4, 0, 1))
    clearance[t >= 1.2] = rest_bottom
    pose[:, 2] = (clearance + scene["can_height_m"] / 2 * abs(np.cos(2 * a))
                  + scene["can_radius_m"] * abs(np.sin(2 * a)))
    pose[:, 3:] = quat
    pose[0, 2:] = [0.061, 1, 0, 0, 0]  # 任务初态竖立在桌面上。
    arrays = dict(time_s=t, can_pose=pose, can_velocity=np.zeros((len(t), 6)),
                  contact_offsets=np.zeros(len(t) + 1, dtype=int),
                  contact_pairs=np.empty((0, 2), dtype=int),
                  contact_distances_m=np.empty(0), contact_forces=np.empty((0, 6)))
    return arrays, scene


def add_contacts(arrays, frames, pair, distance=-0.001, normal_force=0.10):
    counts = np.zeros(len(arrays["time_s"]), dtype=int)
    counts[frames] = 1
    arrays["contact_offsets"] = np.r_[0, np.cumsum(counts)]
    arrays["contact_pairs"] = np.tile(np.asarray(pair, dtype=int), (int(counts.sum()), 1))
    arrays["contact_distances_m"] = np.full(int(counts.sum()), distance)
    arrays["contact_forces"] = np.zeros((int(counts.sum()), 6))
    arrays["contact_forces"][:, 0] = normal_force


SUCCESS_CASES = [
    ("centered", {}),
    ("off_center", {"x": 0.040}),
    ("arbitrary_yaw", {"yaw": 2.3}),
    ("small_tilt", {"tilt_deg": 5.0}),
    ("exact_inside_boundary", {"x": 0.075 - 0.02995}),
    ("table_tolerance", {"rest_bottom": 0.003}),
    ("exact_lift_clearance", {"lift": 0.020}),
    ("exact_upright_limit", {"tilt_deg": 10.0}),
]


@pytest.mark.parametrize("name,kwargs", SUCCESS_CASES, ids=[c[0] for c in SUCCESS_CASES])
def test_constructed_success(name, kwargs):
    arrays, scene = episode(**kwargs)
    verdict = judge(arrays, scene)
    assert verdict.success, (name, verdict)
    assert all(verdict.conditions.values())


FAILURE_CASES = [
    ("pushed_never_lifted", "lifted"),
    ("outside_target", "inside_target"),
    ("fallen_sideways", "upright"),
    ("still_in_gripper", "released"),
    ("half_outside_edge", "inside_target"),
    ("sliding", "linear_still"),
    ("rolling", "angular_still"),
    ("below_table", "on_table"),
    ("hovering", "on_table"),
    ("only_last_frame_stopped", "linear_still"),
    ("single_lift_spike", "lifted"),
    ("upside_down", "upright"),
    ("penultimate_contact", "released"),
    ("pose_moves_velocity_zero", "linear_still"),
    ("pose_rotates_velocity_zero", "angular_still"),
    ("short_recording", "observed_window"),
    ("sampling_hole", "observed_window"),
    ("initially_airborne", "initial_on_table"),
    ("tilted_edge_overhang", "inside_target"),
    ("deep_penetration", "on_table"),
]


def failure_episode(name):
    kwargs = {
        "pushed_never_lifted": {"lift": 0},
        "outside_target": {"x": 0.080},
        "fallen_sideways": {"tilt_deg": 90},
        "half_outside_edge": {"x": 0.075},
        "below_table": {"rest_bottom": -0.10},
        "hovering": {"rest_bottom": 0.020},
        "single_lift_spike": {"lift": 0},
        "upside_down": {"tilt_deg": 180},
        "tilted_edge_overhang": {"x": 0.043, "tilt_deg": 5},
        "deep_penetration": {"rest_bottom": -0.004},
    }.get(name, {})
    arrays, scene = episode(**kwargs)
    tail = arrays["time_s"] >= 1.4
    if name == "still_in_gripper":
        add_contacts(arrays, np.flatnonzero(tail), [11, 30])
    elif name == "penultimate_contact":
        add_contacts(arrays, [-2], [31, 12])  # 对调 geom 顺序也必须识别。
    elif name in ("sliding", "only_last_frame_stopped"):
        arrays["can_velocity"][tail, 3] = 0.020
        if name == "only_last_frame_stopped":
            arrays["can_velocity"][-1] = 0
    elif name == "rolling":
        arrays["can_velocity"][tail, 0] = 0.20
    elif name == "single_lift_spike":
        arrays["can_pose"][25, 2] += 0.10
    elif name == "pose_moves_velocity_zero":
        arrays["can_pose"][-2, 0] += 0.001
    elif name == "pose_rotates_velocity_zero":
        arrays["can_pose"][-2, 3:] = [np.cos(0.005), 0, 0, np.sin(0.005)]
    elif name == "short_recording":
        for key in ("time_s", "can_pose", "can_velocity"):
            arrays[key] = arrays[key][:20]
        arrays["contact_offsets"] = arrays["contact_offsets"][:21]
    elif name == "sampling_hole":
        arrays["time_s"][10:] += 0.20
    elif name == "initially_airborne":
        arrays["can_pose"][0, 2] += 0.05
    return arrays, scene


@pytest.mark.parametrize("name,condition", FAILURE_CASES, ids=[c[0] for c in FAILURE_CASES])
def test_constructed_failure(name, condition):
    verdict = judge(*failure_episode(name))
    assert not verdict.success, (name, verdict)
    assert not verdict.conditions[condition], (name, verdict)


@pytest.mark.parametrize("distance,normal_force,released", [
    (0.001, 0.0, True),
    (0.001, 0.10, True),
    (np.nextafter(0.0, 1.0), 0.10, True),
    (-0.001, 0.0, True),
    (-0.001, 0.01, True),
    (-0.001, 0.02, True),
    (-0.001, -0.02, True),
    (-0.001, np.nextafter(0.02, 0.0), True),
    (-0.001, np.nextafter(0.02, np.inf), False),
    (-0.001, 0.10, False),
    (-0.001, -0.10, False),
    (0.0, 0.02, True),
    (0.0, 0.10, False),
], ids=["margin_zero_force", "margin_large_force", "positive_distance_boundary",
        "touch_zero_force", "light_touch", "exact_force_limit", "negative_force_limit",
        "just_below_force_limit", "just_above_force_limit", "load_bearing",
        "negative_normal_force", "zero_distance_force_limit", "zero_distance_load"])
def test_released_contact_thresholds(distance, normal_force, released):
    assert RELEASE_FORCE_N == 0.02
    arrays, scene = episode()
    add_contacts(arrays, np.flatnonzero(arrays["time_s"] >= 1.5), [31, 12],
                 distance=distance, normal_force=normal_force)
    arrays["contact_forces"][:, 1:] = 100.0  # 切向力及力矩不进入法向力判据。
    before = {k: arrays[k].copy() for k in REQUIRED_ARRAYS}
    verdict = judge(arrays, scene)
    assert verdict.success is released
    assert verdict.conditions["released"] is released
    assert all(value for key, value in verdict.conditions.items() if key != "released")
    assert verdict.values["tail_max_robot_contact_count"] == 1
    assert verdict.values["tail_robot_contact_fraction"] == 1
    assert verdict.values["tail_max_robot_load_bearing_contact_count"] == (0 if released else 1)
    assert verdict.values["tail_max_robot_normal_force_n"] == abs(normal_force)
    for key in REQUIRED_ARRAYS:
        np.testing.assert_array_equal(arrays[key], before[key])


def test_released_requires_both_criteria_on_same_contact():
    arrays, scene = episode()
    add_contacts(arrays, [-2], [11, 30])
    arrays["contact_offsets"][-2:] = 2
    arrays["contact_pairs"] = np.array([[11, 30], [31, 12]])
    arrays["contact_distances_m"] = np.array([-0.001, 0.001])
    arrays["contact_forces"] = np.zeros((2, 6))
    arrays["contact_forces"][:, 0] = [0.01, -0.10]
    verdict = judge(arrays, scene)
    assert verdict.success
    assert verdict.values["tail_max_robot_contact_count"] == 2
    assert verdict.values["tail_robot_contact_fraction"] == pytest.approx(1 / 26)
    assert verdict.values["tail_max_robot_load_bearing_contact_count"] == 0
    assert verdict.values["tail_max_robot_normal_force_n"] == 0.10
    arrays["contact_distances_m"][:] = 0.0
    arrays["contact_forces"][:, 0] = [0.10, -0.20]
    verdict = judge(arrays, scene)
    assert not verdict.conditions["released"]
    assert verdict.values["tail_max_robot_load_bearing_contact_count"] == 2
    assert verdict.values["tail_max_robot_normal_force_n"] == 0.20


def test_released_ignores_contacts_before_tail():
    arrays, scene = episode()
    add_contacts(arrays, [50], [11, 30], normal_force=100.0)
    verdict = judge(arrays, scene)
    assert verdict.success
    assert verdict.values["tail_max_robot_contact_count"] == 0
    assert verdict.values["tail_robot_contact_fraction"] == 0
    assert verdict.values["tail_max_robot_load_bearing_contact_count"] == 0
    assert verdict.values["tail_max_robot_normal_force_n"] == 0


@pytest.mark.parametrize("index,limit,condition", [
    (3, 0.005, "linear_still"), (0, 0.050, "angular_still")])
def test_speed_thresholds(index, limit, condition):
    arrays, scene = episode()
    arrays["can_velocity"][-30:, index] = limit
    assert judge(arrays, scene).success
    arrays["can_velocity"][-30:, index] = limit + 1e-6
    assert not judge(arrays, scene).conditions[condition]


def test_geometry_boundaries():
    for kwargs, condition in [({"x": 0.075 - 0.02995 + 1e-6}, "inside_target"),
                              ({"rest_bottom": 0.003001}, "on_table"),
                              ({"tilt_deg": 10.001}, "upright"),
                              ({"lift": 0.019999}, "lifted")]:
        assert not judge(*episode(**kwargs)).conditions[condition]


def test_lift_duration_boundaries():
    arrays, scene = episode(lift=0)
    arrays["can_pose"][10:16, 2] += 0.020  # 六样本首尾 0.10 s。
    assert judge(arrays, scene).success
    arrays["can_pose"][15, 2] -= 0.020  # 五样本首尾只有 0.08 s。
    assert not judge(arrays, scene).conditions["lifted"]


def test_robot_independence_quaternion_sign_and_no_mutation():
    arrays, scene = episode(yaw=1.4)
    scene.update(target_xy_m=[0.7, -0.3], table_z_m=0.4,
                 robot_geom_ids={811, 812}, can_geom_ids={930, 931})
    arrays["can_pose"][:, :3] += [0.7, -0.3, 0.4]
    arrays["can_pose"][::2, 3:] *= -1
    add_contacts(arrays, list(range(101)), [7, 930])  # 桌面与罐接触不算机器人接触。
    arrays.update(phase_id=np.array([np.nan]), tcp_target_m="禁止依赖",
                  ik_residual=np.array([np.inf]), finger_contact_count="禁止依赖")
    before = {k: arrays[k].copy() for k in REQUIRED_ARRAYS}
    assert judge(arrays, scene).success
    for k in REQUIRED_ARRAYS:
        np.testing.assert_array_equal(arrays[k], before[k])
    add_contacts(arrays, [-1], [931, 812])
    assert not judge(arrays, scene).conditions["released"]


def test_changed_can_dimensions():
    arrays, scene = episode(x=0.047)
    scene.update(can_radius_m=0.025, can_height_m=0.100)
    arrays["can_pose"][:, 2] -= 0.011
    assert judge(arrays, scene).success


INVALID_CASES = ["missing_velocity", "missing_contacts", "missing_robot_ids", "nan_pose",
                 "inf_velocity", "zero_quaternion", "wrong_pose_shape", "repeated_time",
                 "offset_end", "offset_decreasing", "offset_unsigned_decreasing",
                 "float_contact_ids", "overlapping_geom_sets", "empty_robot_set",
                 "negative_geom_id", "negative_height", "nan_target",
                 "missing_contact_distances", "missing_contact_forces", "missing_both_contact_arrays",
                 "wrong_contact_distances_shape", "wrong_contact_forces_shape",
                 "contact_distances_length_mismatch", "contact_forces_length_mismatch",
                 "nan_contact_distance", "inf_contact_force"]


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_input_is_explicit(name):
    arrays, scene = episode()
    if name == "missing_velocity":
        del arrays["can_velocity"]
    elif name == "missing_contacts":
        del arrays["contact_pairs"]
    elif name in ("missing_contact_distances", "missing_both_contact_arrays"):
        del arrays["contact_distances_m"]
        if name == "missing_both_contact_arrays":
            del arrays["contact_forces"]
    elif name == "missing_contact_forces":
        del arrays["contact_forces"]
    elif name in ("wrong_contact_distances_shape", "wrong_contact_forces_shape",
                  "contact_distances_length_mismatch", "contact_forces_length_mismatch",
                  "nan_contact_distance", "inf_contact_force"):
        add_contacts(arrays, [-1], [11, 30])
        if name == "wrong_contact_distances_shape":
            arrays["contact_distances_m"] = arrays["contact_distances_m"][:, None]
        elif name == "wrong_contact_forces_shape":
            arrays["contact_forces"] = arrays["contact_forces"][:, :5]
        elif name == "contact_distances_length_mismatch":
            arrays["contact_distances_m"] = np.empty(0)
        elif name == "contact_forces_length_mismatch":
            arrays["contact_forces"] = np.empty((0, 6))
        elif name == "nan_contact_distance":
            arrays["contact_distances_m"][0] = np.nan
        elif name == "inf_contact_force":
            arrays["contact_forces"][0, 0] = np.inf
    elif name == "missing_robot_ids":
        del scene["robot_geom_ids"]
    elif name == "nan_pose":
        arrays["can_pose"][4, 0] = np.nan
    elif name == "inf_velocity":
        arrays["can_velocity"][4, 0] = np.inf
    elif name == "zero_quaternion":
        arrays["can_pose"][4, 3:] = 0
    elif name == "wrong_pose_shape":
        arrays["can_pose"] = arrays["can_pose"][:, :6]
    elif name == "repeated_time":
        arrays["time_s"][4] = arrays["time_s"][3]
    elif name == "offset_end":
        arrays["contact_offsets"][-1] = 1
    elif name in ("offset_decreasing", "offset_unsigned_decreasing"):
        arrays["contact_offsets"][4] = 1
        if name == "offset_unsigned_decreasing":
            arrays["contact_offsets"] = arrays["contact_offsets"].astype(np.uint64)
    elif name == "float_contact_ids":
        arrays["contact_pairs"] = arrays["contact_pairs"].astype(float)
    elif name == "overlapping_geom_sets":
        scene["robot_geom_ids"] = {11, 30}
    elif name == "empty_robot_set":
        scene["robot_geom_ids"] = set()
    elif name == "negative_geom_id":
        scene["can_geom_ids"] = {-1}
    elif name == "negative_height":
        scene["can_height_m"] = -1
    elif name == "nan_target":
        scene["target_xy_m"][0] = np.nan
    with pytest.raises(ValueError):
        judge(arrays, scene)


SYNTHETIC_COUNT = 200


def synthetic_episode(seed):
    """按 seed 确定性生成合成轨迹：seed % 10 轮换成功与九类失败构造。"""
    rng = np.random.default_rng(seed)
    kind = seed % 10
    base = dict(yaw=rng.uniform(-np.pi, np.pi), tilt_deg=rng.uniform(0.0, 6.0),
                lift=rng.uniform(0.025, 0.09), rest_bottom=rng.uniform(-0.002, 0.002))
    if kind == 0:  # 成功构造：目标内、竖直、落稳
        arrays, scene = episode(x=rng.uniform(-0.02, 0.02), **base)
    elif kind == 1:  # lifted 失败：只推动，从未离桌
        arrays, scene = episode(x=rng.uniform(-0.02, 0.02), **{**base, "lift": 0.0})
    elif kind == 2:  # inside_target 失败：落在目标圆外
        sign = rng.choice([-1.0, 1.0])
        arrays, scene = episode(x=sign * rng.uniform(0.08, 0.12), **base)
    elif kind == 3:  # upright 失败：超过倾角阈值或侧倒/倒立
        tilt = (rng.uniform(12.0, 35.0) if rng.random() < 0.5
                else rng.choice([90.0, 180.0]))
        arrays, scene = episode(**{**base, "tilt_deg": tilt})
    elif kind == 4:  # released 失败：末窗仍夹持
        arrays, scene = episode(**base)
        pair = rng.choice([[11, 30], [30, 12], [12, 31]])
        add_contacts(arrays, np.flatnonzero(arrays["time_s"] >= 1.4), pair,
                     distance=-0.001, normal_force=rng.uniform(0.05, 0.30))
    elif kind == 5:  # linear_still 失败：末窗仍在滑动
        arrays, scene = episode(**base)
        tail = arrays["time_s"] >= 1.4
        arrays["can_velocity"][tail, int(rng.integers(3, 5))] = (
            rng.choice([-1.0, 1.0]) * rng.uniform(0.02, 0.10))
    elif kind == 6:  # angular_still 失败：末窗仍在转动
        arrays, scene = episode(**base)
        tail = arrays["time_s"] >= 1.4
        arrays["can_velocity"][tail, int(rng.integers(0, 3))] = (
            rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.50))
    elif kind == 7:  # on_table 失败：悬空或陷入桌面
        rest_bottom = rng.choice([-1.0, 1.0]) * rng.uniform(0.01, 0.03)
        arrays, scene = episode(**{**base, "rest_bottom": rest_bottom})
    elif kind == 8:  # initial_on_table 失败：首帧已在空中
        arrays, scene = episode(**base)
        arrays["can_pose"][0, 2] += rng.uniform(0.02, 0.08)
    else:  # observed_window 失败：短记录或采样空洞
        arrays, scene = episode(**base)
        if rng.random() < 0.5:
            short = 20
            for key in ("time_s", "can_pose", "can_velocity"):
                arrays[key] = arrays[key][:short]
            arrays["contact_offsets"] = arrays["contact_offsets"][:short + 1]
        else:
            arrays["time_s"][10:] += rng.uniform(0.06, 0.20)
    return arrays, scene


def evaluate_clean():
    """确定性生成 200 条合成 fixture 并运行判定器，不依赖外部数据。"""
    results = []
    for seed in range(SYNTHETIC_COUNT):
        arrays, scene = synthetic_episode(seed)
        results.append((seed, judge(arrays, scene)))
    return results


def format_clean_results(results):
    verdicts = [v for _, v in results]
    successes = sum(v.success for v in verdicts)
    lines = [f"真实示范成功率：{successes}/{len(results)} = {successes / len(results):.2%}",
             "", "| 条件 | 通过 / 总数 | 失败 seed |", "|---|---:|---|"]
    for condition in verdicts[0].conditions:
        failed = [s for s, v in results if not v.conditions[condition]]
        lines.append(f"| `{condition}` | {len(results) - len(failed)}/{len(results)} | {failed or '无'} |")
    lines += ["", "每项先在单条轨迹内计算，以下为 200 条轨迹间的分布；分位数用 numpy 线性插值。",
              "", "| 数值（单位见字段后缀） | 最小 | P05 | P50 | P95 | 最大 | 均值 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key in verdicts[0].values:
        values = np.array([v.values[key] for v in verdicts])
        stats = list(np.quantile(values, [0, 0.05, 0.5, 0.95, 1])) + [np.mean(values)]
        lines.append(f"| `{key}` | " + " | ".join(f"{x:.8g}" for x in stats) + " |")
    return "\n".join(lines)


def test_clean_demonstrations():
    results = evaluate_clean()
    assert len(results) == SYNTHETIC_COUNT == 200
    seeds = [seed for seed, _ in results]
    assert len(set(seeds)) == len(seeds)
    verdicts = [verdict for _, verdict in results]
    assert all(isinstance(v.success, bool) and
               np.isfinite(list(v.values.values())).all() for v in verdicts)
    for condition in verdicts[0].conditions:
        assert any(v.conditions[condition] for v in verdicts), condition
        assert any(not v.conditions[condition] for v in verdicts), condition
    repeated = evaluate_clean()
    assert [(s, v.success, v.conditions, v.values) for s, v in repeated] == \
        [(s, v.success, v.conditions, v.values) for s, v in results]
    print("\n" + format_clean_results(results))
    # 有意不要求 success == True：fixture 混合成功与失败构造。


def test_frozen_judge_hash():
    digest, name = (ROOT / "FROZEN.sha256").read_text().split()
    assert name == "judge.py"
    actual = hashlib.sha256((ROOT / "judge.py").read_bytes()).hexdigest()
    assert actual == digest == FROZEN_JUDGE_SHA256
