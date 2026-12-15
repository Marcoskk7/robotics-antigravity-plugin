"""机器人无关的抓罐放置判定；单位 m、s、rad，四元数 wxyz。

episode_arrays: time_s(N), can_pose(N,7), can_velocity(N,6，角在前),
contact_offsets(N+1), contact_pairs(M,2), contact_distances_m(M),
contact_forces(M,6，接触坐标系，第一维为法向力 N)。不读取专家控制量。
scene: target_xy_m(2), table_z_m, can_radius_m, can_height_m,
robot_geom_ids, can_geom_ids；geom 集合须由调用方按模型归属完整提供。
格式错误抛 ValueError，物理条件不满足返回失败 Verdict。函数不修改输入。
"""

from dataclasses import dataclass
import numpy as np


# 固定阈值；物体/场景几何通过 scene 传入，换机器人无需改判定逻辑。
TARGET_RADIUS = 0.075  # 任务给定的目标圆半径。
TABLE_TOL_M = 0.003  # 容纳近似罐尺寸、接触软化及毫米级落稳误差。
UPRIGHT_DEG = 10.0  # 顶面向上；容许小倾斜，拒绝倒罐和倒立。
LIFT_CLEARANCE_M = 0.020  # 整个罐底离桌 2 cm，排除推移及轻微颠簸。
LIFT_DURATION_S = 0.100  # 连续离桌 0.1 s，单帧高度尖峰不算抬起。
SETTLE_DURATION_S = 0.500  # 末尾连续半秒均满足放置条件。
MAX_SAMPLE_GAP_S = 0.050  # 至少 20 Hz；长观测空洞不能证明连续稳定。
LINEAR_SPEED_M_S = 0.005  # 5 mm/s，静置接触数值噪声与明显滑动的分界。
ANGULAR_SPEED_RAD_S = 0.050  # 约 2.86 度/s，拒绝滚动或持续转动。
RELEASE_FORCE_N = 0.020  # 约为 38.7 g 罐重 0.38 N 的 5%，忽略轻贴残余力。
EPS = 1e-12  # 仅用于浮点比较，非物理容差。


@dataclass(frozen=True)
class Verdict:
    success: bool
    conditions: dict[str, bool]
    values: dict[str, float]


def _longest_run(t, mask):
    """连续真样本首尾之间的最长已观测时长，不外推采样间隔。"""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return float(np.max(t[ends] - t[starts], initial=0.0))


def judge(episode_arrays, scene) -> Verdict:
    """成功当且仅当所有 conditions 为真；values 提供各条件的审查量。"""
    try:
        t = np.asarray(episode_arrays["time_s"], dtype=float)
        pose = np.asarray(episode_arrays["can_pose"], dtype=float)
        vel = np.asarray(episode_arrays["can_velocity"], dtype=float)
        offsets = np.asarray(episode_arrays["contact_offsets"])
        pairs = np.asarray(episode_arrays["contact_pairs"])
        contact_distances = np.asarray(episode_arrays["contact_distances_m"], dtype=float)
        contact_forces = np.asarray(episode_arrays["contact_forces"], dtype=float)
        target = np.asarray(scene["target_xy_m"], dtype=float)
        table, radius, height = (float(scene[k]) for k in
                                 ("table_z_m", "can_radius_m", "can_height_m"))
        robots = np.asarray(sorted(scene["robot_geom_ids"]))
        cans = np.asarray(sorted(scene["can_geom_ids"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc
    n = t.size
    if (t.shape != (n,) or n < 2 or pose.shape != (n, 7) or vel.shape != (n, 6)
            or offsets.shape != (n + 1,) or pairs.ndim != 2 or pairs.shape[1] != 2
            or contact_distances.shape != (len(pairs),)
            or contact_forces.shape != (len(pairs), 6)
            or target.shape != (2,)):
        raise ValueError("数组形状错误；至少需要两个状态")
    if (not all(np.isfinite(a).all() for a in
                (t, pose, vel, target, contact_distances, contact_forces))
            or not np.isfinite([table, radius, height]).all()
            or radius <= 0 or height <= 0 or not np.all(np.diff(t) > 0)):
        raise ValueError("状态必须有限，尺寸须为正，时间须严格递增")
    if (not all(np.issubdtype(a.dtype, np.integer) for a in
                (offsets, pairs, robots, cans))
            or robots.ndim != 1 or cans.ndim != 1 or not robots.size or not cans.size
            or any(np.any(a < 0) for a in (pairs, robots, cans))
            or np.intersect1d(robots, cans).size or offsets[0] != 0
            or offsets[-1] != len(pairs) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("接触索引或 geom ID 集合无效；缺少接触信息不能视作已释放")
    quat = pose[:, 3:]
    norm = np.linalg.norm(quat, axis=1)
    if np.any(np.abs(norm - 1.0) > 1e-3):
        raise ValueError("四元数必须接近单位 wxyz（范数误差不超过 1e-3）")
    quat = quat / norm[:, None]
    # 局部 +z 轴的世界 z 分量；不取绝对值，因此倒立不能通过 upright。
    axis_z = np.clip(1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1, 1)
    sin_tilt = np.sqrt(np.maximum(0, 1 - axis_z ** 2))
    tilt = np.degrees(np.arccos(axis_z))
    # 将罐近似为以位姿原点为中心的圆柱，计算最低点而非只用中心高度。
    bottom = pose[:, 2] - table - height / 2 * np.abs(axis_z) - radius * sin_tilt
    distance = np.linalg.norm(pose[:, :2] - target, axis=1)
    # 保守投影包络：半轴在水平面的偏移 + 半径；保证整个罐投影在圆内。
    margin = TARGET_RADIUS - distance - radius - height / 2 * sin_tilt
    # 含截止点前最近样本；实际末窗长度 >= 0.5 s，最多多检查一个间隔。
    start = max(0, int(np.searchsorted(t, t[-1] - SETTLE_DURATION_S, side="right")) - 1)
    tail = slice(start, None)
    lift_mask = (bottom >= LIFT_CLEARANCE_M - EPS) & (t < t[start])
    lift_duration = _longest_run(t, lift_mask)
    dt = np.diff(t)
    center_speed = np.linalg.norm(np.diff(pose[:, :3], axis=0), axis=1) / dt
    dots = np.clip(np.abs(np.sum(quat[:-1] * quat[1:], axis=1)), 0, 1)
    rotation_speed = 2 * np.arccos(dots) / dt  # q 与 -q 表示同一姿态。
    robot_can = ((np.isin(pairs[:, 0], robots) & np.isin(pairs[:, 1], cans))
                 | (np.isin(pairs[:, 1], robots) & np.isin(pairs[:, 0], cans)))
    cumulative = np.r_[0, np.cumsum(robot_can)]
    contacts = np.diff(cumulative[offsets])[tail]
    # mj_contactForce 返回接触坐标系力；只用法向分量，正距离 margin 近接不承载。
    normal_force = np.abs(contact_forces[:, 0])
    load_bearing = robot_can & (contact_distances <= 0) & (normal_force > RELEASE_FORCE_N)
    load_cumulative = np.r_[0, np.cumsum(load_bearing)]
    load_contacts = np.diff(load_cumulative[offsets])[tail]
    tail_robot_forces = normal_force[offsets[start]:][robot_can[offsets[start]:]]
    v = {
        "episode_duration_s": float(t[-1] - t[0]),
        "max_sample_gap_s": float(np.max(dt)),
        "settle_window_duration_s": float(t[-1] - t[start]),
        "initial_bottom_clearance_m": float(bottom[0]),
        "initial_tilt_deg": float(tilt[0]),
        "max_bottom_clearance_m": float(np.max(bottom)),
        "lift_longest_duration_s": lift_duration,
        "tail_max_target_distance_m": float(np.max(distance[tail])),
        "tail_min_target_margin_m": float(np.min(margin[tail])),
        "tail_max_tilt_deg": float(np.max(tilt[tail])),
        "tail_min_bottom_clearance_m": float(np.min(bottom[tail])),
        "tail_max_bottom_clearance_m": float(np.max(bottom[tail])),
        "tail_max_linear_speed_m_s": float(np.max(np.linalg.norm(vel[tail, 3:], axis=1))),
        "tail_max_center_step_speed_m_s": float(np.max(center_speed[start:])),
        "tail_max_angular_speed_rad_s": float(np.max(np.linalg.norm(vel[tail, :3], axis=1))),
        "tail_max_orientation_step_speed_rad_s": float(np.max(rotation_speed[start:])),
        "tail_max_robot_contact_count": float(np.max(contacts)),
        "tail_robot_contact_fraction": float(np.mean(contacts > 0)),
        "tail_max_robot_load_bearing_contact_count": float(np.max(load_contacts)),
        "tail_max_robot_normal_force_n": float(np.max(tail_robot_forces, initial=0.0)),
    }
    c = {
        "initial_on_table": abs(v["initial_bottom_clearance_m"]) <= TABLE_TOL_M + EPS
                            and v["initial_tilt_deg"] <= UPRIGHT_DEG + EPS,
        "observed_window": v["settle_window_duration_s"] >= SETTLE_DURATION_S - EPS
                           and v["max_sample_gap_s"] <= MAX_SAMPLE_GAP_S + EPS,
        "lifted": lift_duration >= LIFT_DURATION_S - EPS,
        "inside_target": v["tail_min_target_margin_m"] >= -EPS,
        "upright": v["tail_max_tilt_deg"] <= UPRIGHT_DEG + EPS,
        "on_table": max(abs(v["tail_min_bottom_clearance_m"]),
                        abs(v["tail_max_bottom_clearance_m"])) <= TABLE_TOL_M + EPS,
        "linear_still": max(v["tail_max_linear_speed_m_s"],
                            v["tail_max_center_step_speed_m_s"]) <= LINEAR_SPEED_M_S + EPS,
        "angular_still": max(v["tail_max_angular_speed_rad_s"],
                             v["tail_max_orientation_step_speed_rad_s"]) <= ANGULAR_SPEED_RAD_S + EPS,
        "released": v["tail_max_robot_load_bearing_contact_count"] == 0,
    }
    return Verdict(success=all(c.values()), conditions=c, values=v)
