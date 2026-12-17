"""门开启判定；单位 m、s、rad。

episode_arrays: time_s(N), door_angle_rad(N), door_angular_velocity_rad_s(N),
contact_offsets(N+1), contact_pairs(M,2), contact_distances_m(M),
contact_forces(M,6，接触坐标系，第一维为法向力 N)。不读取专家控制量。
scene: robot_geom_ids, door_geom_ids；geom 集合须由调用方按模型归属完整提供。
格式错误抛 ValueError，物理条件不满足返回失败 Verdict。函数不修改输入。
"""

from dataclasses import dataclass
import numpy as np


OPEN_ANGLE_RAD = 0.30  # 门至少打开 0.30 rad（约 17.2°）；铰链上限为 0.40 rad。
INITIAL_CLOSED_TOL_RAD = 0.01  # 初始角接近 0；容纳编译/求解器数值噪声。
SETTLE_DURATION_S = 0.500  # 末尾连续半秒保持开启且松手。
MAX_SAMPLE_GAP_S = 0.050  # 至少 20 Hz；长观测空洞不能证明连续稳定。
ANGULAR_SPEED_RAD_S = 0.050  # 约 2.86°/s，拒绝继续转动或明显回摆。
RELEASE_FORCE_N = 0.020  # 忽略轻贴残余力；超过则视为机器人仍施力。
EPS = 1e-12  # 仅用于浮点比较，非物理容差。


@dataclass(frozen=True)
class Verdict:
    success: bool
    conditions: dict[str, bool]
    values: dict[str, float]


def _arrays(episode_arrays, scene):
    try:
        t = np.asarray(episode_arrays["time_s"], dtype=float)
        angle = np.asarray(episode_arrays["door_angle_rad"], dtype=float)
        velocity = np.asarray(episode_arrays["door_angular_velocity_rad_s"], dtype=float)
        offsets = np.asarray(episode_arrays["contact_offsets"])
        pairs = np.asarray(episode_arrays["contact_pairs"])
        distances = np.asarray(episode_arrays["contact_distances_m"], dtype=float)
        forces = np.asarray(episode_arrays["contact_forces"], dtype=float)
        robots = np.asarray(sorted(scene["robot_geom_ids"]))
        doors = np.asarray(sorted(scene["door_geom_ids"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc
    return t, angle, velocity, offsets, pairs, distances, forces, robots, doors


def _validate(t, angle, velocity, offsets, pairs, distances, forces, robots, doors):
    n = t.size
    if (
        t.shape != (n,) or n < 2 or angle.shape != (n,) or velocity.shape != (n,)
        or offsets.shape != (n + 1,) or pairs.ndim != 2 or pairs.shape[1] != 2
        or distances.shape != (len(pairs),) or forces.shape != (len(pairs), 6)
    ):
        raise ValueError("数组形状错误；至少需要两个状态")
    valid_contact = (
        all(np.issubdtype(a.dtype, np.integer) for a in (offsets, pairs, robots, doors))
        and robots.ndim == 1 and doors.ndim == 1 and robots.size > 0 and doors.size > 0
        and not np.any(offsets < 0) and not np.any(pairs < 0)
        and not np.any(robots < 0) and not np.any(doors < 0)
        and np.intersect1d(robots, doors).size == 0
        and offsets[0] == 0 and offsets[-1] == len(pairs)
        and not np.any(offsets[1:] < offsets[:-1])
    )
    if not valid_contact:
        raise ValueError("接触索引或 geom ID 集合无效；缺少接触信息不能视作已释放")
    if (
        not all(np.isfinite(a).all() for a in (t, angle, velocity, distances, forces))
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("状态必须有限，时间须严格递增")


def judge(episode_arrays, scene) -> Verdict:
    """成功当且仅当所有 conditions 为真；values 提供各条件的审查量。"""
    t, angle, velocity, offsets, pairs, distances, forces, robots, doors = _arrays(
        episode_arrays, scene
    )
    _validate(t, angle, velocity, offsets, pairs, distances, forces, robots, doors)
    dt = np.diff(t)
    start = max(0, int(np.searchsorted(t, t[-1] - SETTLE_DURATION_S, side="right")) - 1)
    tail = slice(start, None)
    step_speed = np.abs(np.diff(angle) / dt)
    robot_door = (
        (np.isin(pairs[:, 0], robots) & np.isin(pairs[:, 1], doors))
        | (np.isin(pairs[:, 1], robots) & np.isin(pairs[:, 0], doors))
    )
    counts = np.r_[0, np.cumsum(robot_door)]
    contacts = np.diff(counts[offsets])[tail]
    normal_force = np.abs(forces[:, 0])
    load_bearing = robot_door & (distances <= 0) & (normal_force > RELEASE_FORCE_N)
    load_counts = np.r_[0, np.cumsum(load_bearing)]
    load_contacts = np.diff(load_counts[offsets])[tail]
    tail_forces = normal_force[offsets[start]:][robot_door[offsets[start]:]]
    v = {
        "episode_duration_s": float(t[-1] - t[0]),
        "max_sample_gap_s": float(np.max(dt)),
        "settle_window_duration_s": float(t[-1] - t[start]),
        "initial_angle_rad": float(angle[0]),
        "max_angle_rad": float(np.max(angle)),
        "tail_min_angle_rad": float(np.min(angle[tail])),
        "tail_max_angle_rad": float(np.max(angle[tail])),
        "tail_max_angular_speed_rad_s": float(np.max(np.abs(velocity[tail]))),
        "tail_max_angle_step_speed_rad_s": float(
            np.max(step_speed[start:], initial=0.0)
        ),
        "tail_max_robot_contact_count": float(np.max(contacts)),
        "tail_robot_contact_fraction": float(np.mean(contacts > 0)),
        "tail_max_robot_load_bearing_contact_count": float(np.max(load_contacts)),
        "tail_max_robot_normal_force_n": float(np.max(tail_forces, initial=0.0)),
    }
    c = {
        "initial_closed": abs(v["initial_angle_rad"]) <= INITIAL_CLOSED_TOL_RAD + EPS,
        "observed_window": v["settle_window_duration_s"] >= SETTLE_DURATION_S - EPS
                           and v["max_sample_gap_s"] <= MAX_SAMPLE_GAP_S + EPS,
        "opened": v["max_angle_rad"] >= OPEN_ANGLE_RAD - EPS,
        "held_open": v["tail_min_angle_rad"] >= OPEN_ANGLE_RAD - EPS,
        "angular_still": max(v["tail_max_angular_speed_rad_s"],
                             v["tail_max_angle_step_speed_rad_s"])
                         <= ANGULAR_SPEED_RAD_S + EPS,
        "released": v["tail_max_robot_load_bearing_contact_count"] == 0,
    }
    return Verdict(success=all(c.values()), conditions=c, values=v)
