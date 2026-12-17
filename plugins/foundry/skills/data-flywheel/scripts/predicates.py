"""成功判定谓词库（草稿，待用户逐项审核）。

全部候选谓词均已实现：`contact` 由用户编写，其余四个为 agent 起草，
仍需用户审核/改写后才可作为正式判定器依据。约定见 references/predicates.md。
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Mapping

import numpy as np

EpisodeArrays = Mapping[str, np.ndarray]
Scene = Mapping[str, Any]
Predicate = Callable[..., bool]
EPS = 1e-12

def _parse_geom_ids(value: Collection[int], name:str) -> np.ndarray:
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{name} 必须是 geom ID 的集合") from exc
    if not items or any(
        isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
        for item in items
    ):
        raise ValueError(f"{name} 必须是非空的整数集合")
    ids = np.asarray(items, dtype=np.int64)
    if np.any(ids < 0):
        raise ValueError(f"{name} 不能包含负数 geom ID")
    return np.unique(ids)

def _longest_run_duration(time_s: np.ndarray, mask: np.ndarray) -> float:
    """返回 mask 中连续 True 段的最长首尾时间差（秒），无法外推。"""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    if starts.size == 0:
        return 0.0
    return float(np.max(time_s[ends] - time_s[starts]))

QUATERNION_NORM_TOL = 1e-3


def _first_present(mapping: Mapping[str, Any], names: tuple[str, ...], label: str) -> Any:
    try:
        for name in names:
            if name in mapping:
                return mapping[name]
    except TypeError as exc:
        raise ValueError(f"{label} 无法从映射读取") from exc
    raise ValueError(f"缺少字段 {label}")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _parse_min_duration(value: Any) -> float:
    duration = _finite_float(value, "min_duration_s")
    if duration < 0:
        raise ValueError("min_duration_s 不能为负")
    return duration


def _scene_number(
    scene: Scene, names: tuple[str, ...], label: str, *, positive: bool = False
) -> float:
    value = _finite_float(_first_present(scene, names, label), label)
    if positive and value <= 0:
        raise ValueError(f"{label} 必须为正数")
    return value


def _scene_xy(scene: Scene, names: tuple[str, ...], label: str) -> np.ndarray:
    raw = _first_present(scene, names, label)
    try:
        xy = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 必须是有限的二维坐标") from exc
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError(f"{label} 必须是有限的二维坐标")
    return xy


def _load_pose(episode_arrays: EpisodeArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        time_s = np.asarray(episode_arrays["time_s"], dtype=float)
        pose = np.asarray(
            _first_present(episode_arrays, ("can_pose", "object_pose"), "can_pose/object_pose"),
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc
    n = time_s.size
    if n < 2 or time_s.shape != (n,) or pose.shape != (n, 7):
        raise ValueError("数组形状错误；至少需要两个状态且位姿为 (N, 7)")
    if not np.isfinite(time_s).all() or not np.isfinite(pose).all():
        raise ValueError("时间与位姿必须有限")
    if not np.all(np.diff(time_s) > 0):
        raise ValueError("时间须严格递增")
    quaternion = pose[:, 3:]
    norm = np.linalg.norm(quaternion, axis=1)
    if np.any(np.abs(norm - 1.0) > QUATERNION_NORM_TOL):
        raise ValueError("四元数必须接近单位 wxyz（范数误差不超过 1e-3）")
    return time_s, pose[:, :3], quaternion / norm[:, None]


def _object_geometry(scene: Scene) -> tuple[float, float]:
    radius = _scene_number(
        scene, ("can_radius_m", "object_radius_m"), "物体半径", positive=True
    )
    height = _scene_number(
        scene, ("can_height_m", "object_height_m"), "物体高度", positive=True
    )
    return radius, height


def _cylinder_axes(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis_z = np.clip(
        1.0 - 2.0 * (quaternion[:, 1] ** 2 + quaternion[:, 2] ** 2), -1.0, 1.0
    )
    sin_tilt = np.sqrt(np.maximum(0.0, 1.0 - axis_z * axis_z))
    return np.abs(axis_z), sin_tilt


def _sustained(time_s: np.ndarray, mask: np.ndarray, min_duration_s: float) -> bool:
    if not mask.any():
        return False
    return bool(_longest_run_duration(time_s, mask) >= min_duration_s - EPS)


def lifted(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    clearance_m: float,
    min_duration_s: float = 0.0,
) -> bool:
    """物体是否在整个轨迹中连续一段时间离支撑面至少 clearance_m。

    状态字段：
    - `time_s` (N,)：严格递增，至少 2 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz；
      假设原点位于圆柱几何中心。
    - `scene`：`table_z_m`，物体尺寸 `can_radius_m`/`object_radius_m` 与
      `can_height_m`/`object_height_m`（正数）。

    边界约定：
    - 物体按圆柱近似；每帧最低点高度为
      `z - table_z_m - (height/2) * |axis_z| - radius * sin(tilt)`，其中 `axis_z`
      为物体局部 +z 轴的世界 z 分量；包含倾斜与倒立外形，不要求保持直立。
    - `bottom >= clearance_m - EPS` 的连续满足时长为连续帧首尾时间差，满足
      `>= min_duration_s - EPS` 即通过；整段轨迹任一处连续满足均可，不限末尾，
      不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/尺寸/阈值非法或非有限值抛
      `ValueError`；不修改输入；`clearance_m` 与 `min_duration_s` 不能为负。
    """
    clearance = _finite_float(clearance_m, "clearance_m")
    if clearance < 0:
        raise ValueError("clearance_m 不能为负")
    duration = _parse_min_duration(min_duration_s)
    time_s, center, quaternion = _load_pose(episode_arrays)
    table_z = _scene_number(scene, ("table_z_m",), "table_z_m")
    radius, height = _object_geometry(scene)
    axis_z, sin_tilt = _cylinder_axes(quaternion)
    bottom = center[:, 2] - table_z - height / 2.0 * axis_z - radius * sin_tilt
    return _sustained(time_s, bottom >= clearance - EPS, duration)


def in_region(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    region_radius_m: float,
    min_duration_s: float = 0.0,
) -> bool:
    """物体中心点是否在目标圆内连续满足至少 min_duration_s。

    状态字段：
    - `time_s` (N,)：严格递增，至少 2 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：只用世界系 xy；四元数仍校验
      wxyz 接近单位范数但不参与判定。
    - `scene`：`target_xy_m`（2,）。

    边界约定：
    - 圆形区域中心取 `scene["target_xy_m"]`，半径由参数 `region_radius_m` 给出
      （必须为正数；不读取 `scene["target_radius_m"]`）；只看物体位姿原点在水平面
      的投影，不考虑物体尺寸或倾斜，完整包络见 `inside`。
    - 距离 `<= region_radius_m + EPS` 的连续满足时长为连续帧首尾时间差，满足
      `>= min_duration_s - EPS` 即通过；整段轨迹任一处（含 t=0）均可，不限末尾，
      不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/阈值非法或非有限值抛
      `ValueError`；不修改输入；`region_radius_m` 必须为正且 `min_duration_s`
      不能为负。
    """
    radius = _finite_float(region_radius_m, "region_radius_m")
    if radius <= 0:
        raise ValueError("region_radius_m 必须为正数")
    duration = _parse_min_duration(min_duration_s)
    time_s, center, _quaternion = _load_pose(episode_arrays)
    target_xy = _scene_xy(scene, ("target_xy_m",), "target_xy_m")
    distance = np.linalg.norm(center[:, :2] - target_xy, axis=1)
    return _sustained(time_s, distance <= radius + EPS, duration)


def inside(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    boundary_margin_m: float = 0.0,
    min_duration_s: float = 0.0,
) -> bool:
    """物体按倾斜圆柱近似是否整体位于目标圆内并保留边距。

    状态字段：
    - `time_s` (N,)：严格递增，至少 2 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz；
      原点为圆柱中心。
    - `scene`：`target_xy_m`、`target_radius_m`（或 `region_radius_m`，必须为正），
      物体尺寸 `can_radius_m`/`object_radius_m` 与
      `can_height_m`/`object_height_m`（正数）。

    边界约定：
    - `in_region` 只看中心点；`inside` 要求整个圆柱的水平投影都落在圆内。投影
      保守包络半径为 `radius + (height/2) * sin(tilt)`，`tilt` 由 wxyz 四元数
      计算；不单独拒绝倾斜或倒立（是否直立由其他判据负责）。
    - `boundary_margin_m` 为向圆内收缩的非负安全边距；通过条件为
      `distance + projected_radius <= target_radius_m - boundary_margin_m + EPS`。
    - 连续满足时长取连续帧首尾时间差，满足 `>= min_duration_s - EPS` 即通过；
      整段轨迹任一处均可，不限末尾，不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/几何/阈值非法或非有限值抛
      `ValueError`；不修改输入；`boundary_margin_m` 与 `min_duration_s` 不能为负。
    """
    margin = _finite_float(boundary_margin_m, "boundary_margin_m")
    if margin < 0:
        raise ValueError("boundary_margin_m 不能为负")
    duration = _parse_min_duration(min_duration_s)
    time_s, center, quaternion = _load_pose(episode_arrays)
    target_xy = _scene_xy(scene, ("target_xy_m",), "target_xy_m")
    target_radius = _scene_number(
        scene, ("target_radius_m", "region_radius_m"), "目标半径", positive=True
    )
    radius, height = _object_geometry(scene)
    _axis_z, sin_tilt = _cylinder_axes(quaternion)
    projected_radius = radius + height / 2.0 * sin_tilt
    distance = np.linalg.norm(center[:, :2] - target_xy, axis=1)
    mask = distance + projected_radius <= target_radius - margin + EPS
    return _sustained(time_s, mask, duration)


def grasped(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    contact_distance_m: float,
    normal_force_n: float,
    min_duration_s: float = 0.0,
) -> bool:
    """机器人与物体之间是否持续存在有效承载接触至少 min_duration_s。

    状态字段：
    - `time_s`、`contact_offsets`、`contact_pairs`、`contact_distances_m`、
      `contact_forces`：约定与 `contact` 相同（至少 2 个状态、时间严格递增、
      offsets/pairs 为整数索引）。
    - `scene`：`robot_geom_ids`、`object_geom_ids`（缺失时读 `can_geom_ids`）；
      调用方须显式给出完整归属集合。

    边界约定：
    - 等价于调用 `contact`：`geom_ids_a=robot_geom_ids`、
      `geom_ids_b=object_geom_ids`，同一条接触行须同时满足
      `distance <= contact_distance_m + EPS` 且 `abs(normal_force) > normal_force_n`；
      pair 顺序无关，不读取速度/姿态或 `gripper_opening_m` 等任务自定义字段。
    - 任意给定 robot geom 与 object geom 的承载接触都算；不要求双指或最小接触
      点数；若要仅限指垫，调用方应把 `robot_geom_ids` 收窄为指垫 geom ID 集合。
    - 持续时长取整条轨迹中连续满足相邻帧段的最长首尾时间差，满足
      `>= min_duration_s - EPS` 即通过；不限末尾、不外推、不限采样间隔。
    - 无满足帧返回 `False`；缺字段、接触数组/geom 集合/阈值非法或非有限值抛
      `ValueError`；不修改输入；`min_duration_s` 不能为负。
    """
    try:
        robot_geoms = scene["robot_geom_ids"]
        if "object_geom_ids" in scene:
            object_geoms = scene["object_geom_ids"]
        else:
            object_geoms = scene["can_geom_ids"]
    except (KeyError, TypeError) as exc:
        raise ValueError("scene 缺少 robot_geom_ids 或 object_geom_ids/can_geom_ids") from exc
    return contact(
        episode_arrays,
        scene,
        geom_ids_a=robot_geoms,
        geom_ids_b=object_geoms,
        contact_distance_m=contact_distance_m,
        normal_force_n=normal_force_n,
        min_duration_s=min_duration_s,
    )


def contact(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    geom_ids_a: Collection[int],
    geom_ids_b: Collection[int],
    contact_distance_m: float,
    normal_force_n: float,
    min_duration_s: float = 0.0,
) -> bool:
    """两个 geom 集合之间是否发生有效接触。

    状态字段（不读取 `scene`）：
    - `time_s` (N,)：严格递增时间戳，至少 2 个样本。
    - `contact_offsets` (N+1,)、`contact_pairs` (M, 2)：第 t 帧接触为
      `[offsets[t], offsets[t+1])`；pair 中两个 geom 的顺序无关。
    - `contact_distances_m` (M,)：距离 <= `contact_distance_m + EPS`。
    - `contact_forces` (M, 6)：法向力 `abs(forces[:, 0]) > normal_force_n`。

    边界约定：
    - 同一条接触记录必须同时满足距离与法向力；切向力/力矩不参与。
    - `geom_ids_a` / `geom_ids_b` 必须显式传入，非空、非负整数集合且互不相交。
    - 持续时长取整条轨迹中连续满足帧段的最长首尾时间差（不外推）；
      `min_duration_s` 默认 0，不能为负，满足 `>= min_duration_s - EPS` 即通过。
    - 无满足接触返回 `False`；字段缺失、形状/索引/offsets 非法、非有限值、
      时间不严格递增或阈值非法时抛 `ValueError`；不修改输入数组。
    """
    try:
        time_s = np.asarray(episode_arrays["time_s"], dtype=float)
        offsets = np.asarray(episode_arrays["contact_offsets"])
        pairs = np.asarray(episode_arrays["contact_pairs"])
        distances = np.asarray(episode_arrays["contact_distances_m"], dtype=float)
        forces = np.asarray(episode_arrays["contact_forces"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc

    n = time_s.size
    if (
            n < 2
            or time_s.shape != (n,)
            or offsets.shape != (n + 1,)
            or pairs.ndim != 2
            or pairs.shape[1] != 2
            or distances.shape != (len(pairs),)
            or forces.shape != (len(pairs), 6)
    ):
        raise ValueError("数组形状错误；至少需要两个状态")

    if (
            not np.isfinite(time_s).all()
            or not np.isfinite(distances).all()
            or not np.isfinite(forces).all()
            or not np.all(np.diff(time_s) > 0)
    ):
        raise ValueError("时间、距离与力必须有限，时间须严格递增")

    if (
            not all(np.issubdtype(a.dtype, np.integer) for a in (offsets, pairs))
            or (pairs.shape[0] > 0 and np.any(pairs < 0))
            or offsets[0] != 0
            or offsets[-1] != len(pairs)
            or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("接触索引或 offsets 无效")

    try:
        max_distance = float(contact_distance_m)
        force_limit = float(normal_force_n)
        min_duration = float(min_duration_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("阈值必须可转换为浮点数") from exc
    if not np.isfinite([max_distance, force_limit, min_duration]).all() or min_duration < 0:
        raise ValueError("阈值必须有限，min_duration_s 不能为负")

    set_a = _parse_geom_ids(geom_ids_a, "geom_ids_a")
    set_b = _parse_geom_ids(geom_ids_b, "geom_ids_b")
    if np.intersect1d(set_a, set_b).size:
        raise ValueError("geom_ids_a 与 geom_ids_b 不能有交集")

    pair_matches = (
            (np.isin(pairs[:, 0], set_a) & np.isin(pairs[:, 1], set_b))
            | (np.isin(pairs[:, 0], set_b) & np.isin(pairs[:, 1], set_a))
    )
    row_matches = (
            pair_matches
            & (distances <= max_distance + EPS)
            & (np.abs(forces[:, 0]) > force_limit)
    )
    cumulative = np.r_[0, np.cumsum(row_matches)]
    frame_matches = np.diff(cumulative[offsets]) > 0
    if not frame_matches.any():
        return False

    return bool(_longest_run_duration(time_s, frame_matches) >= min_duration - EPS)


PREDICATES: dict[str, Predicate] = {
    "lifted": lifted,
    "in_region": in_region,
    "inside": inside,
    "grasped": grasped,
    "contact": contact,
}
