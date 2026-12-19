"""成功判定谓词库（草稿，待用户逐项审核）。

全部候选谓词均已实现（共 10 个）：`contact` 由用户编写（2026-12-19 经用户批准
收紧阈值校验并加入必填 `max_sample_gap_s`），其余九个为 agent 起草，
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

def _longest_run_duration(
    time_s: np.ndarray, mask: np.ndarray, max_gap_s: float
) -> float:
    """返回 mask 中连续 True 段的最长首尾时间差（秒），无法外推。

    相邻两帧间隔超过 `max_gap_s + EPS` 时在该处切断连续段。
    """
    linked = mask[:-1] & mask[1:] & (np.diff(time_s) <= max_gap_s + EPS)
    starts = mask & ~np.r_[False, linked]
    ends = mask & ~np.r_[linked, False]
    if not starts.any():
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


def _parse_max_gap(value: Any) -> float:
    max_gap = _finite_float(value, "max_sample_gap_s")
    if max_gap <= 0:
        raise ValueError("max_sample_gap_s 必须为正数")
    return max_gap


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


def _load_time(episode_arrays: EpisodeArrays, *, min_samples: int = 2) -> np.ndarray:
    try:
        time_s = np.asarray(episode_arrays["time_s"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc
    n = time_s.size
    if n < min_samples or time_s.shape != (n,):
        raise ValueError("时间形状错误或样本数不足")
    if not np.isfinite(time_s).all():
        raise ValueError("时间必须有限")
    if not np.all(np.diff(time_s) > 0):
        raise ValueError("时间须严格递增")
    return time_s


def _load_pose(
    episode_arrays: EpisodeArrays, *, min_samples: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_s = _load_time(episode_arrays, min_samples=min_samples)
    try:
        pose = np.asarray(
            _first_present(episode_arrays, ("can_pose", "object_pose"), "can_pose/object_pose"),
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("缺失字段或字段不能转换为所需类型") from exc
    n = time_s.size
    if pose.shape != (n, 7):
        raise ValueError("数组形状错误；位姿须为 (N, 7)")
    if not np.isfinite(pose).all():
        raise ValueError("位姿必须有限")
    quaternion = pose[:, 3:]
    norm = np.linalg.norm(quaternion, axis=1)
    if np.any(np.abs(norm - 1.0) > QUATERNION_NORM_TOL):
        raise ValueError("四元数必须接近单位 wxyz（范数误差不超过 1e-3）")
    return time_s, pose[:, :3], quaternion / norm[:, None]


def _load_velocity(episode_arrays: EpisodeArrays, n: int) -> np.ndarray:
    try:
        velocity = np.asarray(
            _first_present(
                episode_arrays,
                ("can_velocity", "object_velocity"),
                "can_velocity/object_velocity",
            ),
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("缺失速度字段或字段不能转换为所需类型") from exc
    if velocity.shape != (n, 6):
        raise ValueError("速度形状错误；须为 (N, 6)")
    if not np.isfinite(velocity).all():
        raise ValueError("速度必须有限")
    return velocity


def _cylinder_bottom(
    center: np.ndarray,
    quaternion: np.ndarray,
    table_z: float,
    radius: float,
    height: float,
) -> np.ndarray:
    axis_z, sin_tilt = _cylinder_axes(quaternion)
    return center[:, 2] - table_z - height / 2.0 * axis_z - radius * sin_tilt


def _object_geometry(scene: Scene) -> tuple[float, float]:
    radius = _scene_number(
        scene, ("can_radius_m", "object_radius_m"), "物体半径", positive=True
    )
    height = _scene_number(
        scene, ("can_height_m", "object_height_m"), "物体高度", positive=True
    )
    return radius, height


def _signed_axis_z(quaternion: np.ndarray) -> np.ndarray:
    """物体局部 +z 轴在世界系的 z 分量（带符号，倒立为 -1）。"""
    return np.clip(
        1.0 - 2.0 * (quaternion[:, 1] ** 2 + quaternion[:, 2] ** 2), -1.0, 1.0
    )


def _cylinder_axes(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis_z = _signed_axis_z(quaternion)
    sin_tilt = np.sqrt(np.maximum(0.0, 1.0 - axis_z * axis_z))
    return np.abs(axis_z), sin_tilt


def _sustained(
    time_s: np.ndarray, mask: np.ndarray, min_duration_s: float, max_gap_s: float
) -> bool:
    if not mask.any():
        return False
    return bool(
        _longest_run_duration(time_s, mask, max_gap_s) >= min_duration_s - EPS
    )


def slice_episode(
    episode_arrays: EpisodeArrays,
    start: int,
    stop: int | None = None,
    *,
    fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """按时间索引窗口切片 episode 数组字典（不修改输入）。

    自动切片 `time_s`、`can_pose`/`object_pose`、`can_velocity`/`object_velocity`；
    `fields` 可指定其他按帧字段。若存在接触字段，则按 `contact_offsets` 同步切出
    接触行并平移 offsets。其他字段原样浅拷贝；索引或接触字段非法抛 ValueError。
    """
    try:
        time_s = np.asarray(episode_arrays["time_s"])
    except (KeyError, TypeError) as exc:
        raise ValueError("缺少 time_s 或类型错误") from exc
    if time_s.ndim != 1:
        raise ValueError("time_s 必须是一维数组")
    n = time_s.size
    if stop is None:
        stop = n
    if (
        isinstance(start, (bool, np.bool_))
        or isinstance(stop, (bool, np.bool_))
        or not isinstance(start, (int, np.integer))
        or not isinstance(stop, (int, np.integer))
        or not 0 <= start <= stop <= n
    ):
        raise ValueError("start/stop 必须是 [0, N] 内整数且 start <= stop")
    sliced = dict(episode_arrays)
    for name in ("time_s", "can_pose", "object_pose", "can_velocity", "object_velocity"):
        if name in episode_arrays:
            sliced[name] = episode_arrays[name][start:stop]
    for name in fields:
        if name not in episode_arrays:
            raise ValueError(f"缺少按帧字段 {name}")
        sliced[name] = episode_arrays[name][start:stop]
    contact_keys = (
        "contact_offsets", "contact_pairs", "contact_distances_m", "contact_forces"
    )
    present = [key for key in contact_keys if key in episode_arrays]
    if present:
        if len(present) != len(contact_keys):
            raise ValueError("接触字段不完整")
        offsets = np.asarray(episode_arrays["contact_offsets"])
        pairs = episode_arrays["contact_pairs"]
        if (
            offsets.ndim != 1
            or offsets.size != n + 1
            or not np.issubdtype(offsets.dtype, np.integer)
            or not np.issubdtype(np.asarray(pairs).dtype, np.integer)
            or offsets[0] != 0
            or offsets[-1] != len(pairs)
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError("contact_offsets 或 contact_pairs 类型/索引无效")
        first, last = int(offsets[start]), int(offsets[stop])
        if first < 0 or last < first or last > len(pairs):
            raise ValueError("contact_offsets 索引越界")
        sliced["contact_offsets"] = offsets[start:stop + 1] - first
        sliced["contact_pairs"] = pairs[first:last]
        sliced["contact_distances_m"] = episode_arrays["contact_distances_m"][first:last]
        sliced["contact_forces"] = episode_arrays["contact_forces"][first:last]
    return sliced


def lifted(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    clearance_m: float,
    max_sample_gap_s: float,
    min_duration_s: float = 0.0,
) -> bool:
    """物体是否在整个轨迹中连续一段时间离支撑面至少 clearance_m。

    状态字段：
    - `time_s` (N,)：严格递增，至少 1 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz；
      假设原点位于圆柱几何中心。
    - `scene`：`table_z_m`，物体尺寸 `can_radius_m`/`object_radius_m` 与
      `can_height_m`/`object_height_m`（正数）。

    边界约定：
    - 物体按圆柱近似；每帧最低点高度为
      `z - table_z_m - (height/2) * |axis_z| - radius * sin(tilt)`，其中 `axis_z`
      为物体局部 +z 轴的世界 z 分量；包含倾斜与倒立外形，不要求保持直立。
    - 只对照全局 `table_z_m`，不看 xy：叠放在其他物体上也算离开支撑面。
    - `bottom >= clearance_m - EPS` 的连续满足时长为连续帧首尾时间差，满足
      `>= min_duration_s - EPS` 即通过；相邻间隔 `> max_sample_gap_s + EPS` 处
      切断连续段；整段轨迹任一处连续满足均可，不限末尾，不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/尺寸/阈值非法或非有限值抛
      `ValueError`；不修改输入；`clearance_m` 与 `min_duration_s` 不能为负，
      `max_sample_gap_s` 必填且为正。
    """
    clearance = _finite_float(clearance_m, "clearance_m")
    if clearance < 0:
        raise ValueError("clearance_m 不能为负")
    duration = _parse_min_duration(min_duration_s)
    max_gap = _parse_max_gap(max_sample_gap_s)
    time_s, center, quaternion = _load_pose(episode_arrays, min_samples=1)
    table_z = _scene_number(scene, ("table_z_m",), "table_z_m")
    radius, height = _object_geometry(scene)
    bottom = _cylinder_bottom(center, quaternion, table_z, radius, height)
    return _sustained(time_s, bottom >= clearance - EPS, duration, max_gap)


def in_region(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    region_radius_m: float,
    max_sample_gap_s: float,
    min_duration_s: float = 0.0,
) -> bool:
    """物体中心点是否在目标圆内连续满足至少 min_duration_s。

    状态字段：
    - `time_s` (N,)：严格递增，至少 1 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：只用世界系 xy；四元数仍校验
      wxyz 接近单位范数但不参与判定。
    - `scene`：`target_xy_m`（2,）。

    边界约定：
    - 圆形区域中心取 `scene["target_xy_m"]`，半径由参数 `region_radius_m` 给出
      （必须为正数；不读取 `scene["target_radius_m"]`）；只看物体位姿原点在水平面
      的投影，不考虑物体尺寸、倾斜或高度（悬在目标上方也算），完整包络见
      `inside`；判放置成功须与 `on_table` 组合。
    - 距离 `<= region_radius_m + EPS` 的连续满足时长为连续帧首尾时间差，满足
      `>= min_duration_s - EPS` 即通过；相邻间隔 `> max_sample_gap_s + EPS` 处
      切断连续段；整段轨迹任一处（含 t=0）均可，不限末尾，不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/阈值非法或非有限值抛
      `ValueError`；不修改输入；`region_radius_m` 必须为正，`min_duration_s`
      不能为负，`max_sample_gap_s` 必填且为正。
    """
    radius = _finite_float(region_radius_m, "region_radius_m")
    if radius <= 0:
        raise ValueError("region_radius_m 必须为正数")
    duration = _parse_min_duration(min_duration_s)
    max_gap = _parse_max_gap(max_sample_gap_s)
    time_s, center, _quaternion = _load_pose(episode_arrays, min_samples=1)
    target_xy = _scene_xy(scene, ("target_xy_m",), "target_xy_m")
    distance = np.linalg.norm(center[:, :2] - target_xy, axis=1)
    return _sustained(time_s, distance <= radius + EPS, duration, max_gap)


def inside(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    max_sample_gap_s: float,
    boundary_margin_m: float = 0.0,
    min_duration_s: float = 0.0,
) -> bool:
    """物体按倾斜圆柱近似是否整体位于目标圆内并保留边距。

    状态字段：
    - `time_s` (N,)：严格递增，至少 1 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz；
      原点为圆柱中心。
    - `scene`：`target_xy_m`、`target_radius_m`（必须为正），
      物体尺寸 `can_radius_m`/`object_radius_m` 与
      `can_height_m`/`object_height_m`（正数）。

    边界约定：
    - `in_region` 只看中心点；`inside` 要求整个圆柱的水平投影都落在圆内。投影
      保守包络半径为 `radius + (height/2) * sin(tilt)`，`tilt` 由 wxyz 四元数
      计算；不单独拒绝倾斜或倒立（是否直立由其他判据负责）；不看高度，判放置
      成功须与 `on_table` 组合。
    - `boundary_margin_m` 为向圆内收缩的非负安全边距；通过条件为
      `distance + projected_radius <= target_radius_m - boundary_margin_m + EPS`。
      `target_radius_m - boundary_margin_m < radius` 时永远不可满足，抛
      `ValueError`。
    - 连续满足时长取连续帧首尾时间差，满足 `>= min_duration_s - EPS` 即通过；
      相邻间隔 `> max_sample_gap_s + EPS` 处切断连续段；整段轨迹任一处均可，
      不限末尾，不外推采样间隔。
    - 无满足帧返回 `False`；缺字段、形状/四元数/几何/阈值非法或非有限值抛
      `ValueError`；不修改输入；`boundary_margin_m` 与 `min_duration_s` 不能为负，
      `max_sample_gap_s` 必填且为正。
    """
    margin = _finite_float(boundary_margin_m, "boundary_margin_m")
    if margin < 0:
        raise ValueError("boundary_margin_m 不能为负")
    duration = _parse_min_duration(min_duration_s)
    max_gap = _parse_max_gap(max_sample_gap_s)
    time_s, center, quaternion = _load_pose(episode_arrays, min_samples=1)
    target_xy = _scene_xy(scene, ("target_xy_m",), "target_xy_m")
    target_radius = _scene_number(
        scene, ("target_radius_m",), "target_radius_m", positive=True
    )
    radius, height = _object_geometry(scene)
    if target_radius - margin < radius - EPS:
        raise ValueError("target_radius_m - boundary_margin_m 不能小于物体半径")
    _axis_z, sin_tilt = _cylinder_axes(quaternion)
    projected_radius = radius + height / 2.0 * sin_tilt
    distance = np.linalg.norm(center[:, :2] - target_xy, axis=1)
    mask = distance + projected_radius <= target_radius - margin + EPS
    return _sustained(time_s, mask, duration, max_gap)


def grasped(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    contact_distance_m: float,
    normal_force_n: float,
    max_sample_gap_s: float,
    min_duration_s: float = 0.0,
) -> bool:
    """夹爪各指垫组是否同时与物体持续存在有效承载接触至少 min_duration_s。

    状态字段：
    - `time_s`、`contact_offsets`、`contact_pairs`、`contact_distances_m`、
      `contact_forces`：约定与 `contact` 相同（至少 2 个状态、时间严格递增、
      offsets/pairs 为整数索引）。
    - `scene`：`gripper_pad_geom_ids`（至少 2 组、每组非空、组间互不相交的 geom
      ID 集合，例如左右指垫）、`object_geom_ids`（缺失时读 `can_geom_ids`）；
      调用方须显式给出完整归属集合。不读取 `robot_geom_ids`。

    边界约定：
    - 一帧满足，当且仅当**每一组**指垫都与物体至少有一条接触行同时满足
      `distance <= contact_distance_m + EPS` 且 `abs(normal_force) > normal_force_n`
      （与 `contact` 相同）；pair 顺序无关。单指推挤、手臂连杆碰撞不算。
    - 不要求物体离开支撑面；判"抓起"须与 `lifted` 组合。
    - 持续时长取连续满足帧段的最长首尾时间差，满足 `>= min_duration_s - EPS`
      即通过；相邻间隔 `> max_sample_gap_s + EPS` 处切断连续段；不限末尾、
      不外推。
    - 无满足帧返回 `False`；缺字段、接触数组/geom 集合/阈值非法或非有限值抛
      `ValueError`；不修改输入；阈值约束同 `contact`。
    """
    try:
        pad_groups = scene["gripper_pad_geom_ids"]
        if "object_geom_ids" in scene:
            object_geoms = scene["object_geom_ids"]
        else:
            object_geoms = scene["can_geom_ids"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "scene 缺少 gripper_pad_geom_ids 或 object_geom_ids/can_geom_ids"
        ) from exc
    set_object = _parse_geom_ids(object_geoms, "object_geom_ids")
    groups = _parse_pad_groups(pad_groups, set_object)
    data = _load_contacts(episode_arrays)
    max_distance, force_limit, duration, max_gap = _parse_contact_thresholds(
        contact_distance_m, normal_force_n, min_duration_s, max_sample_gap_s
    )
    frame_matches = np.ones(data[0].size, dtype=bool)
    for group in groups:
        frame_matches &= _contact_frames(
            data, group, set_object, max_distance, force_limit
        )
    return _sustained(data[0], frame_matches, duration, max_gap)


def _parse_pad_groups(value: Any, set_object: np.ndarray) -> list[np.ndarray]:
    try:
        raw_groups = list(value)
    except TypeError as exc:
        raise ValueError("gripper_pad_geom_ids 必须是 geom ID 集合的集合") from exc
    if len(raw_groups) < 2:
        raise ValueError("gripper_pad_geom_ids 至少需要 2 组")
    groups = [
        _parse_geom_ids(group, f"gripper_pad_geom_ids[{index}]")
        for index, group in enumerate(raw_groups)
    ]
    merged = np.concatenate(groups)
    if np.unique(merged).size != merged.size:
        raise ValueError("gripper_pad_geom_ids 各组不能有交集")
    if np.intersect1d(merged, set_object).size:
        raise ValueError("gripper_pad_geom_ids 不能与物体 geom 相交")
    return groups


ContactData = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _load_contacts(episode_arrays: EpisodeArrays) -> ContactData:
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
    return time_s, offsets, pairs, distances, forces


def _parse_contact_thresholds(
    contact_distance_m: Any,
    normal_force_n: Any,
    min_duration_s: Any,
    max_sample_gap_s: Any,
) -> tuple[float, float, float, float]:
    # contact_distance_m 允许为负：MuJoCo 穿透时 dist < 0。
    max_distance = _finite_float(contact_distance_m, "contact_distance_m")
    force_limit = _finite_float(normal_force_n, "normal_force_n")
    if force_limit < 0:
        raise ValueError("normal_force_n 不能为负")
    duration = _parse_min_duration(min_duration_s)
    max_gap = _parse_max_gap(max_sample_gap_s)
    return max_distance, force_limit, duration, max_gap


def _contact_frames(
    data: ContactData,
    set_a: np.ndarray,
    set_b: np.ndarray,
    max_distance: float,
    force_limit: float,
) -> np.ndarray:
    """返回每帧是否存在 a-b 之间同时满足距离与法向力的接触行。"""
    _time_s, offsets, pairs, distances, forces = data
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
    return np.diff(cumulative[offsets]) > 0


def contact(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    geom_ids_a: Collection[int],
    geom_ids_b: Collection[int],
    contact_distance_m: float,
    normal_force_n: float,
    max_sample_gap_s: float,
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
    - 阈值均须为有限数值（拒绝 bool）；`normal_force_n` 不能为负；
      `contact_distance_m` 允许为负（MuJoCo 穿透时距离为负）。
    - 持续时长取整条轨迹中连续满足帧段的最长首尾时间差（不外推）；相邻间隔
      `> max_sample_gap_s + EPS`（必填且为正）处切断连续段；`min_duration_s`
      默认 0，不能为负，满足 `>= min_duration_s - EPS` 即通过。
    - 无满足接触返回 `False`；字段缺失、形状/索引/offsets 非法、非有限值、
      时间不严格递增或阈值非法时抛 `ValueError`；不修改输入数组。
    """
    data = _load_contacts(episode_arrays)
    max_distance, force_limit, duration, max_gap = _parse_contact_thresholds(
        contact_distance_m, normal_force_n, min_duration_s, max_sample_gap_s
    )

    set_a = _parse_geom_ids(geom_ids_a, "geom_ids_a")
    set_b = _parse_geom_ids(geom_ids_b, "geom_ids_b")
    if np.intersect1d(set_a, set_b).size:
        raise ValueError("geom_ids_a 与 geom_ids_b 不能有交集")

    frame_matches = _contact_frames(data, set_a, set_b, max_distance, force_limit)
    return _sustained(data[0], frame_matches, duration, max_gap)


def observed_window(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    min_duration_s: float,
    max_sample_gap_s: float,
) -> bool:
    """给定轨迹是否被足够长且采样间隔不超标的时间窗口完整观测。

    状态字段（不读取 `scene`）：
    - `time_s` (N,)：严格递增、有限，至少 2 个样本。

    边界约定：
    - 总时长 `time_s[-1] - time_s[0] >= min_duration_s - EPS`。
    - 最大相邻采样间隔 `max(diff(time_s)) <= max_sample_gap_s + EPS`。
    - `min_duration_s` 不能为负，`max_sample_gap_s` 必须为正；缺字段、形状/时间
      非法或非有限值抛 `ValueError`；不修改输入。
    """
    duration = _parse_min_duration(min_duration_s)
    max_gap = _parse_max_gap(max_sample_gap_s)
    time_s = _load_time(episode_arrays)
    return bool(
        time_s[-1] - time_s[0] >= duration - EPS
        and np.max(np.diff(time_s)) <= max_gap + EPS
    )


def upright(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    max_tilt_deg: float,
) -> bool:
    """物体在传入轨迹段的所有样本中是否保持直立（倾角不超过阈值）。

    状态字段（不读取 `scene`）：
    - `time_s` (N,)：严格递增、有限，至少 1 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz。

    边界约定：
    - 倾角由物体局部 +z 轴的世界 z 分量 `axis_z` 计算：
      `tilt_deg = degrees(arccos(axis_z))`；倒立为 180°。
    - 所有样本均满足 `tilt_deg <= max_tilt_deg + EPS` 才返回 `True`；只看传入
      数组窗口，不限制末尾；`max_tilt_deg` 须在 [0, 180] 内。
    - 缺字段、形状/四元数/阈值非法或非有限值抛 `ValueError`；不修改输入。
    """
    limit = _finite_float(max_tilt_deg, "max_tilt_deg")
    if not 0 <= limit <= 180:
        raise ValueError("max_tilt_deg 须在 [0, 180] 内")
    _time_s, _center, quaternion = _load_pose(episode_arrays, min_samples=1)
    tilt_deg = np.degrees(np.arccos(_signed_axis_z(quaternion)))
    return bool(np.all(tilt_deg <= limit + EPS))


def on_table(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    tolerance_m: float,
    clearance_m: float = 0.0,
) -> bool:
    """物体按倾斜圆柱近似的最低点是否在传入轨迹段始终贴近支撑面。

    状态字段：
    - `time_s` (N,)：严格递增、有限，至少 1 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz；
      假设原点位于圆柱几何中心。
    - `scene`：`table_z_m`，物体尺寸 `can_radius_m`/`object_radius_m` 与
      `can_height_m`/`object_height_m`（正数）。

    边界约定：
    - 最低点相对桌面的高度与 `lifted` 相同：
      `bottom = z - table_z_m - (height/2) * |axis_z| - radius * sin(tilt)`。
    - 所有样本均满足 `abs(bottom - clearance_m) <= tolerance_m + EPS` 才返回
      `True`；只看传入数组窗口，不限制末尾；`tolerance_m` 与 `clearance_m`
      不能为负。
    - 缺字段、形状/四元数/尺寸/阈值非法或非有限值抛 `ValueError`；不修改输入。
    """
    tolerance = _finite_float(tolerance_m, "tolerance_m")
    if tolerance < 0:
        raise ValueError("tolerance_m 不能为负")
    nominal = _finite_float(clearance_m, "clearance_m")
    if nominal < 0:
        raise ValueError("clearance_m 不能为负")
    _time_s, center, quaternion = _load_pose(episode_arrays, min_samples=1)
    table_z = _scene_number(scene, ("table_z_m",), "table_z_m")
    radius, height = _object_geometry(scene)
    bottom = _cylinder_bottom(center, quaternion, table_z, radius, height)
    return bool(np.all(np.abs(bottom - nominal) <= tolerance + EPS))


def linear_still(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    max_speed_m_s: float,
) -> bool:
    """物体在传入轨迹段的所有样本中是否保持线速度静止。

    状态字段（不读取 `scene`）：
    - `time_s` (N,)：严格递增、有限，至少 2 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz。
    - `can_velocity` (N, 6)（缺失时读 `object_velocity`）：角速度在前、世界系
      线速度在后；与位姿中心差分独立校验。

    边界约定：
    - 线速度阈值同时约束速度字段 `norm(velocity[:, 3:])` 与位姿中心差分速度
      `norm(diff(center), axis=1) / diff(time_s)`。
    - 所有样本/相邻步均满足 `<= max_speed_m_s + EPS` 才返回 `True`；只看传入
      数组窗口，不限制末尾；`max_speed_m_s` 不能为负。
    - 缺字段、形状/时间/四元数/阈值非法或非有限值抛 `ValueError`；不修改输入。
    """
    limit = _finite_float(max_speed_m_s, "max_speed_m_s")
    if limit < 0:
        raise ValueError("max_speed_m_s 不能为负")
    time_s, center, _quaternion = _load_pose(episode_arrays)
    velocity = _load_velocity(episode_arrays, time_s.size)
    center_speed = np.linalg.norm(np.diff(center, axis=0), axis=1) / np.diff(time_s)
    max_speed = max(
        float(np.max(np.linalg.norm(velocity[:, 3:], axis=1))),
        float(np.max(center_speed)),
    )
    return bool(max_speed <= limit + EPS)


def angular_still(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    max_speed_rad_s: float,
) -> bool:
    """物体在传入轨迹段的所有样本中是否保持角速度静止。

    状态字段（不读取 `scene`）：
    - `time_s` (N,)：严格递增、有限，至少 2 个样本。
    - `can_pose` (N, 7)（缺失时读 `object_pose`）：世界系 xyz + 单位四元数 wxyz。
    - `can_velocity` (N, 6)（缺失时读 `object_velocity`）：角速度在前、世界系
      线速度在后；与四元数差分独立校验。

    边界约定：
    - 角速度阈值同时约束速度字段 `norm(velocity[:, :3])` 与相邻姿态差分角速度
      `2 * arctan2(norm(vec(conj(q[i]) * q[i+1])), abs(dot(q[i], q[i+1]))) / dt`
      （小角度不丢精度）；`q` 与 `-q` 等价。
    - 所有样本/相邻步均满足 `<= max_speed_rad_s + EPS` 才返回 `True`；只看传入
      数组窗口，不限制末尾；`max_speed_rad_s` 不能为负。
    - 缺字段、形状/时间/四元数/阈值非法或非有限值抛 `ValueError`；不修改输入。
    """
    limit = _finite_float(max_speed_rad_s, "max_speed_rad_s")
    if limit < 0:
        raise ValueError("max_speed_rad_s 不能为负")
    time_s, _center, quaternion = _load_pose(episode_arrays)
    velocity = _load_velocity(episode_arrays, time_s.size)
    dots = np.sum(quaternion[:-1] * quaternion[1:], axis=1)
    # 相对旋转 q_rel = conj(q0) * q1；|q_rel| 虚部模长用 arctan2 求角，小角度不失精度。
    w0, v0 = quaternion[:-1, :1], quaternion[:-1, 1:]
    w1, v1 = quaternion[1:, :1], quaternion[1:, 1:]
    vec = w0 * v1 - w1 * v0 - np.cross(v0, v1)
    angle = 2.0 * np.arctan2(np.linalg.norm(vec, axis=1), np.abs(dots))
    rotation_speed = angle / np.diff(time_s)
    max_speed = max(
        float(np.max(np.linalg.norm(velocity[:, :3], axis=1))),
        float(np.max(rotation_speed)),
    )
    return bool(max_speed <= limit + EPS)


PREDICATES: dict[str, Predicate] = {
    "lifted": lifted,
    "in_region": in_region,
    "inside": inside,
    "grasped": grasped,
    "contact": contact,
    "observed_window": observed_window,
    "upright": upright,
    "on_table": on_table,
    "linear_still": linear_still,
    "angular_still": angular_still,
}
