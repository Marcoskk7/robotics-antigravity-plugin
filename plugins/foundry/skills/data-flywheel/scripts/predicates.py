"""成功判定谓词库（骨架）。

用户硬规则：谓词实现与阈值由用户亲手编写/审核。本文件只提供候选谓词名称、
函数签名、可用状态字段与需要用户拍板的边界情况清单，不包含任何判定逻辑或
数值阈值。填写方法见 references/predicates.md。
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Mapping

import numpy as np

EpisodeArrays = Mapping[str, np.ndarray]
Scene = Mapping[str, Any]
Predicate = Callable[..., bool]


def lifted(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    clearance_m: float,
    min_duration_s: float,
) -> bool:
    """候选含义：物体曾离开支撑面（如桌面）并持续一段时间。

    可用状态字段（沿用 data-flywheel 的 `episode_arrays` / `scene` 约定）：
    - `time_s` (N,)：每帧时间戳（秒）。
    - 物体位姿 `can_pose` (N, 7)（或任务改名的 `object_pose`）：世界系 xyz（米）
      加四元数 wxyz；可据此算中心高度、倾斜与最低点。
    - 速度 `can_velocity` (N, 6)（或 `object_velocity`）：世界系角速度/线速度，
      可用于辅助判断。
    - 接触字段 `contact_offsets`、`contact_pairs`、`contact_distances_m`、
      `contact_forces`（如需要排除仍被托住等情况）。
    - `scene`：`table_z_m`、物体几何（如 `can_radius_m`、`can_height_m`）以及
      目标/区域等几何字段。

    需要用户拍板的边界情况：
    - 阈值：抬离高度按物体中心、底部还是最低点计算？是否考虑物体倾斜时的外形？
    - 持续时间：连续满足多久才算？整段轨迹任一次，还是末窗（稳定窗口）之前？
    - 比较边界是否含等号、浮点容差多大？
    - 采样间隔/窗口：如何定义“连续”（相邻样本、最大采样空洞、是否插值）？
    - 坐标系与参考面：桌面高度取自 scene 哪个字段？物体原点是否为几何中心？
    """
    raise NotImplementedError("TODO(user): 填写 lifted 谓词实现与阈值")


def in_region(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    region_radius_m: float,
    min_duration_s: float,
) -> bool:
    """候选含义：物体位于场景给定的某个区域/目标范围内（如目标圆、目标区）。

    可用状态字段：
    - `time_s` (N,)：时间戳（秒）。
    - 物体位姿 `can_pose` (N, 7)（或 `object_pose`）：世界系 xyz（米）与 wxyz
      四元数。
    - 可选速度 `can_velocity` (N, 6)（或 `object_velocity`）。
    - `scene`：目标位置/半径（如 `target_xy_m`、`target_radius_m` 或
      `target_zone` geom 几何）、`table_z_m`、物体尺寸（`can_radius_m`、
      `can_height_m`）等。

    需要用户拍板的边界情况：
    - 区域形状与坐标：圆、矩形还是三维体积？以 scene 哪个字段为准？
    - 判定对象：物体中心、位姿原点，还是整个物体的投影/外形？倾斜时如何投影？
    - 是否需要稳定窗口（末尾连续多帧、持续时长）及截止样本如何选取？
    - 边界含等号还是严格不等式？浮点容差多大？
    - 物体部分越界、整个罐投影越界、初始已在区域内等情形如何处理？
    """
    raise NotImplementedError("TODO(user): 填写 in_region 谓词实现与阈值")


def inside(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    boundary_margin_m: float,
    min_duration_s: float,
) -> bool:
    """候选含义：物体整体位于某个边界/容器内部；与 in_region 的分工由用户确认
    （例如 in_region 看中心点是否在目标区，inside 看整个物体是否完全在区域内）。

    可用状态字段：
    - `time_s` (N,)：时间戳（秒）。
    - 物体位姿 `can_pose` (N, 7)（或 `object_pose`）：世界系 xyz（米）与 wxyz
      四元数。
    - 可选速度 `can_velocity` (N, 6)（或 `object_velocity`）。
    - `scene`：区域边界/容器几何（目标半径与位置，或容器模型几何）、`table_z_m`、
      物体尺寸（`can_radius_m`、`can_height_m`）等。

    需要用户拍板的边界情况：
    - “完全在内部”的近似：圆柱投影、包围盒、点采样，还是只看中心点？
      倾斜时如何计算包络？
    - 坐标系与参考点：物体原点是否为几何中心？四元数 wxyz 的旋转方向与符号
      约定（q 与 -q 表示同一姿态）？
    - 区域定义与比较边界是否含等号、允许多少容差？
    - 稳定窗口/持续时间与采样间隔要求？
    """
    raise NotImplementedError("TODO(user): 填写 inside 谓词实现与阈值")


def grasped(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    contact_distance_m: float,
    normal_force_n: float,
    min_duration_s: float,
) -> bool:
    """候选含义：物体被机器人夹爪/末端抓持（如机器人—物体承载接触并持续一段时间）。

    可用状态字段：
    - `time_s` (N,)：时间戳（秒）。
    - `contact_offsets` (N+1,)、`contact_pairs` (M, 2)：第 t 帧接触在
      `[offset[t], offset[t+1])`，pair 为两个 geom ID（两种顺序都可能出现）。
    - `contact_distances_m` (M,)、`contact_forces` (M, 6)：接触距离（米）与接触
      坐标系力/力矩（前三维 N，第一维通常为法向力）。
    - `can_pose` (N, 7) / `object_pose`、`can_velocity` (N, 6) / `object_velocity`：
      可辅助判断物体是否随机器人运动。
    - `scene`：`robot_geom_ids`、`can_geom_ids` / `object_geom_ids`（调用方须提供
      完整归属集合）；任务自定义字段如 `gripper_opening_m`、`finger_contact_count`、
      `finger_normal_force_n` 是否允许依赖由用户决定。

    需要用户拍板的边界情况：
    - 接触判定：距离 ≤ 0 才算接触还是正距离（margin 近接）也算？是否要求法向力
      超过阈值？力取绝对值还是带符号？切向力/力矩是否参与？
    - 抓持定义：任意机器人 geom 接触，还是仅夹爪指垫？单指接触还是双指同时接触？
      是否需要最小接触点数量？
    - 是否需要持续时长/稳定窗口及采样间隔要求？
    - 是否加入姿态/速度一致性（物体随末端运动）？若加，参考系与阈值是什么？
    - 接触字段缺失或空接触数组如何解释（不能把无证据当作已抓持）？
    """
    raise NotImplementedError("TODO(user): 填写 grasped 谓词实现与阈值")


def contact(
    episode_arrays: EpisodeArrays,
    scene: Scene,
    *,
    geom_ids_a: Collection[int],
    geom_ids_b: Collection[int],
    contact_distance_m: float,
    normal_force_n: float,
) -> bool:
    """候选含义：两个 geom 集合之间存在接触（如机器人—物体、物体—桌面），
    可选要求持续一段时间。

    可用状态字段：
    - `time_s` (N,)：时间戳（秒）。
    - `contact_offsets` (N+1,)、`contact_pairs` (M, 2)：每帧接触条目及两个
      geom ID（两种顺序都要考虑）。
    - `contact_distances_m` (M,)、`contact_forces` (M, 6)：接触距离（米）与
      contact-frame 力/力矩（第一维通常为法向力，单位 N）。
    - `scene`：geom 归属集合（如 `robot_geom_ids`、`can_geom_ids`、桌面 geom ID），
      物体几何/位置；可选 `can_pose` / `object_pose`、`can_velocity` /
      `object_velocity`。

    需要用户拍板的边界情况：
    - geom 集合从哪里取（参数还是 scene 字段）？pair 顺序无关？是否排除无碰撞
      geom（如目标区）？
    - 距离语义：`contact_distances_m <= 0` 才算真实接触，还是正距离近接也算？
      容差多大？
    - 法向力语义：取 `abs(contact_forces[:, 0])` 还是原始带符号值？阈值多少？
      是否要求同一条 contact 同时满足距离与力条件？切向力/力矩是否参与？
    - 是否需要持续时长、最小接触帧数或限定在末窗？采样间隔如何处理？
    - 无接触条目（M = 0）时返回什么？
    """
    raise NotImplementedError("TODO(user): 填写 contact 谓词实现与阈值")


PREDICATES: dict[str, Predicate] = {
    "lifted": lifted,
    "in_region": in_region,
    "inside": inside,
    "grasped": grasped,
    "contact": contact,
}
