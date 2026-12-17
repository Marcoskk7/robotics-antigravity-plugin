# 成功判定谓词：实现契约与审核要点

用户硬规则：成功判定器（judge）与谓词逻辑由用户审核/定稿。`scripts/predicates.py`
中 `contact` 由用户编写；`lifted`、`in_region`、`inside`、`grasped` 为 agent 起草，
等待用户逐个审核/改写。正式数字与判定器只使用用户审核并冻结的版本。

## 谓词与参数

| 谓词 | 当前草稿含义 | 主要字段与参数 |
|---|---|---|
| `lifted` | 物体按倾斜圆柱近似的最低点离支撑面至少 `clearance_m` | `time_s`、`can_pose`/`object_pose`、`scene.table_z_m`、物体半径/高度；`clearance_m`、`min_duration_s=0.0` |
| `in_region` | 物体位姿原点的水平投影位于目标圆内 | `time_s`、`can_pose`/`object_pose`、`scene.target_xy_m`；`region_radius_m`、`min_duration_s=0.0` |
| `inside` | 倾斜圆柱的水平投影整体位于目标圆内并保留边距 | `time_s`、`can_pose`/`object_pose`、`scene.target_xy_m`、目标半径、物体半径/高度；`boundary_margin_m=0.0`、`min_duration_s=0.0` |
| `grasped` | 机器人与物体 geom 集合之间存在持续承载接触 | `time_s`、接触字段、`scene.robot_geom_ids`、`scene.object_geom_ids`/`can_geom_ids`；`contact_distance_m`、`normal_force_n`、`min_duration_s=0.0` |
| `contact` | 两个显式 geom 集合之间存在持续有效接触（用户编写） | `time_s`、接触字段；`geom_ids_a`、`geom_ids_b`、`contact_distance_m`、`normal_force_n`、`min_duration_s=0.0` |

## 通用约定

- 所有谓词签名均为 `(episode_arrays, scene, *, ...)`，返回 `bool`，不修改输入。
  缺字段、类型/形状/索引/offsets 非法、非有限值、时间不严格递增、四元数或
  阈值非法时抛 `ValueError`。
- 位姿字段优先读 `can_pose`，缺失时读 `object_pose`；形状 `(N, 7)` 为世界系 xyz
  加 wxyz 四元数，`N >= 2`，`time_s` 严格递增；四元数范数与 1 的误差不超过
  `1e-3`（计算前归一化）。`q` 与 `-q` 视为同一姿态。
- 几何字段兼容 `can_*` 与 `object_*` 别名（优先 `can_*`）；
  `lifted`/`inside` 要求物体半径为 `can_radius_m`/`object_radius_m`，高度为
  `can_height_m`/`object_height_m`（均须为正数）。
- 所有 `min_duration_s` 默认为 `0.0`，不能为负。连续满足时长取整段轨迹中
  相邻样本索引连续满足段的最长首尾时间差；不外推采样间隔、不限制采样间隔、
  不限末尾稳定窗口，整段轨迹任一处（含 `t=0`）满足即可。无满足帧返回
  `False`。比较使用 `EPS = 1e-12`。

## 各谓词契约

### `lifted`（草稿）

- 把物体看作以位姿原点为中心、半径 `r`、高度 `h` 的圆柱；`axis_z` 为物体局部
  +z 轴的世界 z 分量，`sin_tilt = sqrt(1 - axis_z^2)`。
- 最低点高度：`z - table_z_m - h/2 * |axis_z| - r * sin_tilt`；
  `bottom >= clearance_m - EPS` 连续满足 `>= min_duration_s - EPS` 即通过。
- 包含倾斜与倒立外形，不要求直立；`clearance_m >= 0`。不读取接触或速度字段。

### `in_region`（草稿）

- 目标圆中心取 `scene["target_xy_m"]`，半径只取参数 `region_radius_m`（正数；
  不读取 `scene["target_radius_m"]`）。
- 只检查位姿原点的水平投影：`distance_xy <= region_radius_m + EPS`；z、物体
  尺寸、倾斜均不参与（完整物体包络见 `inside`）。
- 初始已在圆内即计入；不要求先离开再回来。

### `inside`（草稿）

- 与 `in_region` 分工：`in_region` 看中心点，`inside` 要求整个圆柱的水平投影
  都落在目标圆内。
- 目标半径取 `scene["target_radius_m"]`，缺失时读 `scene["region_radius_m"]`
  （正数）；物体按半径 `r`、高度 `h` 的圆柱近似，保守投影半径为
  `r + h/2 * sin_tilt`。
- `boundary_margin_m` 是向圆内收缩的非负安全边距；通过条件为
  `distance_xy + projected_radius <= target_radius_m - boundary_margin_m + EPS`。
- 不单独拒绝倾斜或倒立；是否直立由其他判据负责。

### `grasped`（草稿）

- 直接复用 `contact` 的接触数组校验、持续时长与同一条接触记录判定：
  `distance <= contact_distance_m + EPS` 且
  `abs(normal_force) > normal_force_n`，pair 顺序无关。
- geom 归属从 `scene` 读取：`robot_geom_ids` 与 `object_geom_ids`；缺少
  `object_geom_ids` 时读 `can_geom_ids`（两者都存在时优先 `object_geom_ids`）。
  两组均须非空、非负整数集合且互不相交。
- 任意给定 robot geom 与 object geom 的承载接触都算，不要求双指/最小接触点数；
  若只认可指垫，调用方应把 `robot_geom_ids` 收窄为指垫 geom ID 集合。
- 不读取速度/姿态、`gripper_opening_m` 或任务自定义接触字段；不额外判断物体
  是否被带起或随末端运动。

### `contact`（用户编写）

- geom 集合由 keyword-only 参数 `geom_ids_a` / `geom_ids_b` 显式传入：非空、
  非负整数集合、互不相交，pair 顺序无关；不读取 `scene`。
- 同一条接触记录（同一行）必须同时满足 `distance <= contact_distance_m + EPS` 且
  `abs(normal_force) > normal_force_n`；切向力/力矩不参与。
- `min_duration_s` 默认 `0.0`、不能为负；持续时长取连续满足段的最长首尾时间差，
  满足 `>= min_duration_s - EPS` 即通过。
- 无接触或无满足段返回 `False`；非法输入抛 `ValueError`；不修改输入。
