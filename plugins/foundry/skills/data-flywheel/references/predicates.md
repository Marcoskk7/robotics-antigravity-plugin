# 成功判定谓词：实现契约与审核要点

用户硬规则：成功判定器（judge）与谓词逻辑由用户审核/定稿。`scripts/predicates.py`
中 `contact` 由用户编写（2026-12-19 经用户批准收紧阈值校验并加入必填
`max_sample_gap_s`）；其余九个谓词为 agent 起草，等待用户逐个审核/改写。正式
数字与判定器只使用用户审核并冻结的版本。

## 谓词与参数

| 谓词 | 当前草稿含义 | 主要字段与参数 |
|---|---|---|
| `lifted` | 物体按倾斜圆柱近似的最低点离支撑面至少 `clearance_m` | `time_s`、`can_pose`/`object_pose`、`scene.table_z_m`、物体半径/高度；`clearance_m`、`max_sample_gap_s`、`min_duration_s=0.0` |
| `in_region` | 物体位姿原点的水平投影位于目标圆内 | `time_s`、`can_pose`/`object_pose`、`scene.target_xy_m`；`region_radius_m`、`max_sample_gap_s`、`min_duration_s=0.0` |
| `inside` | 倾斜圆柱的水平投影整体位于目标圆内并保留边距 | `time_s`、`can_pose`/`object_pose`、`scene.target_xy_m`、`scene.target_radius_m`、物体半径/高度；`max_sample_gap_s`、`boundary_margin_m=0.0`、`min_duration_s=0.0` |
| `grasped` | 夹爪每一组指垫都与物体同时存在持续承载接触 | `time_s`、接触字段、`scene.gripper_pad_geom_ids`（≥2 组）、`scene.object_geom_ids`/`can_geom_ids`；`contact_distance_m`、`normal_force_n`、`max_sample_gap_s`、`min_duration_s=0.0` |
| `contact` | 两个显式 geom 集合之间存在持续有效接触（用户编写） | `time_s`、接触字段；`geom_ids_a`、`geom_ids_b`、`contact_distance_m`、`normal_force_n`、`max_sample_gap_s`、`min_duration_s=0.0` |
| `observed_window` | 轨迹时间跨度足够长且相邻采样间隔不超标 | `time_s`；`min_duration_s`、`max_sample_gap_s` |
| `upright` | 物体在给定轨迹段所有样本中保持直立（倾角不超过阈值） | `time_s`、`can_pose`/`object_pose`；`max_tilt_deg` |
| `on_table` | 倾斜圆柱最低点在给定轨迹段所有样本中贴近支撑面 | `time_s`、位姿、`scene.table_z_m`、物体半径/高度；`tolerance_m`、`clearance_m=0.0` |
| `linear_still` | 给定轨迹段所有样本中线速度与位姿中心差分速度不超过阈值 | `time_s`、位姿、`can_velocity`/`object_velocity`；`max_speed_m_s` |
| `angular_still` | 给定轨迹段所有样本中角速度与四元数差分角速度不超过阈值 | `time_s`、位姿、`can_velocity`/`object_velocity`；`max_speed_rad_s` |

## 通用约定

- 所有谓词签名均为 `(episode_arrays, scene, *, ...)`，返回 `bool`，不修改输入。
  缺字段、类型/形状/索引/offsets 非法、非有限值、时间不严格递增、四元数或
  阈值非法时抛 `ValueError`。
- 位姿字段优先读 `can_pose`，缺失时读 `object_pose`；形状 `(N, 7)` 为世界系 xyz
  加 wxyz 四元数，`time_s` 严格递增；`lifted`/`in_region`/`inside`/`upright`/
  `on_table` 允许 `N >= 1`，`linear_still`/`angular_still`/`observed_window` 与
  接触类谓词要求 `N >= 2`；四元数范数与 1 的误差不超过
  `1e-3`（计算前归一化）。`q` 与 `-q` 视为同一姿态。
- 几何字段兼容 `can_*` 与 `object_*` 别名（优先 `can_*`）；
  `lifted`/`inside`/`on_table` 要求物体半径为 `can_radius_m`/`object_radius_m`，高度为
  `can_height_m`/`object_height_m`（均须为正数）。
- `lifted`、`in_region`、`inside`、`grasped`、`contact` 的 `min_duration_s` 默认
  `0.0` 且不能为负；`observed_window` 的 `min_duration_s` 必填且不能为负。
  这五个谓词还必须显式传入 `max_sample_gap_s`（正数，无默认值）。连续满足时长取
  整段轨迹中相邻样本连续满足段的最长首尾时间差；相邻两帧间隔
  `> max_sample_gap_s + EPS` 时在该处切断，未观测的空洞不计入持续时长。不外推、
  不限末尾稳定窗口，整段轨迹任一处（含 `t=0`）满足即可。无满足帧返回 `False`。
  比较使用 `EPS = 1e-12`。
- `observed_window` 检查总时间跨度与全局最大相邻间隔；`upright`、`on_table`、
  `linear_still`、`angular_still` 检查传入数组段内的**所有**样本/相邻步，不限末尾；
  需要末窗时由调用方传入尾窗切片。
- `slice_episode(episode_arrays, start, stop=None, *, fields=())` 按时间索引切出
  `time_s`、位姿、速度、接触字段与 `fields` 指定的按帧字段，返回新字典且不修改
  输入，供 judge 构造初态/前缀/末窗窗口。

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
  尺寸、倾斜均不参与（完整物体包络见 `inside`）。悬在目标上方也算在区域内，
  判放置成功须与 `on_table` 组合。
- 初始已在圆内即计入；不要求先离开再回来。

### `inside`（草稿）

- 与 `in_region` 分工：`in_region` 看中心点，`inside` 要求整个圆柱的水平投影
  都落在目标圆内。
- 目标半径只取 `scene["target_radius_m"]`（正数；不再回退 `region_radius_m`，
  避免与 `in_region` 的同名参数混淆）；物体按半径 `r`、高度 `h` 的圆柱近似，保守投影半径为
  `r + h/2 * sin_tilt`。
- `boundary_margin_m` 是向圆内收缩的非负安全边距；通过条件为
  `distance_xy + projected_radius <= target_radius_m - boundary_margin_m + EPS`。
  `target_radius_m - boundary_margin_m < r` 时条件永远不可满足，抛 `ValueError`。
- 不单独拒绝倾斜或倒立；是否直立由其他判据负责。不看高度，判放置成功须与
  `on_table` 组合。

### `grasped`（草稿）

- 复用 `contact` 的接触数组校验、阈值约束与同一条接触记录判定：
  `distance <= contact_distance_m + EPS` 且
  `abs(normal_force) > normal_force_n`，pair 顺序无关。
- geom 归属从 `scene` 读取：`gripper_pad_geom_ids`（至少 2 组，例如左右指垫；
  每组非空、非负整数，组间互不相交且不与物体相交）与 `object_geom_ids`；缺少
  `object_geom_ids` 时读 `can_geom_ids`（两者都存在时优先 `object_geom_ids`）。
  不再读取 `robot_geom_ids`。
- 一帧满足当且仅当**每一组**指垫都与物体至少有一条满足条件的接触行；单指推挤、
  手臂连杆碰撞都不算。
- 不读取速度/姿态、`gripper_opening_m` 或任务自定义接触字段；不判断物体是否被
  带起，判"抓起"须与 `lifted` 组合。

### `contact`（用户编写）

- geom 集合由 keyword-only 参数 `geom_ids_a` / `geom_ids_b` 显式传入：非空、
  非负整数集合、互不相交，pair 顺序无关；不读取 `scene`。
- 同一条接触记录（同一行）必须同时满足 `distance <= contact_distance_m + EPS` 且
  `abs(normal_force) > normal_force_n`；切向力/力矩不参与。
- 阈值均须为有限数值并拒绝 bool；`normal_force_n >= 0`；`contact_distance_m`
  允许为负（MuJoCo 穿透时距离为负）。
- `min_duration_s` 默认 `0.0`、不能为负；持续时长取连续满足段的最长首尾时间差，
  满足 `>= min_duration_s - EPS` 即通过。
- 无接触或无满足段返回 `False`；非法输入抛 `ValueError`；不修改输入。

### `observed_window`（草稿）

- 只读取 `time_s`（至少 2 个样本、严格递增、有限）：总时长
  `time_s[-1] - time_s[0] >= min_duration_s - EPS` 且最大相邻间隔
  `max(diff(time_s)) <= max_sample_gap_s + EPS`。
- `max_sample_gap_s` 必须为正，`min_duration_s >= 0`。

### `upright`（草稿）

- 读取位姿四元数（wxyz，归一化）：`axis_z = 1 - 2*(q_x^2 + q_y^2)`，
  `tilt_deg = degrees(arccos(clip(axis_z, -1, 1)))`；倒立为 180°。
- 传入数组内所有样本 `tilt_deg <= max_tilt_deg + EPS` 才通过；只读给定窗口，
  允许单样本（便于初始状态检查）；`max_tilt_deg` 须在 `[0, 180]` 内。

### `on_table`（草稿）

- 最低点公式与 `lifted` 相同：
  `bottom = z - table_z_m - (height/2)*|axis_z| - radius*sin(tilt)`。
- 传入数组内所有样本 `abs(bottom - clearance_m) <= tolerance_m + EPS` 才通过；
  只读给定窗口，允许单样本；`tolerance_m >= 0`、`clearance_m >= 0`。

### `linear_still`（草稿）

- 同时约束 `can_velocity`/`object_velocity` 的线速度部分
  `norm(velocity[:, 3:])` 与位姿中心差分速度 `norm(diff(center))/dt`；
  传入数组内所有样本/相邻步 `<= max_speed_m_s + EPS` 才通过。
- 至少 2 个样本；`max_speed_m_s >= 0`。

### `angular_still`（草稿）

- 同时约束速度字段角速度部分 `norm(velocity[:, :3])` 与相邻四元数差分角速度
  `2*arctan2(norm(vec(conj(q_i)*q_{i+1})), abs(dot(q_i, q_{i+1})))/dt`
  （小角度不丢精度）；`q` 与 `-q` 等价；
  传入数组内所有样本/相邻步 `<= max_speed_rad_s + EPS` 才通过。
- 至少 2 个样本；`max_speed_rad_s >= 0`。
