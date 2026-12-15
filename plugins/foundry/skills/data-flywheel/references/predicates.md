# 成功判定谓词：候选清单与待用户拍板的问题

用户硬规则：成功判定器（judge）与谓词逻辑由用户亲手编写/审核。本文件与
`scripts/predicates.py` 只做 agent 能做的辅助部分：列出候选谓词、可用的状态
字段和边界情况问题；**不包含任何谓词实现、判定逻辑或数值阈值**。谓词清单、
语义和阈值最终都由用户决定。

## 候选谓词与可用状态字段

| 谓词 | 候选含义（待用户确认） | 主要可用状态字段 |
|---|---|---|
| `lifted` | 物体曾离开支撑面并持续一段时间 | `time_s`、`can_pose`/`object_pose`、`can_velocity`/`object_velocity`、接触字段、`scene` 几何与 `table_z_m` |
| `in_region` | 物体位于场景给定区域/目标范围内 | `time_s`、`can_pose`/`object_pose`、可选速度、`scene` 目标位置/半径/物体尺寸 |
| `inside` | 物体整体位于边界/容器内部（与 `in_region` 的分工待定） | `time_s`、`can_pose`/`object_pose`、可选速度、`scene` 区域或容器几何、物体尺寸 |
| `grasped` | 物体被机器人夹爪/末端抓持 | `time_s`、`contact_offsets`、`contact_pairs`、`contact_distances_m`、`contact_forces`、位姿/速度、`scene` geom 归属集合 |
| `contact` | 两个 geom 集合之间存在接触（可选持续一段时间） | `time_s`、`contact_offsets`、`contact_pairs`、`contact_distances_m`、`contact_forces`、`scene` geom 集合 |

字段命名沿用 data-flywheel 的 `episode_arrays` / `scene` 约定（当前示例为
`can_pose`、`can_velocity`，通用任务可改名如 `object_pose`、`object_velocity`；
最终字段名与含义由用户确认）。接触字段的形状与索引约定见
`references/dataset-format.md`，冻结 `judge.py` 可作为字段名的参考，但不要从其
判定逻辑或常量取值。

## 每个谓词需要用户拍板的边界情况

### 通用问题（各谓词都适用）

- **阈值与持续时间**：数值多少、比较是否含等号、浮点容差 EPS 多大；连续满足的
  持续时间如何计算（首尾样本跨度、样本数还是插值）。
- **采样间隔/窗口**：末端稳定窗口如何定义和取样本（截止点在两样本之间时怎么办）；
  允许的最大采样间隔；时间空洞、短记录如何判。
- **四元数符号**：四元数是 wxyz 还是 xyzw？`q` 与 `-q` 表示同一姿态，差分/比较
  是否取符号不变形式？范数误差如何校验？
- **坐标系**：世界系还是局部系？物体原点是否几何中心？速度是质心速度还是位姿
  原点速度（必要时是否用位姿差分交叉检查）？
- **接触语义**：`contact_pairs` 的 geom 顺序是否无关；哪些 geom 集合算机器人/
  物体/环境；`contact_distances_m` 正负与 0 的语义（正距离近接是否算接触）；
  `contact_forces` 第一维法向力取绝对值还是带符号；切向力/力矩是否参与；是否
  要求同一条接触同时满足距离与力条件；缺失或空接触字段如何解释。
- **物体几何与倾斜投影**：用点、圆柱近似、包围盒还是网格？倾斜时最低点和水平
  投影包络如何计算？是否把倒立与侧倒同样拒绝？
- **输入校验**：缺字段、非有限值、形状错误、重复时间戳等是抛 `ValueError` 还是
  返回 `False`？函数是否必须不修改输入？

### `lifted`

- 抬离高度按中心、底部还是最低点算？是否计入倾斜几何？
- 要求整段轨迹中任一次发生，还是末窗之前发生？会不会要求“抬起后再放下”？
- 是否允许单帧尖峰？持续时间与采样间隔如何配合？

### `in_region`

- 区域形状（圆/矩形/三维体积）及 scene 字段来源。
- 看物体中心、位姿原点还是整个投影？倾斜时的保守包络怎么算？
- 初始已在区域内是否仍要求先离开再回来？

### `inside`

- 与 `in_region` 的语义分工（中心点 vs 整个物体/容器内部）。
- “完全在内部”的近似方式与边界容差。

### `grasped`

- “抓持”是任意机器人 geom 接触、仅夹爪指垫，还是双指同时接触？是否需要最小
  接触点数量？
- 接触阈值、法向力语义、是否要求持续时长/稳定窗口。
- 是否叠加物体随末端运动（姿态/速度一致性）；是否允许依赖任务自定义字段
  （`gripper_opening_m`、`finger_contact_count` 等）。

### `contact`

- geom 集合由参数传入还是从 scene 取；pair 顺序与排除规则（如目标区无碰撞）。
- 距离/法向力语义、持续时长、末窗限制；无接触条目时返回什么。

## 用户填写骨架的方法

1. 编辑 `scripts/predicates.py`：把目标谓词里的
   `raise NotImplementedError("TODO(user): ...")` 替换为你亲手编写的实现和阈值；
   keyword-only 参数目前只是留给用户决定的阈值/条件占位，可增删改名并按需设默认值。
2. 同步更新该谓词的 docstring，写明最终语义、阈值来源和边界取舍。
3. 更新 `scripts/test_predicates.py`：删除或替换
   `test_unfilled_predicate_raises_not_implemented` 占位测试（以及不再适用的骨架
   断言），改为你自己定义的边界与阈值行为测试。
4. 不要修改冻结的 `references/examples/airbot_can/judge/judge.py` 与
   `FROZEN.sha256`；谓词库与冻结判定器保持独立，是否把谓词组合进某个新判定器
   由用户决定和审核。
