# xArm6 + UFACTORY xArm Gripper 资产来源与许可证

`assets/xarm6_ufactory/` 由两套 BSD-3-Clause 资产派生，2026-12-15 由
`scripts/build_xarm_mjcf.py` 本地生成；原始资产未作修改。

## 机械臂与桌架

- 来源：FYP 本地资产 `assets/dualxarm_description`（URDF
  `urdf/dualxarm_relative_paths.urdf`，`package.xml` 声明 BSD-3-Clause，保留为
  `assets/xarm6_ufactory/SOURCE_package.xml`）。
- `xarm6_link1..6`、`xarm6_link_base`、`table`、`stand_link` 及其 `_col` 凸包网格
  逐字节复制自原包 `meshes/` 与 `meshes/collision/`，仅重命名（`base_link.STL`
  → `table.stl`，见 provenance.json 的源文件哈希）。
- 同一 URDF 生成两个变体：`xarm6_single.xml`（只含左臂，去掉 `left_` 前缀，原点
  安装，无桌架）和 `xarm6_dual.xml`（桌架 + 左右双臂）。

## 夹爪

- 来源：Google DeepMind MuJoCo Menagerie `ufactory_xarm7`
  （<https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7>），
  Copyright UFACTORY Inc.，BSD-3-Clause；原文见 `assets/xarm6_ufactory/LICENSE`。
- `ufactory_xarm7/hand.xml` 的 UFACTORY xArm Gripper 子树原样搬入：机身与连杆
  几何/惯性、6 个 `range 0..0.85` 关节、垫块长方体（friction `0.7/0.6`、
  `priority=1`、`solimp 0.95 0.99 0.001`、`solref 0.004 1`）、8 条接触排除、
  `split` 固定肌腱、3 条 equality（2 connect + 1 joint）与 `ctrlrange 0..255`
  执行器。7 个夹爪网格重命名为 `xgripper_*.stl`（避开 `base_link` 大小写冲突）。
- 挂载：夹爪基座接在 `link6` 末端，`pos="0 0 0" quat="0 0 0 1"`（绕 Z 转 180°）；
  `tcp` site 取 Menagerie `link_tcp` 的偏移 `0 0 0.172`。

## 本地修改

- URDF 转为 MJCF 文本：保留 inertial（`fullinertia`）、关节轴向/范围/原点；
  视觉网格 `group=2` 不参与碰撞，碰撞凸包 `group=3`；机械臂执行器按 Menagerie
  xarm7 的先例设为位置伺服（增益 1500/1000/800，阻尼 10/5/2），关节
  `armature=0.1 frictionloss=1`。
- 添加 `ready` keyframe（单臂/双臂 IK 解，见 build 脚本常量）；双版本含前缀命名
  （`left_joint1`、`left_tcp` 等）。
- 接触选项与 `airbot-play-g2` 一致：`cone="elliptic" impratio="10"`（默认
  pyramidal/impratio=1 时夹爪抓方块会缓慢滑落），`integrator="implicitfast"`。
- `scripts/grasp_probe.py` 的 IK 和动作流程沿用 `airbot-play-g2` 的探针写法，
  按 xArm 夹爪垫块位置下探 1 cm。它的几何检查仅用于探针比较：**探针检查，非判定器**。
