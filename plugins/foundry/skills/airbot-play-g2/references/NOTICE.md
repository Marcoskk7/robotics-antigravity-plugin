# AIRBOT Play + G2 资产来源与许可证

## 单臂 `airbot_play_g2.xml`

`assets/airbot_play_g2/airbot_play_g2.xml` 派生于 FYP 原资产
`assets/airbot_dual_description/mjcf/airbot_play_g2_single.xml`；
`assets/airbot_play_g2/meshes/` 的 34 个 STL 为该 XML 引用的网格，逐字节复制，未修改。
原包 `package.xml` 声明 Apache-2.0，维护者为 jpy（见保留的
`assets/airbot_play_g2/SOURCE_package.xml`）。原包未附独立 LICENSE/NOTICE 或版权年份声明；
这里附上仓库现有 Apache License 2.0 全文 `assets/airbot_play_g2/LICENSE`，不虚构版权归属。
原始 XML 和每个网格的 SHA-256 见 `assets/airbot_play_g2/provenance.json` 与
本 skill 的 `references/provenance.json`。

2026-12-14 FYP 修改仅作用于本地 XML 副本：
G2 三个碰撞网格启用、两指互碰排除、添加 tcp site、ready keyframe、
椭圆摩擦锥与 tuned 接触参数；模型名称和来源注释也相应更新。
没有修改 FYP 原文件。

## 双臂 `airbot_dual.xml`

`assets/airbot_play_g2/airbot_dual.xml` 派生于 FYP 原资产
`assets/airbot_dual_description/mjcf/airbot_dual.xml`（同一批 34 个 STL 网格，沿用
`left_` / `right_` 前缀、左右腕相机与 ZED 相机）。源双臂 XML 的 SHA-256 记在
`provenance.json` 的 `original_dual_xml_sha256`。

2026-12-15 FYP 修改仅作用于本地 XML 副本：
- G2 碰撞网格（左右臂各 3 个）显式设为 `contype=1 conaffinity=1 condim=4
  friction="1 0.005 0.0001"`（与单臂一致）；
- 选项 `integrator="implicitfast" cone="elliptic" impratio="10"`；
- 添加 `left_tcp` / `right_tcp` site（`0 0 0.145`，与单臂一致）；
- 添加双臂 `ready` keyframe（每臂 `READY_Q` + 两指 `0.035`）；
- 模型名改为 `fyp_airbot_play_g2_dual`，并更新来源注释。

源双臂文件里的两指互碰排除、base_link/link1 排除（共 4 条）、两条 G2 equality、
臂体/相机/安装板碰撞网格保持原样（源双臂生成时启用了碰撞，而源单臂关闭；
foundry 单臂只启用了 3 个 G2 碰撞网格，双臂保留了臂体碰撞）。
没有修改 FYP 原文件。

## 探针

`scripts/grasp_probe.py` 的单臂 IK 和动作流程派生于 FYP 的只读 S0 `probe.py`，
双臂流程沿用同样步骤。它们的几何检查仅用于探针比较：**探针检查，非判定器**。
