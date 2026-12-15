# AIRBOT Play + G2 资产来源与许可证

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

`scripts/grasp_probe.py` 的 IK 和动作流程派生于 FYP 的只读 S0 `probe.py`。
它的几何检查仅用于复现 S0 数据：**探针检查，非判定器**。
