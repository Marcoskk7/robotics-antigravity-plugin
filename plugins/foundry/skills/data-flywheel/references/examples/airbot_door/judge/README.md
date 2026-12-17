# 开门判定器（已冻结）

- `judge.py` 于 2026-12-17 编写并冻结；之后不得修改。哈希见 `FROZEN.sha256`，校验：`cd plugins/foundry/skills/data-flywheel/references/examples/airbot_door/judge && shasum -a 256 -c FROZEN.sha256`。
- 本文件由 agent 按用户 2026-12-17 的明确指示（“由你手写并冻结判定器”）起草并冻结，属于对 `AGENTS.md` 默认“用户手写判定器”规则的一次特批例外。
- 成功条件（全部为真）：`initial_closed`（初始门角接近 0，容差 0.01 rad）、`observed_window`（末尾至少 0.5 s，采样间隔不超过 0.05 s）、`opened`（最大门角 ≥ 0.30 rad）、`held_open`（末尾 0.5 s 内门角始终 ≥ 0.30 rad）、`angular_still`（末尾角速度与相邻角度差分速度均 ≤ 0.05 rad/s）、`released`（末尾没有法向力 > 0.02 N 且距离 ≤ 0 的机器人—门接触）。
- 输入契约：`time_s`、`door_angle_rad`、`door_angular_velocity_rad_s`、`contact_offsets`、`contact_pairs`、`contact_distances_m`、`contact_forces`（第一维为法向力）；`scene` 提供 `robot_geom_ids` 与 `door_geom_ids`。判定器不读取控制量或专家阶段标签，不修改输入；格式错误抛 `ValueError`。
- `test_judge.py` 只使用自包含合成轨迹，不依赖采集数据。运行：`python -m pytest -q test_judge.py`。
