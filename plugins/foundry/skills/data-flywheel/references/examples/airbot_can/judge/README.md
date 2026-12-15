# 抓罐放置判定器（已冻结）

- `judge.py` v2 于 2026-12-14 经用户审查后冻结；之后不得修改。哈希见 `FROZEN.sha256`，校验：`cd plugins/foundry/skills/data-flywheel/references/examples/airbot_can/judge && shasum -a 256 -c FROZEN.sha256`。
- 由隔离上下文的 Codex 起草，用户审查确定两点：不要求抬起期间持续接触；`released` 只计距离 ≤0 且法向力 >0.02 N 的机器人—罐接触。
- `test_judge.py` 的真实数据测试读 `data/clean/`；`data` 是指向 `../d1/generated` 的软链接（已 gitignore），因此现在跑的是 AIRBOT 示范。`d1/run.sh` 会先校验冻结哈希再跑这些测试。详细定义见 `REPORT_judge.md`（报告里的 200 条结果来自起草时的 FR3 示范）。
