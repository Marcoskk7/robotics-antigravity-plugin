# 提案：data-flywheel 基础数据格式迁移到 robomimic HDF5 + 真实任务 LeRobot 导出（含相机）

- 日期：2026-12-18（修订 2：并入用户对 D1–D8 的决定）
- 基线：分支 `foundry` @ `fa71bd9`（与 `origin/main` `70283d0` 内容一致）
- 范围：合并推进 TODO 中「P0-3 LeRobot 导出用在真实任务上」「数据基础格式改为 robomimic HDF5」「数据通用化」三节
- 状态：**设计提案，未改任何生产代码**。第 4 节的文件清单需用户审批后才开工。

## 0. 结论摘要

1. robomimic 官方 HDF5 结构与 TODO 中凭记忆写的字段**大体一致**，有 8 处需要修正或明确（1.3 的 C1–C8）。要点：
   - `env_args` 是 `data` 组上的**属性**（JSON 字符串），文档写 `env_type`，源码读的是 `type`；
   - `model_file` 是**每个 demo 组上的属性**，内容是 XML 字符串；
   - robosuite 的 `states` 是 `[time, qpos, qvel]`，**不含 mocap**；robomimic 对非 robosuite 数据集不做要求；
   - `mask/<key>` 是 demo 组名的 `S` 字节串数组，不是布尔掩码；
   - 官方约定 `actions` 在 `[-1, 1]`，我们存原始 `ctrl`，不满足（用户决定：不在本 skill 里处理，见 D2）；
   - `rewards`、`dones` 可以没有，robomimic 加载时补零。
2. 映射可行，已在本机用真实 door/can 场景探针验证（第 3 节）：完整积分状态写入 HDF5 再重放，误差 0；重放后的任务数组与现有 npz 逐位相等；冻结判定器给出相同判定。
3. 用户决定（2026-12-18）：`model_file` 只存 XML，**不存编译模型、不记模型哈希**，精确重放靠任务 `build()` 在记录的资产 revision 下重建模型；基础文件 `actions` 存原始执行的 `ctrl`，导出不加 `rewards`/`dones`；`states` 存完整积分状态；mixed_fail 单独成文件；不引入 robomimic；`instruction` 必填；两路相机（`wrist_cam` + 新增固定第三人称 `scene_cam`），224×224；不写 npz→HDF5 转换器，用新管线重采。
4. LeRobot `v3.0`（`lerobot==0.7.1`，PyPI 最新）的 `observation.images.<cam>` 视频特征已用官方接口写入、官方 loader 读回验证。两个任务的第三人称相机已在 224×224 下试渲染，能同时看到机械臂和操作对象；加相机不改变动力学（第 3 节）。
5. 文件清单 **34 个文件**：新增 5、修改 28、删除 1（第 4 节）。分 6 个阶段（0–5）推进，每阶段有可执行的验收（第 5 节）。

## 1. robomimic 官方 HDF5 结构（已核实）

### 1.1 来源

- 官方文档「Dataset Structure」：<https://robomimic.github.io/docs/datasets/overview.html>（源文件 <https://github.com/ARISE-Initiative/robomimic/blob/master/docs/datasets/overview.md>）
- `dataset_states_to_obs.py`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/dataset_states_to_obs.py>
- `split_train_val.py`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/split_train_val.py>
- `filter_dataset_size.py`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/filter_dataset_size.py>
- `create_hdf5_filter_key` / `get_env_metadata_from_dataset`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/utils/file_utils.py>
- `SequenceDataset.load_demo_info` / `load_dataset_in_memory`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/utils/dataset.py>
- `EnvType`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/envs/env_base.py>
- `get_env_type`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/utils/env_utils.py>
- 默认 `dataset_keys` / `action_keys` / `hdf5_filter_key`：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/config/base_config.py>
- 动作范围检查：<https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/get_dataset_info.py>
- robosuite 原始 demo 写法：<https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/scripts/collect_human_demonstrations.py>
- robosuite `states` 的扁平定义 `MjSimState.flatten()`：<https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/utils/binding_utils.py>
- 版本：robomimic 最新 release `v0.5.0`（2025-06-27，GitHub API 查询）；PyPI 上的 `robomimic` 只有过时的 `0.3.0`。

以上文件均于 2026-12-18 从 `master` 拉取核对。

### 1.2 官方字段表

| 路径 | 类型 | 官方含义 | 来源 |
| --- | --- | --- | --- |
| `data` | group | 所有轨迹 | overview.md |
| `data.attrs["total"]` | attr int | 全数据集 state-action 样本总数 | overview.md；`dataset_states_to_obs.py` 末尾写入 |
| `data.attrs["env_args"]` | attr JSON 字符串 | 环境元数据。文档写 `env_name`、`env_type`、`env_kwargs`；源码 `EnvRobosuite.serialize()` 写的是 `env_name`、`env_version`、`type`、`env_kwargs`，`get_env_type()` 读 `env_meta["type"]` | overview.md；env_robosuite.py；env_utils.py |
| `data/demo_<i>` | group | 一条轨迹；robomimic 按 `int(name[5:])` 排序 | dataset.py `load_demo_info` |
| `demo.attrs["num_samples"]` | attr int | 本轨迹样本数 | overview.md；dataset.py 用它建索引（**必需**） |
| `demo.attrs["model_file"]` | attr str | MJCF XML 字符串，“仅 robosuite 数据集有” | overview.md；collect_human_demonstrations.py |
| `demo.attrs["ep_meta"]` | attr JSON 字符串，可选 | episode 元数据（robocasa 等用），`dataset_states_to_obs.py` 原样复制 | dataset_states_to_obs.py |
| `demo.attrs["camera_info"]` | attr JSON 字符串，可选 | 相机内外参，`dataset_states_to_obs.py` 在有相机时写入 | dataset_states_to_obs.py |
| `demo/states` | dataset `(N, D)` | 扁平 MuJoCo 状态；**非 robosuite 数据集可为空或占位** | overview.md |
| `demo/actions` | dataset `(N, A)` | 环境动作；约定归一化到 `[-1, 1]` | overview.md；get_dataset_info.py |
| `demo/rewards` | dataset `(N,)` | 奖励 | overview.md；缺失时 dataset.py 补零 |
| `demo/dones` | dataset `(N,)` | 终止信号 | overview.md；缺失时补零 |
| `demo/obs/<key>` | dataset `(N, ...)` | 观测；图像 `uint8`，`(H, W, C)` | overview.md「Storing images」 |
| `demo/next_obs/<key>` | dataset | 下一步观测；`load_next_obs=False` 或 `--exclude_next_obs` 时可省 | dataset_states_to_obs.py；base_config.py |
| `demo/actions_abs`、`demo/action_dict/<k>` | dataset，可选 | 额外动作表示；`dataset_states_to_obs.py` 原样复制 | dataset_states_to_obs.py |
| `mask/<filter_key>` | dataset `S` 字节串 | demo 组名列表，例如 `[b"demo_0", b"demo_19"]` | file_utils.py `create_hdf5_filter_key`：`f[k] = np.array(demo_keys, dtype='S')` |

补充语义：

- `dataset_states_to_obs.py` 只从 `states[0]` 和 `model_file` 恢复初始状态，之后对 `t < N` 用 `reset_to({"states": states[t]})` **逐帧重置**来取观测，只有最后一帧才 `env.step(actions[-1])`。也就是说，官方观测提取默认**不做动力学重放**，而是逐帧设状态。
- 新文件里 demo 组名保持与源文件相同，并 `f.copy("mask", f_out)` 复制过滤键，保证过滤键仍然有效。
- 训练用过滤键：`config.train.hdf5_filter_key` / `hdf5_validation_filter_key`（base_config.py）。

### 1.3 对 TODO 假设的修正（及用户决定后的处理）

| # | TODO 原假设 | 核实结果 | 处理 |
| --- | --- | --- | --- |
| C1 | `data/demo_i/{states,actions,obs}` | 正确。另外 `num_samples` 属性是 robomimic 加载**必需**的；`rewards`/`dones` 可省（加载时补零）；`next_obs` 可省 | 写入器必须写 `num_samples` 和 `data.attrs["total"]` |
| C2 | `model_file` 存编译后的场景 XML | `model_file` 是**每个 demo 组的属性**。探针显示 `MjSpec.to_xml()` 重新编译后与原模型有 1e-16 级数值差异、`site_size` 差 0.001，且 XML 中网格/贴图是相对路径，离开资产缓存无法编译 | D1：只存 XML，作为场景的可读描述；精确重放靠任务 `build()` 在记录的资产 revision 下重建模型，不存编译模型、不记模型哈希 |
| C3 | `env_args` | 是 `data` 组的属性、JSON 字符串；文档说 `env_type`，代码读 `type`。`EnvType` 只有 1/2/3（robosuite/gym/ig_momart） | `type` 和 `env_type` 都写同一个不与官方冲突的值 `0`；`env_kwargs` 写任务名、构建参数、资产 revision。robomimic 不能为我们建环境做 rollout，只能离线训练 |
| C4 | `states` = 完整积分状态 | robosuite 的 `states` 是 `[time, qpos, qvel]`（`MjSimState.flatten()`），**不含 mocap/ctrl/warmstart**；官方对非 robosuite 数据集不做要求 | D3：存完整 `mjSTATE_INTEGRATION`（door 196 维），在 attrs 写各段名称与偏移，第三方工具可按布局切出 `qpos/qvel` |
| C5 | subset25 用 `mask/` 过滤键 | 正确。格式是 demo 组名的字节串数组 | 直接用 |
| C6 | （未提）动作格式 | 官方约定 `actions` 在 `[-1, 1]`，`get_dataset_info.py` 超界会抛异常 | D2：基础文件与导出都存原始 `ctrl`，不归一化；robomimic 训练端自带 `train.action_config[...]["normalization"] = "min_max"`（base_config.py），由下游用户选择 |
| C7 | 判定器标签放属性或 sidecar | 官方没有标签字段；`rewards`/`dones` 是 RL 信号，不是判定器标签 | 标签写 `*.labels.json` sidecar，**不**写 `rewards`/`dones`（D2：下游自行决定）；“禁止标签键”检查扩展到 HDF5 键名与 attrs |
| C8 | 只依赖 h5py | 可行：robomimic v0.5.0 依赖 `huggingface_hub==0.23.4`、`transformers==4.41.2` 等，与 `lerobot 0.7.1` 要求的 `huggingface-hub>=1.31` 冲突 | D5：不安装、不 import robomimic；只按官方结构做检查 |

## 2. 最终映射

### 2.1 文件布局

现在每个变体是一个目录（`clean/`、`noise30/` …）。迁移后：

```text
<output>/
├── clean.hdf5              # 基础数据集（单一来源）
├── clean.labels.json       # 冻结判定器标签 sidecar
├── failures.hdf5           # 预定失败轨迹（真实仿真）
├── failures.labels.json
├── mixed_fail.hdf5         # D4：从 clean/failures 复制 demo 的独立文件
├── mixed_fail.labels.json
├── exports/                # 导出产物（可删可重建）
│   ├── clean_robomimic_obs.hdf5
│   └── clean_lerobot/      # LeRobot v3.0 目录
└── ...                     # 训练/评估结果，与现在相同
```

- `subset25` 不再单独成文件，是 `clean.hdf5` 里的 `mask/subset25`；`noise30` 是 `clean.hdf5` 每个 demo 里的 `action_labels/noise30` 数组。
- 判定器标签只在 sidecar，不写进 HDF5。

### 2.2 `clean.hdf5` 结构

| 路径 | 内容 | 现状来源 |
| --- | --- | --- |
| `data.attrs["total"]` | 样本总数 | 新 |
| `data.attrs["env_args"]` | JSON：`{"env_name": task.name, "type": 0, "env_type": 0, "env_kwargs": {...}}`；`env_kwargs` 含 `instruction`、`control_dt_s`、构建参数、`asset_revisions` | 新 |
| `data.attrs["foundry_schema"]` | `"foundry.robomimic_hdf5.v1"` | 替代 `manifest.schema` |
| `data.attrs["foundry_meta"]` | JSON：`task`、`instruction`、`cameras`、`asset_revisions`（例如 `{"airbot_play_g2": "<rev>", "robosuite": "5ce6643f…"}`，can 为 SimReady revision）、`mujoco_version`、`state_spec=int(mjSTATE_INTEGRATION)`、`state_layout`、`control_dt_s`、`physics_dt_s`、`actuator_names`、`geometry_names`、`qpos_joints`、`ctrl_range`、`manifest_extras` 的内容 | 替代 `manifest.json` 公共字段 |
| `data/demo_<i>` | 第 i 条轨迹，`i` 为采集顺序（0 起） | 替代 `episode_%06d.*` |
| `demo.attrs["num_samples"]` | N（控制步数，door = 560） | 新 |
| `demo.attrs["model_file"]` | `MjSpec.to_xml()` 字符串（D1：场景的可读描述，不用于重建） | 新 |
| `demo.attrs["ep_meta"]` | JSON：`seed`、`scene`、`phase_names`、`wall_seconds`、`max_ik_residual`、`facts`（原 `.facts.json`）、`failure_type`（若有） | 替代 `episode_%06d.json` + `.facts.json` |
| `demo/states` | `(N, S)` float64，第 t 行 = 执行 `actions[t]` **之前**的 `mjSTATE_INTEGRATION` | 替代 `initial_integration_state` + `qpos/qvel` |
| `demo/final_state` | `(S,)` 最后一步之后的状态（用于重放终点校验） | 新（robomimic 会忽略未知键） |
| `demo/actions` | `(N, nu)` float64，**真正执行过的原始** `ctrl`，不归一化（D2） | 原 `ctrl` |
| `demo/action_labels/noise30` | `(N, nu)` float64，带噪动作标签（只用于训练，**从未执行**） | 原 noise30 目录里的 `ctrl` |
| `demo/action_labels/noise30_unclipped_noise` | `(N, nu)` 未裁剪噪声 | 原 `action_noise_unclipped` |
| `demo/expert/phase_id`、`demo/expert/<extra>` | 专家附加量（`phase_id`、`tcp_target_m`、`ik_residual` 等） | 原 npz 同名 |
| `mask/subset25` | 25 条 demo 名（`S` 字节串） | 替代 subset25 目录 |
| `data.attrs["foundry_variants"]` | JSON：noise30 的 `definition`、`rng`、裁剪统计；subset25 的 `selection_seed`、`definition` | 替代变体 manifest 中的说明字段 |

`state_layout`（D3）示例（door，按 MuJoCo `mjtState` 顺序，`size=0` 的段省略）：

```json
[["TIME",0,1],["QPOS",1,9],["QVEL",10,9],["WARMSTART",19,9],["CTRL",28,7],
 ["QFRC_APPLIED",35,9],["XFRC_APPLIED",44,144],["EQ_ACTIVE",188,1],
 ["MOCAP_POS",189,3],["MOCAP_QUAT",192,4]]
```

（每项为 `[段名, 起始偏移, 长度]`；写入时由 `mj_stateSize` 逐段计算，不手填。）

说明：

- 按 D1 去掉所有哈希字段：不再有 `model_sha256`、`npz_sha256`、`source_manifest_sha256`、`labels_sha256`、`judge_sha256` 等。来源关系只记文件名、demo 名和 seed。冻结判定器仍由 `frozen_judge.py` 按 `FROZEN.sha256` 校验——这是判定器自己的冻结机制，不属于数据格式，不改。
- **任务观测数组（`door_angle_rad`、`contact_*`、`handle_pose` 等）不再存盘**，统一由重放生成（2.3）。探针证明重放结果与现在的 npz 逐位相等。
- `phase_name` 字符串改为存 `expert/phase_id` + `ep_meta.phase_names`；can 的 `facts()` 用到 `phase_name`，由重放模块从这两者恢复。
- 写入用 `track_order=True`、gzip+shuffle。
- 不写 `rewards` / `dones` / `obs/`（D2；观测由导出器补）。
- `instruction` 必填（D6）：`Task.instruction` 为空或缺失时 `collect_dataset` 直接抛 `ValueError`；导出器读不到 `foundry_meta.instruction` 也报错。

### 2.3 共享重放模块（单一实现）

新增 `scripts/replay.py`，判定器打分、导出器、重放校验三处**共用**：

```text
replay_demo(task, build_result, demo, *, render=None) -> arrays
  1. 校验 foundry_meta 的 mujoco_version、asset_revisions、state_layout 与当前 build() 一致，
     并校验 nq/nv/nu 和 mj_stateSize 与 states 宽度一致（结构检查，不用哈希）
  2. mj_setState(states[0], mjSTATE_INTEGRATION); mj_forward
  3. 对每个 t：记录 task.state(...)，可选 render(data, t)；写 ctrl=actions[t]；mj_step × ratio；mj_forward
     比对 integration_state 与 states[t+1]（最后一步比对 final_state），误差须 < 1e-12
  4. 返回 task.pack(records) + 初始量（task.initial_arrays）+ ctrl/qpos/qvel/seed/phase_name
```

- 第 3 步逐步比对完整积分状态，是“模型是否被正确重建”的实际检验：资产或构建代码一旦变化，几步之内就会超阈值并报错。这一步替代了原来的模型哈希检查。
- 返回的 `arrays` 字典与现在 `read_episode` 读 npz 得到的字典**键和值都相同**（去掉了 `model_sha256` 这个标量键；两个冻结判定器都不读它，已核对 `judge.py` 文档字符串列出的输入），所以 `judge.py`（不能改）、`task.observe/actions/facts` 都不用改签名。
- 判定器改为在**重放出的轨迹**上打分；探针中 door seed 0 判定结果一致。
- `render` 让导出器在同一次重放里取两路相机帧，不需要第二套循环。
- 与官方 `dataset_states_to_obs.py` 的差别：官方逐帧 `reset_to(states[t])`，我们做**动力学重放并逐步比对**，更严格。

### 2.4 失败轨迹与 mixed_fail（D4）

- `failures.hdf5`：60 条预定失败轨迹（真实仿真），与 clean 相同结构，`ep_meta.failure_type` 标类型。
- `mixed_fail.hdf5`：独立文件，从 clean/failures 复制 200 条 demo（`h5py` 的 `Group.copy`），demo 名按 clean 中的顺序重新编号；`data.attrs["foundry_variants"]` 记来源文件名和被替换的 seed 列表。

### 2.5 导出器

两个导出器都只读基础 HDF5，经 `replay.py` 重放后写出，**不回写**基础文件。默认相机为任务声明的两路：`scene_cam`（第三人称）和 `wrist_cam`，分辨率 224×224（D7）。导出器**不加** `rewards`/`dones`，**不做**动作归一化（D2）。

**robomimic 完整观测版**（`scripts/robomimic_obs_export.py`，纯 MuJoCo 版的 `dataset_states_to_obs.py`）：

- 输入：基础 HDF5、任务、`obs_fn`（低维观测，默认见 2.6）、可选 `filter_key`。
- 输出：新 HDF5，demo 名与源相同，复制 `states`/`actions`/`action_labels`/`mask`/所有 attrs；新增 `obs/state`、`obs/scene_cam_image`、`obs/wrist_cam_image`（`uint8 (N,224,224,3)`，gzip），可选 `next_obs/`；`demo.attrs["camera_info"]` 写两路相机内外参（由 `cam_fovy`、`cam_pos/quat` 计算）；`data.attrs["foundry_export"]` 写源文件名、导出时间、导出脚本名。
- 关于动作归一化：不加 `--normalize-actions`。robomimic 训练端可在配置 `train.action_config` 里设 `"normalization": "min_max"`（base_config.py 注释示例；`robomimic/utils/dataset.py` 实现），下游用户能自己处理；`get_dataset_info.py` 的 `[-1,1]` 检查只是辅助脚本，不影响训练。没有必须保留这个开关的理由。

**LeRobot 版**（改造现有 `scripts/lerobot_export.py`）：

- 输入：基础 HDF5（+ 可选 `filter_key`、`action_label`，例如导出 subset25 或 noise30 标签）、`obs_fn`/`act_fn`、标签 sidecar 路径。
- 特征：`observation.state`（float32）、`action`（float32）、`observation.images.scene_cam` 和 `observation.images.wrist_cam`（`dtype="video"`，`(224,224,3)`，`use_videos=True`）；每帧的 `task` 字段写 `instruction`（LeRobot 的 `task` 就是自然语言指令，进 `meta/tasks.parquet`）；`robot_type="airbot_play_g2"`。
- 旁路文件（在 `meta/` 下，LeRobot 不读，不影响官方 loader）：
  - `meta/foundry_manifest.json`：来源信息（源文件名、`asset_revisions`、`mujoco_version`、lerobot 版本、导出脚本名、相机参数）+ **每条 episode 清单**（`episode_index`、`demo` 名、`seed`、`frames`、`instruction`）；
  - `meta/foundry_labels.json`：成功/失败标签 sidecar（`episode_index → success, conditions, failure_type`），由 `*.labels.json` 转换，**不进 parquet 特征**。
- 读回验证：官方 `LeRobotDatasetMetadata` + `LeRobotDataset(root=...)`；逐帧比对 `observation.state`/`action` 与 `obs_fn/act_fn` 的 float32 值；再用清单找到源 demo，把 LeRobot 中的 `action`（float32）送回 MuJoCo **动力学重放**，用冻结判定器打分，判定应与源标签一致（探针：float32 动作重放 qpos 最大误差 1.1e-7，判定不变）。

### 2.6 通用原始状态导出

TODO「数据通用化」要求不要只用门任务特制的 12 维观测。导出器默认 `obs_fn = generic_state_obs`：每步的 `qpos`、`qvel`（全部关节，含门铰链或罐的自由关节），任务可另传 `obs_fn`。door 和 can 都有一份与任务无关的 state 导出；12 维任务观测作为可选 `obs_fn` 留给闭环 BC。

### 2.7 第三人称相机（D7）

在各自任务的 `build()` 里加一个固定的世界坐标相机 `scene_cam`（`fovy=50`），与已有的 `wrist_cam` 一起作为两路相机。位姿用 `pos` + `xyaxes` 写死（由“相机位置 → 注视点”算出后四舍五入到 4 位）：

| 任务 | `pos` (m) | 注视点 (m) | `xyaxes` |
| --- | --- | --- | --- |
| door | `[-0.45, -0.75, 0.95]` | `[0.38, 0.05, 0.18]` | `[0.694, -0.72, 0.0, 0.3999, 0.3855, 0.8316]` |
| can | `[0.05, -0.80, 0.65]` | `[0.20, 0.0, 0.08]` | `[0.9829, -0.1843, 0.0, 0.1057, 0.5638, 0.8191]` |

- 视角取自左前上方，能同时看到机械臂底座、整条臂和操作对象（门把手与门板 / 罐与绿色目标圈）。这和 P0-4「批次报告关键帧拼图」需要的视角一致，后续报告可以直接复用 `scene_cam`。
- 加相机会改变编译后的模型，所以现有数据需重采（D8 已决定重采）。探针显示加相机后专家轨迹的 `qpos` 与不加时**完全相同**（door seed 0、can seed 0–2，差为 0），即不影响动力学，闭环数字可以与基线直接比较。

### 2.8 `instruction` 文案草稿（D6，待用户确认）

| 任务 | 草稿 |
| --- | --- |
| door | `pull the door open by its handle` |
| can | `pick up the can and place it upright on the green target` |

- 两条都是固定字符串，不随 seed 变化（seed 相关的量已在状态里）。
- door 的专家是“抓住把手往外拉开”，所以用 “pull … open by its handle”；can 的判定器要求罐子直立停在目标圈内，所以写 “upright on the green target”。

## 3. 探针结果（2026-12-18，本机，`/tmp/rmprobe`）

环境：Python 3.13、`mujoco 4.1.0`、`numpy 2.5.5`、`h5py 3.16.0`（PyPI 最新，HDF5 2.0.0，`uv pip install` 无冲突）。LeRobot 探针使用已有 venv（`lerobot 0.7.1`、`av 15.1.0`、`torchcodec 0.17.0`）。另 `uv pip install --dry-run lerobot==0.7.1 mujoco==4.1.0 h5py numpy==2.5.5 torch==2.15.0` 可解析（51 个包），说明 h5py 与 lerobot 能装进同一环境。

| 探针 | 结果 |
| --- | --- |
| door 场景维度 | `nq=9 nv=9 nu=7 nmocap=1`；`mjSTATE_INTEGRATION` 196 维（其中 `XFRC_APPLIED` 144 维恒为 0），`1+nq+nv=19` |
| INTEGRATION 中非零段 | TIME、QPOS、QVEL、WARMSTART、CTRL、EQ_ACTIVE、MOCAP_POS、MOCAP_QUAT |
| 采集 1 条 door 轨迹（现管线） | 0.72 s，560 步 |
| 写 robomimic 结构 HDF5（`states`、`actions`、带噪标签、`mask/subset25`）再重放 | 最大误差 **0.0**；HDF5 199 KB vs 现 npz 267 KB（npz 里还存了任务观测数组） |
| 从 HDF5 重放后 `task.pack` 的所有数组 vs 现 npz | **逐位相等**（0 个键不同） |
| 冻结 door 判定器：原 npz vs 重放轨迹 | 判定相同（`success=True`，`values` 相等） |
| 只用 `time+qpos+qvel`（+mocap、ctrl）起步重放 | 本例误差也为 0；但不保证所有任务成立（warmstart 影响），所以仍存完整 INTEGRATION |
| 重放 + `task.state` + `pack` 耗时 | 约 0.09 s/条 → 200 条约 20 s，闭环额外开销可接受 |
| 编译模型（MJB）大小 | 约 30.9 MB（网格占主）；D1 决定不存 |
| `MjSpec.to_xml()` → 重新编译 | 与原模型不完全相同：`geom_pos` 等 1e-16 级、`site_size` 差 0.001、路径表不同；XML 中 37 处 `file=` 是相对路径（meshes 与 `../textures`），需要资产缓存。所以 XML 只作描述，重建靠 `build()` |
| `mj_saveLastXML` | 不可用（模型来自 `MjSpec`，报 “No XML model loaded”） |
| HDF5 属性大小 | 2 MB 字符串属性可写（h5py 3.16 / HDF5 2.0），20 KB 的 XML 无压力 |
| HDF5 写入确定性 | 同输入重写两次字节一致 |
| 离屏渲染 `wrist_cam` | 可用（`ncam=1`）；560 帧 128×128 约 1.3 s，224×224 约 1.7 s |
| LeRobot v3.0 视频特征 | `create(use_videos=True)` + `observation.images.wrist_cam`（`dtype="video"`）写 2 条×30 帧，官方 loader 读回：`codebase_version v3.0`、`video_keys` 正确、图像张量 `(3,128,128) float32`，像素值与写入一致；目录多出 `videos/observation.images.wrist_cam/chunk-000/file-000.mp4` |
| float32 动作重放（模拟 LeRobot 往返） | qpos 最大误差 1.1e-7、门角 1.9e-8；判定不变 |
| 第三人称相机 `scene_cam` 试渲染（224×224，2.7 的位姿） | door、can 各取 seed 0 专家轨迹的首、中、末三帧，`scene_cam` 与 `wrist_cam` 并排检查：`scene_cam` 能同时看到臂、门把手和门板 / 罐和目标圈，`wrist_cam` 能看到把手或罐。第一版位姿（更靠前）会切掉臂的底座，已调整 |
| 加 `scene_cam` 是否影响动力学 | door seed 0、can seed 0–2：加与不加相机，专家轨迹 `qpos` 差为 **0** |

探针脚本留在 `/tmp/rmprobe/scripts/`（`probe_door.py`、`probe_xml*.py`、`probe_judge.py`、`probe_state.py`、`probe_render.py`、`probe_lerobot.py`、`probe_f32.py`、`probe_det.py`、`probe_cam.py`、`probe_caminv*.py`；拼图在 `/tmp/rmprobe/out/airbot_{door,can}_cams.png`），不进仓库。

LeRobot 版本与 API 依据：

- PyPI `lerobot` 最新 `0.7.1`（<https://pypi.org/project/lerobot/>），`CODEBASE_VERSION = "v3.0"`（`lerobot/datasets/dataset_metadata.py`）。
- v3.0 格式文档：<https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx>（`meta/info.json`、`meta/stats.json`、`meta/tasks.parquet`、`meta/episodes/`、`data/` parquet、`videos/` MP4 分片）。
- 官方 API：`LeRobotDataset.create(repo_id, fps, features, root, robot_type, use_videos, ...)`、`add_frame(dict)`（含 `task` 字符串）、`save_episode()`、`finalize()`；读取 `LeRobotDataset(repo_id, root=...)`、`LeRobotDatasetMetadata`（0.7.1 源码 `lerobot/datasets/lerobot_dataset.py`）。

## 4. 文件清单（需用户审批）

根目录 `plugins/foundry/skills/data-flywheel/` 下记作 `DF/`。按 D1，所有条目都**不新增**哈希字段，并删掉现有的数据哈希字段与哈希校验（`model_sha256`、`npz_sha256`、`source_manifest_sha256`、`labels_sha256` 等）；冻结判定器的 `FROZEN.sha256` 校验保持不变。

### 4.1 通用模块 `DF/scripts/`

| # | 路径 | 类型 | 改动内容 |
| --- | --- | --- | --- |
| 1 | `DF/scripts/dataset.py` | 修改（重写） | 去掉 npz/目录式读写和 `sha256`；改为 robomimic HDF5 读写：`write_demo`、`read_demo`（返回 `states/final_state/actions/action_labels/expert/ep_meta`）、`read_meta`、`write_filter_key`/`read_filter_key`、`list_demos`（按 `int(name[5:])` 排序，可选 filter key）、`copy_demos`（给 mixed_fail 用）、`assert_no_task_labels`（检查 HDF5 键名与 attrs）、`state_layout(model)`；保留 `write_json` |
| 2 | `DF/scripts/replay.py` | **新增** | 2.3 的共享重放：`replay_demo(...)` 返回与旧 npz 同构的 `arrays`，逐步比对积分状态，可选 `render`；`verify_dataset_replay(...)` 汇总；`integration_state` 从 `episode.py` 迁入 |
| 3 | `DF/scripts/collect.py` | 修改 | `collect_episode` 记录每步积分状态，写 HDF5 demo（不再写任务观测数组、npz、facts.json、episode json）；`facts` 在采集时由 pack 结果算出写入 `ep_meta`；`collect_dataset` 写 `data.attrs`（含 `asset_revisions`），`instruction` 缺失时抛 `ValueError`；删除 `replay_dataset_episode`（迁到 `replay.py`）和模型哈希 |
| 4 | `DF/scripts/degrade.py` | 修改 | `write_noise_dataset` → 在 clean 文件里加 `action_labels/noise30`；`write_subset_dataset` → 写 `mask/subset25`；`mix_failed_dataset` → 生成独立的 `mixed_fail.hdf5`（复制 demo）；变体说明写 `data.attrs["foundry_variants"]`；删掉来源哈希 |
| 5 | `DF/scripts/train_student.py` | 修改 | `load_dataset(path, obs_fn, act_fn, *, task, build_result, filter_key=None, action_label=None, ...)`：从 HDF5 读 demo，经 `replay.py` 得到 `arrays` 再调 `obs_fn/act_fn`；`action_label="noise30"` 时用带噪标签替换 `arrays["ctrl"]` 传给 `act_fn` |
| 6 | `DF/scripts/evaluate.py` | 修改（小） | 导入改为 `from replay import integration_state`；`rollout` 返回的 `arrays` 去掉 `model_sha256` 键，其余不变 |
| 7 | `DF/scripts/episode.py` | **删除** | 旧 `Recorder`/`replay_episode`（npz+json），只有 `test_flywheel.py::test_recorder_replay` 在用；`integration_state` 迁入 `replay.py`，`model_hash` 不再需要 |
| 8 | `DF/scripts/task.py` | 修改（小） | `schema` 默认值改为 `foundry.robomimic_hdf5.v1`；`Task` 新增**必填** `instruction: str` 和 `cameras: tuple[str, ...] = ()`、`asset_revisions: Mapping[str, str]`；`build()` 返回值从 4 元组 `(model, robot, properties, model_hash)` 改为 3 元组 `(model, robot, properties)` |
| 9 | `DF/scripts/lerobot_export.py` | 修改（重写） | 输入改为基础 HDF5；经 `replay.py` 取 obs/act 和两路相机帧（224×224）；`observation.images.scene_cam`/`wrist_cam` 视频特征；`instruction` 作 `task`；`meta/foundry_manifest.json`（每条清单 + 来源）与 `meta/foundry_labels.json`；支持 `filter_key`、`action_label`；删掉哈希字段 |
| 10 | `DF/scripts/robomimic_obs_export.py` | **新增** | 2.5 的纯 MuJoCo `dataset_states_to_obs` 等价物（两路相机、`camera_info`，无 `rewards`/`dones`、无动作归一化） |
| 11 | `DF/scripts/test_flywheel.py` | 修改 | toy 任务测试改为 HDF5：采集→重放、篡改 `states`/`actions` 或改模型被逐步比对拒绝、缺 `instruction` 报错、noise30/subset25/mixed_fail 表示、训练+rollout；删除 `Recorder` 测试 |
| 12 | `DF/scripts/test_replay.py` | **新增** | 重放模块单测：逐位一致、篡改被拒、`asset_revisions`/`state_layout` 不一致被拒、`render` 帧数、返回键与旧 npz 一致 |
| 13 | `DF/scripts/test_lerobot_export.py` | 修改 | toy 任务改从 HDF5 导出（toy 场景加一个相机）；新增相机特征、`instruction`、标签 sidecar、`filter_key` 用例；官方 loader 读回 + float32 动作重放 |
| 14 | `DF/scripts/test_robomimic_obs_export.py` | **新增** | 导出后按官方结构检查：`num_samples`、`total`、`env_args` 可 `json.loads` 且含 `type`、`mask` 复制、图像 `uint8 (N,H,W,3)`、`camera_info`、无 `rewards`/`dones`；不 import robomimic |

### 4.2 示例 `DF/references/examples/airbot_door/`

| # | 路径 | 类型 | 改动内容 |
| --- | --- | --- | --- |
| 15 | `.../airbot_door/closed_loop_data.py` | 修改 | 用 `dataset.py`/`replay.py` 新接口；`score_episode` 在重放轨迹上打分；`verify_replay`、`assert_no_task_labels`、failures/mixed 构建改 HDF5；删掉 `model_sha256` 一致性检查（改为比较 `asset_revisions`） |
| 16 | `.../airbot_door/closed_loop_student.py` | 修改 | `load_student_dataset` 改为“文件 + filter_key/action_label”：clean → `clean.hdf5`；noise30 → `clean.hdf5` + `action_label="noise30"`；subset25 → `clean.hdf5` + `filter_key="subset25"`；mixed_fail → `mixed_fail.hdf5`；checkpoint/记录里的 `model_sha256` 去掉 |
| 17 | `.../airbot_door/closed_loop_pipeline.py` | 修改 | 阶段输出路径改为 `*.hdf5` / `*.labels.json`；去掉 `model_sha` 上下文与校验；新增可选导出阶段（`--export lerobot,robomimic_obs`），默认关闭，不影响闭环数字 |
| 18 | `.../airbot_door/closed_loop_report.py` | 修改 | `dataset_manifest_info` 改为记文件名与 demo 数；删掉 `dataset_manifest_sha256`、`model_sha256`、`labels_sha256`；源码哈希表 `source_sha256` 的去留见 6.2 的 Q2 |
| 19 | `.../airbot_door/run_closed_loop.py` | 修改（小） | 文档字符串与导入；导出参数透传 |
| 20 | `.../airbot_door/task.py` | 修改 | `build()` 中加 `scene_cam`（2.7 的位姿）；`make_task` 填 `instruction`（2.8）、`cameras=("scene_cam", "wrist_cam")`、`asset_revisions`（AIRBOT + robosuite revision）；`build()` 改返回 3 元组，删掉 `from episode import model_hash`。**不改 `judge/`** |
| 21 | `.../airbot_door/test_closed_loop.py` | 修改 | 合成 episode 的测试从写 npz 改为写 HDF5 demo；标签泄漏检查改为 HDF5 键；加 `scene_cam` 存在性检查 |
| 22 | `.../airbot_door/README.md` | 修改（小） | 产物路径：`clean/` 目录 → `clean.hdf5`；noise30/subset25 的新表示；两路相机与导出参数 |

### 4.3 示例 `DF/references/examples/airbot_can/`

| # | 路径 | 类型 | 改动内容 |
| --- | --- | --- | --- |
| 23 | `.../airbot_can/closed_loop_data.py` | 修改 | 同 #15 |
| 24 | `.../airbot_can/closed_loop_student.py` | 修改 | 同 #16 |
| 25 | `.../airbot_can/closed_loop_pipeline.py` | 修改 | 同 #17 |
| 26 | `.../airbot_can/closed_loop_report.py` | 修改 | 同 #18 |
| 27 | `.../airbot_can/run_closed_loop.py` | 修改（小） | 同 #19 |
| 28 | `.../airbot_can/task.py` | 修改 | 同 #20（`scene_cam` 用 2.7 中 can 的位姿；`asset_revisions` 为 AIRBOT + SimReady `CAN_REVISION`）；`facts()` 用到的 `phase_name` 由 `replay.py` 恢复，`facts()` 本身不改 |
| 29 | `.../airbot_can/test_closed_loop.py` | 修改 | 同 #21 |
| 30 | `.../airbot_can/README.md` | 修改（小） | 同 #22 |

### 4.4 文档

| # | 路径 | 类型 | 改动内容 |
| --- | --- | --- | --- |
| 31 | `DF/references/dataset-format.md` | 修改（重写） | 改为 `foundry.robomimic_hdf5.v1` 规范：第 2 节映射表、`state_layout`、与官方字段的对应和差异、重放契约（逐步比对代替哈希）、`instruction` 必填、引用链接 |
| 32 | `DF/references/lerobot-format.md` | 修改 | 输入改 HDF5；两路相机、`instruction`、标签 sidecar、每条清单；删除“State + action only”限制和哈希字段说明；依赖加 `h5py`，mujoco 版本统一为 4.1.0 |
| 33 | `DF/references/robomimic-export.md` | **新增** | 完整观测导出的用法、与官方 `dataset_states_to_obs.py` 的差异（动力学重放 vs 逐帧重置）、相机参数、下游自行做动作归一化/`rewards`/`dones` 的说明 |
| 34 | `DF/SKILL.md` | 修改 | 脚本表与参考表更新（`replay.py`、`robomimic_obs_export.py`、删除 `episode.py`）；`Task` 新字段；依赖加 `h5py` |

**合计 34 个文件**：新增 5（#2、#10、#12、#14、#33），删除 1（#7），修改 28。

**明确不改**：两个示例的 `judge/judge.py`、`judge/FROZEN.sha256`、`judge/test_judge.py`、`judge/README.md`（冻结判定器）；`scripts/predicates.py`、`scripts/test_predicates.py`、`scripts/frozen_judge.py`；`train_seeds.json`/`held_out_seeds.json`；其他 skill（包括 `airbot-play-g2`、`asset-intake`）；仓库顶层 `assets/`。

## 5. 分阶段推进与验收

每阶段结束都跑一遍该阶段的测试，通过后再进下一阶段。阶段 0 的基线数字是全程的对照。

### 阶段 0：记录基线（不改代码）

- 在 `foundry` 现状下，door 和 can 各跑一次完整闭环（`run_closed_loop.py`），保存 `results.json`、`wilson_table.md`、`student_data.json`、各 `labels.json`。
- 另存每条 episode 的“任务数组摘要”：`task.pack` 结果各键的 SHA-256（只作本次迁移的对照，不进任何数据文件）。
- 验收：基线文件齐全，记录 commit、mujoco/numpy/torch 版本。

### 阶段 1：基础格式与共享重放（#1、#2、#3、#7、#8、#11、#12，以及 #6、#13、#20、#28 中 `from episode import ...` 和 `build()` 返回值的改动——删除 `episode.py` 前必须先改）

- 验收：
  - `test_replay.py`、`test_flywheel.py` 通过；
  - door、can 各采 3 个 seed（此时已含 `scene_cam`），HDF5 重放后 `task.pack` 各键摘要与阶段 0 **完全相同**（相机不影响动力学，见 2.7）；
  - 按 1.2 官方字段表做结构检查（`num_samples`、`total`、`env_args` 可解析、`mask` 为 `S` 字节串）；
  - 缺 `instruction` 的任务采集时报错。

### 阶段 2：变体、训练读取、判定器改在重放上打分（#4、#5、#15–#18、#21、#23–#26、#29，以及 #20、#28 的其余改动）

- 验收：
  - 两个示例的 `test_closed_loop.py` 通过；
  - door、can 完整闭环重跑：各 `labels.json` 中 `success/conditions/values` 与阶段 0 **逐条相等**；训练用的 `x/y` 数组逐位相同；`results.json` 中成功率、Wilson 区间、条件计数、`all_degraded_gap_at_least_20pp`、训练 MSE **数字一致**（比较时排除被删掉的哈希字段和耗时）。

### 阶段 3：LeRobot 导出（含两路相机）（#9、#13、#19、#27、#32，以及 #17、#25 的导出阶段）

- 验收：
  - `test_lerobot_export.py` 通过（toy，含视频特征）；
  - **door clean 数据集**真实导出：官方 `LeRobotDataset(root=...)` 读回，`total_episodes=200`、`total_frames=200×560`、`video_keys` 为两路相机、图像 `(3,224,224)`、`task` 等于 `instruction`；逐帧比对 state/action；全部 200 条用 LeRobot 中的 float32 `action` 动力学重放 + 冻结判定器打分，判定与 `clean.labels.json` 一致；
  - `meta/foundry_manifest.json` 每条清单的 `seed` 与源 demo `ep_meta.seed` 对应，`meta/foundry_labels.json` 与源标签一致。
  - 这一步完成 TODO P0-3 的完成标准。

### 阶段 4：robomimic 完整观测导出（#10、#14、#33）

- 验收：`test_robomimic_obs_export.py` 通过；door clean 导出后按官方结构检查通过，`obs/scene_cam_image`、`obs/wrist_cam_image` 为 `uint8 (560,224,224,3)`，`mask/subset25` 被复制，没有 `rewards`/`dones`。

### 阶段 5：文档与清理（#22、#30、#31、#34）

- 验收：`grep -rn "npz\|foundry.dataset.v1\|episode_%06d\|model_sha256" plugins/foundry/skills/data-flywheel` 只剩迁移说明里的历史提及；`SKILL.md` 脚本表与实际文件一致；全部测试再跑一遍。

## 6. 决策记录、待定问题与风险

### 6.1 已决定（用户，2026-12-18）

| # | 决定 |
| --- | --- |
| D1 | `model_file` 只存 XML；不存编译模型，不记模型哈希。精确重放靠任务 `build()` 在记录的资产 revision 下重建模型 + 逐步状态比对 |
| D2 | 基础文件 `actions` = 原始执行的 `ctrl`；导出不加 `rewards`/`dones`，也不做动作归一化（下游自行处理） |
| D3 | `states` 存完整积分状态（door 196 维），段布局写入 attrs |
| D4 | mixed_fail 为独立文件，复制 demo |
| D5 | 不安装、不 import robomimic，只做结构检查 |
| D6 | `instruction` 必填，缺失即报错；文案草稿见 2.8 |
| D7 | 两路相机：`wrist_cam` + 每个任务 `build()` 中新增的固定第三人称 `scene_cam`；224×224 |
| D8 | 不写 npz→HDF5 转换器，用新管线重采 |

### 6.2 仍待确认

- **Q1 instruction 文案**：2.8 的两条草稿是否采用。
- **Q2 结果报告里的源码哈希**：`closed_loop_report.py` 的 `source_sha256`（记录各脚本文件哈希，用来证明结果由哪版代码产生）不属于数据格式。D1 说“哈希太多影响可读性”——是否也删掉它？建议保留（它只出现在 `results.json` 里，是结果可复现的唯一证据），如果删掉，就改为记 git commit。
- **Q3 `scene_cam` 位姿**：2.7 的两个位姿是按试渲染定的，拼图在 `/tmp/rmprobe/out/airbot_{door,can}_cams.png`，请过目；如需与 P0-4 报告共用别的角度，在阶段 1 前定下来（定了之后再改需要重采）。

### 6.3 风险

- **R1 不记模型哈希**：资产或构建代码在同一 revision 下发生细微变化时，不会在加载时直接报“模型不同”，只能靠逐步重放比对在运行时发现（报错信息是“第 k 步状态误差超阈值”，定位不如哈希直接）。
- **R2 MuJoCo 版本漂移**：精确重放依赖同一 mujoco 版本（当前 4.1.0）；`foundry_meta` 记录版本，不一致就拒绝重放。现有 LeRobot 测试文档写的是 `mujoco 3.17.0`，需统一到同一个 venv。
- **R3 判定器输入不变**：冻结判定器不能改，只能保证 `replay.py` 返回的 `arrays` 与旧 npz 字典同构。探针只验证了 door seed 0；阶段 1/2 的全量逐键比对兜底。can 的 `phase_name` 需从 `phase_id` 恢复，dtype 要与旧 npz（`<U...`）一致。
- **R4 “闭环数字不变”的口径**：比较成功率、Wilson 区间、条件计数、训练 MSE；排除被删的哈希字段和耗时。训练数组必须逐位相同，否则 torch 确定性训练会给出不同模型。
- **R5 视频有损压缩**：LeRobot 视频是 MP4，像素不是逐位还原；往返验证只逐位比对 state/action，图像只检查形状、帧数，并做一次均值误差检查。
- **R6 渲染环境**：macOS 离屏渲染可用；lab30 等无显示的服务器需要 `MUJOCO_GL=egl` 或 `osmesa`。导出器渲染失败时明确报错，不静默跳过相机。
- **R7 体积与耗时**：基础文件很小（door 每条约 200 KB，200 条约 40 MB，mixed_fail 再加约 40 MB）。robomimic 完整观测版两路 224×224：每条原始约 2×560×150 KB ≈ 170 MB，gzip 后会小一些，200 条仍是 GB 级，所以导出默认关闭，只在需要时跑。LeRobot 版是 MP4，很小。渲染两路 224 约 3.4 s/条，200 条约 11 分钟。
- **R8 HDF5 并发写**：h5py 默认不支持多进程同时写一个文件；现管线单进程采集，不受影响。
