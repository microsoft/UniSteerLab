# 真机 Action-Expert success-label AWR

入口仍是 `src.tool.inference_server`、`src.tool.train_server` 和原有多卡
`src.tool.train_worker`。`online_trainer: action_awr` 选择新 trainer，未设置时仍是 SFT。
不新增 HTTP 服务，不修改控制代码。首版支持原生 Pi0.5、双相机、单帧 proprio。

## 推理、记录与上传

- 原生 Pi0.5 推理：独立标准高斯 `[1,50,32]`，预测 50 步，控制端只执行前 10 步。
  全程不加载 noise actor，也不 repeat 32D noise。
- 控制端沿用现有 `use_dsrl: true`、`exec_steps_per_chunk: 10`、非 RTC 模式，
  请求 `/act_dsrl_full`。这里复用该接口及其 decision 记录格式，返回的动作来自原生 policy。
  普通 `/act` 仍可用于原生推理，但不产生 Action AWR 所需的 decision 关联。
- Infer 将该次请求的 primary/wrist、raw proprio、instruction、value state、完整 source noise、
  **归一化的完整 50-step 预测 target** 写到 `INFERENCE_CACHE_DIR/action_awr_predictions/`。
  用控制端已经保存的 `(state, noise_action)` 精确关联，而非用请求次数推测 observation。
- `/rollout_complete` 将关联文件放入每条轨迹的 `action_awr_records/`，并在已有
  `dsrl_episode.msgpack` decision 中加入相对路径。沿用 model/human 分段与上传流程。
  Mixed 轨迹接管前的 model 段标为失败，human 段沿用现有成功监督标签；reset 优先判失败。
- Train server 接收 model 和 human 目录。Model 使用当次预测的完整 target；
  human 使用现有 `FinetuneDataset` 与 OpenPiAdapter 处理动作，stride=10，尾部不足 50 步用 mask。
  不将连续执行的 50 步伪装成同一次 model prediction，不做 human inverse。

旧 model rollout 若未记录完整预测 target，不能用于该模式；缺少关联记录会明确报错。
Infer 和 train 必须使用一致的相机映射、归一化统计与 tokenizer 配置。
不要从上传文件中排除 `action_awr_records/`，也不要在 round 完成前清理 infer prediction cache。

## 训练语义与默认参数

参考配置：`config/online_action_awr_openpi_pi05_insert_hard0802.yaml`。
其初始 checkpoint 和 statistics 路径仍使用当前 Insert Hard 配置；其他真机任务需要同时修改两者。

| 参数 | 默认值 |
| --- | --- |
| 训练范围 | 冻结 VLM/vision；更新原生 action expert、action projections、time MLP |
| Action loss | 原生 flow matching，success-label active mean |
| Actor / value LR | `1e-5` / `2e-5` |
| AdamW | betas `(0.9, 0.95)`，epsilon `1e-8`，weight decay `0.01` |
| Gradient clip | `1.0` |
| Replay minibatch | 全局 64；success/failure 各 32 |
| 单卡 microbatch | 4，通过梯度累积达到全局 batch |
| Value | state-only、4×512、16-bin distributional value，范围 `[0,1]` |
| Reward / return | 成功 terminal reward=1，其余=0；失败全 0；MC return，gamma=`0.99` |
| AWR 权重 | `min(exp(clip((return - V.detach()) / 0.5, -20, 20)), 20)` |
| 更新预算 | `actor_update_ratio=1`，`additional_value_update_ratio=1` |
| Replay 容量 | success/failure 各 8192 chunks，按完整 episode 淘汰 |
| AMP | BF16；可训练参数为 FP32 |

Action loss 为 `mean_success(weight.detach() * per_sample_flow_loss)`，按成功样本数取平均，
不按整个 mixed batch 或权重之和归一化。失败样本只训练 value。
Model 的全有效 chunk 直接调用原生 `policy(batch, reduction="none")`；human 的 padding
使用原生 unreduced flow loss，再仅对有效 timestep 和真实 action 维度求平均。

Return、AWR weight、更新次数计算复用 Noise AWR 的共享函数。
新增 C 个 chunks 时：

```
actor_updates = max(1, floor(actor_update_ratio * C / 64 + 0.5))
extra_value_updates = floor(additional_value_update_ratio * C / 64 + 0.5)
total_value_updates = actor_updates + extra_value_updates
```

先执行 extra value warm-up，再每次更新 action expert 和 value。
success/failure 任一侧为空时只存数据和 checkpoint，等两侧都有数据再训练。
更新量由新增数据计算，不使用 SFT 的每轮固定更新次数/总步数上限。
这是保守的 action-expert 起跑预算，**不宣称与已有 Noise AWR 配置算力相同**。

## 保存与恢复

每轮原子发布 `checkpoint/round_00000001.pt` 等文件，沿用 SFT 的 `model` 权重键，
原有 `/load_checkpoint` 可以直接加载。额外保存 value、两个 optimizer、计数器、
replay RNG、各 rank Python/NumPy/Torch RNG、episode/request 去重信息。

Replay checkpoint 只保存 `.npz` 索引、state 和 return，不重复打包图像/target。
Human 转换结果位于 `log_dir/human_action_replay/`；model 记录保留在已上传轨迹目录。
**恢复依赖这些文件及其路径仍可用。** `auto_resume: true` 选择最高完整 round 文件；
`.tmp` 不参与恢复。恢复要求 world size 与 AWR/I/O 配置一致。

首次从 SFT checkpoint 启动只加载 policy 权重；从 Action AWR checkpoint 启动则恢复完整训练状态。
每轮 `log_dir/round_XXXXXXXX_metrics.json` 独立保存 loss、梯度、success/failure value/weight、
更新次数、replay 大小及 wall time。failure weight 是 mask 前的诊断值，不代表失败参与 actor loss。

## 沿用现有脚本启动

两端使用相同配置。Tokenizer 可指定已下载的本地/共享目录，避免启动时访问 HF：

```bash
cd /path/to/ebai/unisteer_plus_latest
export PYTHON_BIN="$PWD/.venv/bin/python"
export CONFIG_PATH="$PWD/config/online_action_awr_openpi_pi05_insert_hard0802.yaml"
export OPENPI_TOKENIZER_PATH=/path/to/paligemma-3b-pt-224
unset UNISTEER_TRAIN_SERVER_URL AWR_TRAIN_SERVER_URL DSRL_ACTOR_CHECKPOINT
```

Train 端，沿用 checkpoint URI 映射。服务 URL 根据实际部署填写：

```bash
INFER_SERVER_URL=http://infer-host:8000 \
CKPT_LOCAL_PREFIX=/path/to/exp_pi \
CKPT_URI_PREFIX=https://storage.example.invalid/checkpoints \
  bash scripts/start_dagger_train_server.sh
```

Infer 端，从配置对应的初始 policy checkpoint 启动；恢复时填写最新 Action AWR checkpoint：

```bash
CHECKPOINT_PATH=/path/to/base_or_action_awr_checkpoint.pt \
TRAIN_SERVER_URL=http://train-host:9200 \
ROLLOUT_UPLOAD_URI_PREFIX=https://storage.example.invalid/checkpoints \
ROLLOUT_TRAIN_DIR_PREFIX=/path/to/exp_pi/action_awr_rollouts/ \
  bash scripts/start_infer_server_dagger.sh
```

沿用已有 Azure 身份/SAS 配置。如果两端共享同一路径，checkpoint URI prefix 可以等于 local prefix，
rollout 也可以走现有共享目录路径。默认 `multi_gpu: false`；之后用现有 worker 的
`multi_gpu: true`、`nproc_per_node` 启动，保留 `auto_resume: true`。

## 本次验证（2026-09-17）

```bash
.venv/bin/python -m src.debug.smoke_action_awr
OPENPI_TOKENIZER_PATH=/path/to/cached/tokenizer \
  .venv/bin/python -m src.debug.smoke_action_awr \
  --native-config config/online_action_awr_openpi_pi05_insert_hard0802.yaml
```

- CPU 合成闭环：原生输入/预测关联、model/human 分段、human padding、冻结参数、
  value/action 更新、重复请求、恢复后的下一次随机更新一致。
- 梯度累积与整批计算一致；两进程 CPU DDP 在一侧全成功、一侧全失败时，更新与单进程一致。
- 本机 A100 + 真实 Pi0.5 `step47500.pt`：同 seed 的记录推理与原生推理完全一致，
  全有效 flow loss 与原生 loss 一致，padding loss/BF16 反向传播及 optimizer update 通过，
  冻结 VLM 的 value features 在更新前后完全一致。
- 已通过原有 NSL-PPO、NSL-SAC、Noise success-label AWR 和 UniSteer pipeline 回归 smoke。
- 尚未进行真机采集联调或多 GPU NCCL 实测；未启动真实在线训练、未提交集群任务。
