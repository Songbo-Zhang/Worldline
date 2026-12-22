# 外部训练循环与有状态环境

`NativeTrainingSession` 让训练器逐轮驱动真实环境，再从独立 verifier 获取新动作的结果。环境不导入训练器，模型调用、token/logprob 和权重更新由外部框架负责。SFT 数据交付仍可独立使用；这个接口提供在线交互基础，不等于已经完成某个版本的 verl PPO/GRPO 训练。

```python
from pathlib import Path
from worldline.learning.rollout import NativeTrainingSession
from worldline.runtime.resources import ResourcePool

resources = ResourcePool(cpus=4, gpu_devices=())
with NativeTrainingSession(
    Path("examples/rua/reach-train"),
    runs_dir=Path("runs/training"),
    resources=resources,
    model="your-model",
    agent_config={"method_version": "your-method/v1"},
) as session:
    while not session.done:
        # Implement this callback using your trainer's sampling/inference API.
        message = policy_generate(
            messages=session.model_context(max_images=8),
            tools=session.environment.spec["tools"],
            deadline=session.environment.deadline,
        )
        session.advance(message)  # OpenAI-style assistant message / tool calls
    outcome = session.training_outcome()

if outcome.valid:
    consume_reward(outcome.reward, outcome.run_id)
else:
    discard_unscorable_rollout(outcome.error)
```

`policy_generate`、`consume_reward` 和 `discard_unscorable_rollout` 是训练侧回调，不是框架内置训练算法。失败的 Agent rollout 是有效的 0；基础设施错误是 `reward=None, valid=False`，必须在计算 advantage 或样本筛选前丢弃，不能填成失败分数。不能把旧轨迹的 reward 用在新动作上。

任务必须明确 `split="train"`。每个 session 创建新 worker，使用同一套原生任务、公开工具、预算和 verifier。会话方法串行化，跨会话可并行；共享资源池管理进程内 CPU admission 和 GPU lease，跨节点调度仍由外部训练系统负责。GPU session 需要显式提供设备池。

`finish()` 幂等并保存结果、消息、媒体和 verifier evidence。`abort()` 标记不可计数结果。使用 context manager 可保证异常路径清理；deadline watchdog 会在控制器空闲/卡住时对最终状态判分并释放环境资源，超时返回的模型动作不执行。模型推理服务本身的取消和 GPU 配额由 serving/trainer 后端负责。

## Checkpoint / restore

MuJoCo reach fixture 实现了版本化状态 checkpoint：积分状态、控制输入、warm start、展示缓存和 episode 计数。CPU 和离屏渲染的观测一致性、相同行动后的状态一致性都有回归测试。

```toml
[evaluation]
restore_budget = 2
```

在可信 controller 中使用 `session.checkpoint()` 和 `session.restore(checkpoint)`。默认恢复预算为 0；只允许该 session 签发且未修改的 checkpoint，校验 Task/环境版本。动作数、累计仿真步数和墙钟不会回退。恢复在轨迹中留下事件和明确的观察提示；模型公开工具不包含这些管理接口。

restore 是单 worker 的受控回溯；0.5 的独立 fork 另建 worker，并要求环境实现 fork_restore。其他环境必须实现自己的 `CheckpointEnvironment`，不能把网页 reload、reset 或动作 replay 当完整状态恢复。BrowserGym 和现有 RUA socket 没有声明快照能力。

## 与 verl 对接

离线 SFT 使用 [训练交付指南](training-handoff.md) 的 Parquet 和薄数据 adapter。在线训练可在你所用版本的 AgentLoop/sampler 内调用上述 session 接口，保留模型侧 response mask/logprob，并在 rollout 完成后请求最终 reward。

需按实际版本接入生命周期。本轮核对的 verl `ToolAgentLoop` 对 `BaseTool` 的 create/execute/release 可发生在单次工具调用内；直接在每次 create 启动新环境、每次 release 关闭环境会丢失多轮状态。因此本版不提供这种错误的“一次工具即一个 episode” shim，也不声称已经验证完整 GPU PPO/GRPO 作业。

## 0.5 episode service 与独立 fork

`EpisodeRegistry`、`learning.service` 和可选 `WorldlineEnvironmentTool` 补齐训练侧的生命周期入口：可信 sampler 先 begin，per-tool create 绑定稳定 episode_id，release 只清理短 handle，最终奖励由可信 finish 取得。重复 request_id 读取持久响应；未知 intent 不再执行。响应缓存保留媒体引用并有界，完成会话从活动内存移出。

`session.fork(checkpoint)` 创建独立 worker，继承原墙钟、动作/turn/reset、调用 ID 和累计仿真计数。任务显式声明 `fork_budget`，quota 在整棵树共享；原 source checkpoint 不被修改。每条子轨迹记录 parent run/checkpoint 与恢复后的真实观察，split/group 跟随原任务。该能力当前由 MuJoCo fixture 实现；其他环境需自行实现 fork_restore。

执行和最终 GPU/trainer 验收见 [验收入口](acceptance.md)。这里的 BaseTool 适配器记录结构化 action view，外部框架保留完整 policy token/logprob/mask；需要完整教师消息时直接通过 sampler 的 advance 传原 assistant message。

## LIBERO epoch-1 GRPO 单步验收

`examples/integrations/libero/grpo_rollout.py` 使用独立 LIBERO 进程采集
TurboRUA 模型协议下的真实回合。每个回合只初始化一个场景，状态丢失时标记为
基础设施错误。它在可信终局读取 LIBERO 二值 verifier。每轮记录双相机 PNG、
模型可见消息、原始 prompt 和 response token IDs、逐 token 采样 logprob 和
response mask。训练初态及内容哈希须与固定评测集合互斥。

在与 checkpoint 协议一致的 LIBERO Python 环境运行采集命令。该环境须能够
导入已核验版本的 TurboRUA 和 LIBERO，并配置相应的 LIBERO 资产与离屏渲染。
采样服务用 vLLM Chat Completions，启用 Qwen3 reasoning parser 和 thinking，
使用 vLLM generation defaults。训练采样固定 temperature 1、top-p 1 和无
logit 惩罚，以匹配服务返回的 raw logprob。模型摘要是 checkpoint 的
`model.safetensors` SHA-256。

```bash
python examples/integrations/libero/grpo_rollout.py \
  --endpoint http://127.0.0.1:8000 --model epoch1 \
  --policy-sha256 "$POLICY_SHA256" --split-manifest "$SPLIT_MANIFEST" \
  --split train --cases "$PILOT_CASES" --samples 3 --workers 4 \
  --turns 35 --turn-tokens 12000 --episode-tokens 40000 --output "$ROLLOUT_DIR"
```

`--split-manifest` 包含独立的 `train` 和 `evaluation` 数组，每个元素为
`[suite, task_index, initial_state_index]`。`--cases` 可选择对应集合中的子集。
每个采样组固定相同初态，采用不同模型采样 seed。有效奖励恒定的组不参与首步
更新，batch 至少需要一个组同时出现成功和失败。
预算耗尽时仍对当前物理状态评分。缩短回合生成预算可能使截断成为主要失败原因，
验收报告应保留预算与终止原因。

在独立 PyTorch/Transformers GPU 环境运行训练。用相同 processor 重建每轮
视觉上下文并检查完整 prompt IDs，然后只对生成 token 计算裁剪 GRPO loss。
首轮使用最后一层 value projection 的 rank-8 低秩更新，KL 系数为零，
逐 episode 平均 token loss，累积梯度后执行一次 AdamW。训练会检查新旧策略
logprob 对齐、有限 loss、非零梯度与实际导出权重变化，再合并低秩矩阵并导出
独立模型、更新报告和 optimizer 状态。

```bash
python examples/integrations/libero/grpo_update.py \
  --model "$EPOCH1" --rollouts "$ROLLOUT_DIR" --output "$UPDATED_MODEL"
```

分别加载 epoch-1 和导出模型，以 `--split evaluation`、相同 held-out case
清单及相同预算复评。评测使用 temperature 1、top-p 0.95，一个采样 seed。
小规模配对复评可验证回装与端到端执行，评估算法效果需要完整冻结的 held-out
集合和更充分的训练。

首步验收使用 Qwen3.5-4B epoch-1、LIBERO Spatial task 3 / init 9，
四条有效回合的二值奖励为 `[0, 1, 0, 0]`。该组统一使用 8,000 个生成
token 的回合预算，三个失败样本均在预算内未能完成任务。训练实际消费
31,973 个生成 token，执行一次优化器更新，合并后有 403,794 个 BF16
权重值发生变化。这个 batch 的奖励差异受截断预算影响，适用于验证更新链路。
合并权重经 vLLM 重新加载。在两个预选的 Spatial held-out 初态上，
epoch-1 成功 2/2，更新后成功 1/2。第二个回合用尽 220 个控制步后失败，
更新后的两个回合也使用了更多生成 token。

## LIBERO GRPO 连续训练与恢复

### verl AgentLoop 集成

`verl.example.yaml` 使用 verl 0.10.0 的 GRPO trainer 和异步 vLLM rollout。
`worldline_libero` AgentLoop 从 episode service 获取初始观测，在同一场景
逐轮提交 canonical RUA action。verl 保留实际生成的 token 和 logprob，
环境反馈的 response mask 为 0。可信 `finish` 仅在终局提供奖励。
不可评分的基础设施错误在重试耗尽后中止该批采样，有效任务失败保留 reward 0。

使用独立 Python 3.12 环境安装 verl 0.10.0 及其匹配的 vLLM/FSDP GPU 依赖，
并让 trainer 和 Ray worker 能导入此 checkout。配置好独立 LIBERO 模拟器解释器、
LIBERO 资产路径及与清单一致的 EGL 渲染器。先按[工厂文档](data-factory.md#libero-初态来源)
生成全套任务包，再准备 train-only Parquet 和与之绑定的 episode service 配置。

```bash
python -m examples.integrations.libero.verl_data \
  examples/data-factory/libero/inventory.json \
  examples/data-factory/libero/split.json "$FACTORY/tasks" runs/libero-verl/train.parquet
python -m worldline.learning.service runs/libero-verl/train.service.toml
```

复制 `examples/integrations/libero/verl.example.yaml`，填写本地模型、数据和输出目录。
trainer 与 episode service 默认在同一主机运行。用 `WORLDLINE_RUA_MODEL_ADAPTER`
选择与 checkpoint 匹配的 adapter，可用 `WORLDLINE_EPISODE_TURN_LIMIT`
和 `WORLDLINE_TURN_TOKENS` 配置轮次和单轮生成预算。

```bash
python -m examples.integrations.libero.verl_run "$CONFIG" --dry-run
python -m examples.integrations.libero.verl_run "$CONFIG"
python -m examples.integrations.libero.verl_run "$CONFIG" --resume
```

示例以 LoRA 训练 Qwen checkpoint。actor 和 vLLM 加载同一份基础权重，
由 verl 同步 LoRA 参数。示例的 `external_lib` 修复 verl 0.10.0 在等长
Qwen 多模态 batch 中的 position ID 布局，保留原始位置值。使用其他 verl
版本之前需要重新检查这一接口。该版本的模型处理器注册表还没有接入 SmolVLM2。

恢复使用相同配置、模型、训练数据和已发布的 verl FSDP checkpoint。
held-out 初态由独立评测流程使用。示例禁用了 trainer 内部验证，配置中的
`val_files` 仅用于初始化 verl 的 dataloader。

### 自建 runner 与历史验收

`examples/integrations/libero/grpo_run.py` 按顺序启动采样和学习。每步采样
使用上一步发布的合并权重，采样前核对服务实际加载的 checkpoint，学习前
核对所有轨迹的策略哈希。训练器始终从原始基座、本轮父 checkpoint 的低秩
矩阵和 AdamW 状态重建策略，并核对重建后的 BF16 投影与已发布权重一致。
每步完成时，合并权重、优化器状态和全局步数一起原子发布。

运行配方为 JSON。填写 `base_model`、`base_sha256`、`split_manifest`、
`steps`、两个 Python 解释器和 `vllm` 路径，以及 `sim_env`、
`serve_env`、`learner_env`。用 `rollout_gpu`、`learner_gpu` 选设备。
`turns`、`turn_tokens`、`episode_tokens`、`context` 控制预算。
`workers`、`samples`、`cases_per_wave` 和 `minimum_valid` 控制采样，
`minimum_mixed_groups` 控制允许学习前需要的混合奖励组数。
在 `sampling.json` 检查每组的奖励、终止原因和 token 开销。
`rank`、`learning_rate`、`clip` 和 `seed` 固定更新配方。

从仓库根目录复制 [示例配方](../../examples/integrations/libero/grpo.example.json)。
该示例带有实际验收使用的 10 个训练初态和 100 个固定 held-out 初态。
替换 checkpoint、解释器、vLLM 和 LIBERO 配置的占位路径，用
`sha256sum "$EPOCH1/model.safetensors"` 的摘要填写 `base_sha256`，并按本机
资源选择 GPU。示例的 `provenance` 记录验收使用的 TurboRUA、LIBERO、
MuJoCo、robosuite、vLLM 和 learner 版本。独立 LIBERO 环境需要配置相应的
仿真资产及可用的 EGL 渲染器，按部署需要在 `sim_env` 增加设备配置。

```bash
python -m examples.integrations.libero.grpo_run "$RECIPE" "$RUN" --stop-after 1
python -m examples.integrations.libero.grpo_run "$RECIPE" "$RUN"
```

第二次启动用同一个输出目录和配方自动接续。发布前中断的更新可使用完整留存的
采样结果重做，未完成的采样波次归档后重新采集。已经发布的步数直接跳过。
`status.json` 显示当前阶段，`events.jsonl` 保留阶段转换及 PID，
`step-*/grpo_update.json` 保存策略哈希和优化器前后步数。耗尽声明的训练初态
仍没有足够的混合奖励组时，作业会报告失败并保留已完成的步数和采样结果。

可在启动或恢复时添加 `--rollout-gpus 0 1 2 3`，按部署实际可用设备编号填写。
每张卡加载同一份策略，独立采集完整的初态组。`workers` 是每个副本的并行上限。
同步更新开始前释放采样副本，所以 `learner_gpu` 可以复用其中一张卡。
设备调整保留配方与已发布的训练步。

### 三步恢复验收

从 Qwen3.5-4B epoch-1 在 LIBERO Spatial 上连续完成三次更新。训练每回合
最多生成 65,536 个 token，环境控制预算为 220 步。第 1 步发布后主动退出，
由新的进程恢复 LoRA 和 AdamW 状态，再以该 checkpoint 启动四个采样副本。
第 3 步同样使用第 2 步发布的策略采样。

| 更新 | 优化器计数 | 混合奖励组 | 用于更新的回合 | 生成 token | 变化的 BF16 权重值 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 → 1 | 1 | 3 | 88,540 | 403,075 |
| 2 | 1 → 2 | 3 | 9 | 276,987 | 449,552 |
| 3 | 2 → 3 | 2 | 6 | 143,161 | 400,129 |

复核时使用 `events.jsonl` 确认退出与恢复发生在不同进程，检查每批
`plan.json` 的策略哈希等于对应父 checkpoint，再将训练报告中的回合追溯到
实际 token 记录。每步对照导出权重、优化器状态文件的哈希与保存计数。
这一验收覆盖 checkpoint 边界恢复和连续更新。完整 held-out 复评另行执行。

### 作业期限、恢复与完整配对评测

训练采样支持 `episode_timeout`、`wave_timeout`、`learner_timeout`（秒）
和 `infra_retries`。默认一局最多 14,400 秒、一个采样波次最多
43,200 秒、一次学习最多 14,400 秒。已写终局的有效回合在恢复时直接复用，
包括奖励为零的失败。不可评分回合允许重新启动模拟器，原 attempt 保存到
`sample-*.attempt-*`。波次或学习超时会终止作业子进程组。恢复前继续使用
同一份配方、输出目录和已发布的策略。每次更新前写出 `training-batch.json`，
记录被选波次、终局汇总哈希以及本次收集墙钟耗时。

通过以下入口重新跑完整的固定 Spatial 划分。训练配方必须包含原 epoch-1
权重和固定的 100 个评测初态。比较两版权重时，按相同初态和种子逐局配对，
共享 TurboRUA 模型协议、二值 verifier、220 个控制步预算和解码参数。

```bash
python -m examples.integrations.libero.grpo_eval "$RECIPE" "$RUN/step-000003" "$EVAL" \
  --gpus 0 1 2
```

中断后用同一输出目录和相同 GPU 数量重跑，已有可信终局直接复用。
加上 `--retry-unscorable` 可让重试额度已经耗尽的回合额外尝试一次，原回合归档，
可信终局（包括有效 0）继续复用。`--cases` 可选择 held-out 子集做短验收，
其配对数仅覆盖所选子集。每个 GPU
先后评估两版策略。启动后核验 vLLM 实际加载的 checkpoint，再开始采样。
`status.json` 记录各分片进展，`report.json` 汇总配对成功率、控制步数、
生成 token、终止类型和每副本墙钟吞吐。吞吐分母为各副本 rollout 墙钟时间
之和，包括恢复前已记录的采样时间。运行时每约 10 秒持久化一次计时，非正常
终止可能丢失最后一次写盘后的少量时间。旧版本留下的中断分片如果没有累计
计时，需要重跑才能取得完整的吞吐数据。某些初态无法评分时，报告会明确标记，
完整评测的配对有效数达到 100 才完成验收。

### LIBERO 在线采样的 PPO 接入点

外部 PPO sampler 可从工厂 catalog 选 train 初态，复用
`LiberoScene` 和 `LiberoBasePoseProtocol`，或通过 Worldline 原生环境 worker
持有同一物理场景。现有 GRPO 采样的 `prompt_ids`、`response_ids`、
`old_logprobs`、`response_mask` 和可信终局结果可作为 PPO sampler 的数据形状。
加入 value prediction 与 advantage 计算的入口是 episode 终局之后、交给外部 learner 之前。
环境丢失的样本直接排除，真实失败以 reward 0 保留。当前
`NativeTrainingSession.advance` 的默认对话是通用工具协议。接入该 checkpoint 时，
让采样器用版本化 LIBERO 消息构造、解析和执行公开 action，归档原始 fenced 回复及反馈。
完整 PPO 更新仍需要独立训练器验收。
