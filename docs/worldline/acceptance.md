# 最终模型与部署验收

平台自动检查由开发阶段完成。这里提供真实模型、正式环境、训练框架和硬件的最终验收入口，部署者使用自己的资源执行，结果必须来自实际日志和可信 verifier。

## 先检查配置，再执行模型

复制 `examples/experiments/acceptance.toml`，填入模型/serving revision、endpoint、输出目录和任务集合。现成计划只使用小型集成环境；正式 RUA/CUA 成绩必须换成对应 benchmark 的 reviewed 任务，保持源种子、split、协议和资源要求。

```bash
worldline experiment YOUR_PLAN.toml --dry-run
worldline experiment YOUR_PLAN.toml
worldline experiment YOUR_PLAN.toml --resume
```

dry-run 的 `.planned` 状态不影响随后实际运行。恢复要求原 plan 和任务/工厂版本一致；完成结果与已有数据包要通过 hash 验证。失败记录 active_phase/stage/error，未完成发布的目录保留为 `.failed-*`。同一输出目录只有一个 experiment owner。

需要核对真实成功/失败、多个 seed、重试前后的用量、停止领取与恢复、图片完整性以及 held-out 排除。task failure 不作为 infrastructure retry；未知的远端任务状态不能免费重新执行。report 保留配置分组和置信区间，环境/model request 耗时在 metrics/usage 中按阶段记录，不把导出 I/O 基准当模型吞吐。

## 独立训练框架

LF/verl 数据包都含 `manifest.json`、portable media 和 canonical `data/*-worldline.jsonl`。在对应框架的独立 Python 环境、包根目录运行：

```bash
python adapters/check_package.py . --framework llama-factory \
  --model /local/student --template qwen2_vl --expected-version YOUR_LF_VERSION --output loader-check.json
python adapters/llama_factory_entry.py llama_factory_sft.yaml
```

LF 默认 preserve 同一 assistant 消息中的文字和 function calls。包内 entry 复制原生模板并替换 formatter，保留原生 assistant header、工具语法与结束符。omit/reject 可显式选择，omit 数量被报告；严格 loader-check 拒绝 lossy 包。

```bash
python adapters/check_package.py . --framework verl \
  --model /local/student --expected-version YOUR_VERL_VERSION --output loader-check.json
```

verl 的 `verl_data.yaml` 合并进实际版本的 trainer 配置。loader-check 调用真实 framework dataset/collator，检查有效 assistant supervision 和 multimodal inputs；它明确记录 weight_update_tested=false。短训练、loss、checkpoint 保存/加载及正式 PPO/GRPO 的验证由实际作业完成，不由格式 roundtrip 代替。

需要统一记录框架版本、tokenizer/processor、模板、truncate 配置、response mask/logprob 与数据 hash。训练完成后通过 serving 加载新 checkpoint，核验 revision，再复制并填写 `examples/experiments/student-evaluation.toml` 进行显式 test 任务复评。教师交付计划不会在外部训练尚未执行时假定 student 已训练。

## 在线多轮训练

```bash
python -m worldline.learning.service examples/deployment/training-service.toml
```

trainer 用 `EpisodeClient.call("begin", task_key="reach")` 为每个 policy sample 创建独立 train-only episode，保存返回 episode_id、spec 和初始 observation。逐轮 `advance` 必须给 request_id；重复 ID 返回已保存结果，内容不同或上次状态不明则拒绝再次执行。结束后由可信 trainer 调 `finish` 获取 valid/reward。valid=false 的样本从 advantage/loss 中排除，不能填成 0。

可选 `worldline.learning.verl_tools.WorldlineEnvironmentTool` 适配 verl BaseTool。每次 create_kwargs 都传同一个 episode_id；release 只释放短 tool handle。最终 verifier reward 另从服务取，模型工具不暴露它。完整 policy token/logprob/response mask 由 verl AgentLoop 保存；该薄工具 adapter 的 Worldline trace 是结构化 action view，SFT 教师全消息请用直接 sampler 的 advance 接口。

外部 sampler 也可直接用 `NativeTrainingSession`，无需服务/verl。checkpoint 与 fork 只在实现该能力的环境开放；fork quota 跨树共享，原始截止时间和累计预算不回退。其他环境不会通过 reload 或 replay 冒充 snapshot。

## 自动 CI 注册

`docs/worldline/ci/worldline.yml` 是可执行的 Python 3.12/3.13 模板，包含平台测试、Ruff、contract check 和构建。当前 GitHub 发布 token 没有 workflow scope，模板尚未注册。具备对应权限后放入 `.github/workflows/worldline.yml` 即可；本地提交/推送检查继续有效。Docker/GPU、正式 benchmark、OSWorld VM 和具体 trainer 作业应接到对应资源的验收 runner。

## LIBERO 视觉闭环

使用 [LIBERO 工厂配方](data-factory.md#libero-初态来源)。
目前已验证全部五个 LIBERO suite 的 task/state inventory，以及 Spatial 的真实采集和配对 verifier 路径。Qwen3.5-4B 曾在 TurboRUA 数据上进行视觉 SFT 并重载 checkpoint。

SmolVLM2-2.2B-Instruct 通过 `worldline train` 的外部 trainer 接口，用一条 Worldline Data Factory 成功轨迹中的 12 个决策轮完成 24 次 LoRA 更新。每个入选轮保留两路相机图像及该轮完整的 reasoning 和动作，loss 仅覆盖助手输出。作业在第 2 步保存 LoRA 参数、AdamW 状态和 RNG 后中断，用原作业 manifest 恢复并导出。重载后的独立诊断使用训练初态、`base-pose-json` 与完整 JSON 停止规则，两次模型回复均由原生控制器执行，共 7 个控制步。该诊断的可信 verifier 为 0。

冻结的 100 个 Spatial held-out 初态均完成 SmolVLM2 训练前后的配对判分。两侧使用 `qwen3-thinking` 的观测与动作格式、相同原生控制器、双相机当前帧、greedy decoding 和相同的预算。任务成功均为 0/100，最终不可评分的基础设施故障均为 0。训练前有 99 局非法动作、1 局输出截断，训练后分别为 44 局和 56 局，两侧均在执行首条动作前终止。启动时另有 4 次渲染配置不匹配，保留失败记录并在配置修复后重试。这组结果验证了训练与评测链路，也明确了该配方的动作输出限制。

恢复演练可先停止领取，再核对已评分的终局和模型请求计数；
注入暂时模型服务故障时应有可追溯的旧 attempt 和新的场景。

### verl 在线 GRPO

使用 [LIBERO verl 入口](live-training.md#verl-agentloop-集成)。检查训练 Parquet
只含声明的训练初态，记录 trainer 配置、模型与划分摘要。每个 rollout 应对应独立
Worldline episode，逐轮保留采样 token 与 logprob，最终评分由 LIBERO verifier 给出。
验证时分别检查真实采样、参数更新、checkpoint 恢复、独立 held-out 评测。

首轮 Qwen3.5 GPU 验证中，verl 的 vLLM rollout 在一个训练初态生成三条轨迹。
Worldline 为三条轨迹均记录有效的 0 分。在独立双轮诊断中，真实 verl tokenizer 与
Worldline service 走通双相机反馈，预设 token 响应驱动了 8 个原生控制步。
Qwen3.5 第一次在 actor 重算 logprob 时暴露了等长批次的多模态位置张量布局问题，
现有回归测试覆盖修复前的等长布局以及原本正确的不等长布局。

短预算 GPU 作业连续执行两个 optimizer step。作业在第 1 步发布后中断，
新进程从第 1 步恢复模型、AdamW、RNG 和学习率调度状态并发布第 2 步。
已检查两个 checkpoint 的 16 个 AdamW 状态计数分别为 1 和 2。第 1 步用
verl 自带的 FSDP merger 导出，在新的推理进程重载并获得 LIBERO verifier 结果。

六条训练轨迹均得到有效 0 分，两个 checkpoint 的 AdamW 一阶矩均为零。
这次运行验证了采样、optimizer 执行、保存、恢复与导出。第 2 步发布后，
trainer 的采样版本统计报错，已补齐版本范围并通过 AgentLoop 回归检查。
随后在候选运行配置中使用 TurboRUA-RL checkpoint，在 LIBERO Spatial 上运行
verl LoRA GRPO。该次验收取消了模型动作平移的 ±20 cm 校验，并使用分块输出头。
作业从第 2 步恢复后完成第 8 步并以退出码 0 结束。第 3、4、5、6、8 步均有
组内混合奖励、非零梯度和 LoRA 参数变化。第 7 步全组奖励为 0，梯度为 0。
最终 checkpoint 的冻结 Spatial 配对复评仍待完成。
