# RUA 数据工厂

Worldline 0.8 将来源登记、原生任务生成、教师采集和训练数据发布串成独立流程。配方和任务使用 Worldline 自己的契约。生成任务不需要 EFE、Harbor、Docker、模拟器或训练库；执行时才加载对应环境和 Harness。外部训练继续使用 `training-handoff` 和独立 trainer。

```mermaid
flowchart LR
    O[官方任务] --> S[版本化来源与证据]
    D[官方 demo] --> S
    I[网络 demo] --> S
    A[自建任务] --> S
    S --> R[配方 · 划分 · 种子 · 预算]
    R --> G[TaskGenerator]
    G --> T[原生任务包与 catalog]
    T --> C[教师模型 / Harness]
    C --> V[独立环境与可信 verifier]
    V --> E[全部 attempts · 轨迹 · 成本]
    E --> Q[质量过滤与来源覆盖]
    Q --> B[SFT / Preference / RL 数据包]
    B --> H[外部训练交付]
```

## 可直接运行的示例

```bash
# 核心安装即可，不启动环境或模型
worldline factory generators
worldline factory plan examples/data-factory/rua/recipe.toml
worldline factory build examples/data-factory/rua/recipe.toml

# 安装 rua extra 后，真实运行 MuJoCo 参考策略和 noop 反例
worldline factory run examples/data-factory/rua/recipe.toml
worldline factory status datasets/rua-factory-v1
worldline factory run examples/data-factory/rua/recipe.toml --resume

# 不写输出，也不启动模型、容器、模拟器
worldline factory run examples/data-factory/rua/recipe.toml --dry-run
```

示例生成 4 个 train 实例和 1 个 test 实例，分别运行 reference 和 noop：5 个可完成正例和 5 个正常失败。默认质量规则下得到 4 条 SFT、8 条 RL 数据，2 条 test 轨迹被排除。reference/noop 的策略配置不同，不能配成可比较的偏好对；偏好输出可以为空。该示例验证真实物理环境和数据链路，不是正式机器人 benchmark 或真实模型能力成绩。

```text
datasets/rua-factory-v1/
  tasks/                  原生任务、完整静态哈希清单、portable catalog
  executions/<collector>/ 每个采集器的持久化 batch 和所有 attempts
  factory.json            阶段、版本签名、证据哈希、样本数
  report.json             可信结果、成功/失败/基础设施错误和实际用量
  coverage.json           按来源汇总的可信 outcome，保留 test 的评测范围
  dataset/                媒体、SFT/preference/RL、划分、拒收统计和完整性清单
```

## 来源清单

配方通过 `sources = "sources.json"` 指定 `worldline.sources/0.1` JSON。证据的相对路径以清单所在目录为基准；不扫描相邻项目、冻结训练包或本机登记文件。

| 字段 | 用途 |
| --- | --- |
| `id` | 配方中引用的来源 ID |
| `kind` | RUA 使用 `official-task`、`official-demo`、`internet-demo`、`authored` |
| `uri`、`revision` | 实际来源位置与固定 revision；拒绝 main/latest 等移动引用 |
| `split` | 明确 train/validation/test；任务不能覆盖来源划分 |
| `split_group` | 同源改写、场景变体、不同种子和恢复分支的共同划分边界 |
| `episode_id` | 官方 demo 必填，绑定真实记录的 episode |
| `scene_id` | 可选场景身份；同一场景必须使用同一 split_group |
| `evidence` | 可选命名证据，每项含显式 `path` 和 `sha256`；构建前校验内容 |
| `metadata` | 来源许可、模型声明、原本体、资产/控制器 revision、审核与重建差异等声明 |

官方来源的准备者应固定原任务、数据 revision、episode、初态与资产；网络 demo 应固定原帖/视频、实际行为与原本体，并说明重建差异。`revision` 和 metadata 是来源声明；工厂对显式文件做哈希校验，不会把声明自动当作来源审核或完整 episode 恢复的证明。未验证的初态/控制器恢复能力需要由适配器验收。metadata 和生成器参数应能表示为 TOML 数据。

清单拒绝重复的 `(uri, revision, episode_id)` 来源身份、同组划分冲突和同场景跨组声明。任务实例数、来源数、独立 demo 数、声明场景数和成功训练样本数分别统计；改变种子或 query 不会被计作新物理场景。跨配方合并数据时继续使用 `validate-dataset` 检查 task/group 重叠；不同清单应维护一致的真实来源与场景身份。

## 配方与生成器

配方使用 `schema_version = "worldline.data_factory/0.1"`，包含 `id`、`domain`、`sources`、`output_dir`、`[[task]]`、`[[collector]]` 和可选 `[quality]`。输出、来源清单和原生模板路径以配方所在目录为基准。模型权重和 serving 命令沿用 ModelConfig 的路径规则，建议明确填写绝对路径。

每个 task 声明来源、生成器、种子和参数，可用 `[[task.variant]]` 指定具名参数变体。变体参数覆盖同名公共参数，不修改来源或划分。实例 ID 包含 domain、配方、任务族、变体和 seed。`[task.evaluation]` 设置实际 timeout、actions、turns、reset/restore/fork budgets；缺省分别为 120 秒、80 actions、80 turns 和零 reset/restore/fork。

`[task.initialization]` 必須说明实际初始化模式和恢复限制：`seed-reset`、`physical-snapshot`、`episode-replay` 或 `reconstruction`。它是受版本约束的初始化契约声明，是否正确仍由环境与验收决定。

| 内置生成器 | 范围 |
| --- | --- |
| `rua.reach` | 自建两连杆 reach fixture；检查可达目标、阈值、控制步长，生成与 verifier 一致的 query；只接受 authored + seed-reset |
| `native-template` | 复用已审阅的原生 `worldline.toml` 任务，复制并固定全部模板资产；支持 template、environment、instruction 参数；拒绝把 held-out 模板改为训练 |

`native-template` 不改变模拟器、控制协议或 verifier。准备者应审核模板的所有资产，将官方 demo 初态和 query 与真实环境插件绑定，不能把原演示动作或解题答案混入模板。参数覆盖不自动证明 query 与 grader 一致，新增目标要做可完成正例和相关反例验收。

LIBERO Spatial 的来源与原生任务生成见下文。其他官方来源需各自提供适配。已有 Harbor 包继续通过外部 catalog/adapter 使用，新原生来源注册生成器，无需改核心或上游 submodule：

```toml
[project.entry-points."worldline.task_generators"]
"rua.my-demo" = "my_package.generator:plugin"
```

```python
from worldline.data_factory.contracts import TaskGenerator
from worldline.data_factory.generators import write_task
from worldline.storage import file_sha256


def inputs(parameters, base_dir):
    # 所有影响生成的文件都必须显式固定。
    return {"snapshot": file_sha256(base_dir / parameters["snapshot"])}


def build(request, output_dir):
    # 由来源适配包实现提取与编译；不执行训练。
    config, instruction = compile_reviewed_source(request)
    write_task(request, output_dir, config, instruction)


def plugin():
    return TaskGenerator(
        "rua.my-demo", "rua", "my-demo-generator/1", build, inputs,
        source_kinds=("official-demo",),
    )
```

`GenerationRequest` 提供 task_id、seed、split、SourceRecord、parameters、initialization、budgets、base_dir 和 provenance。生成器不得丢失这些身份或有效预算；重名或不兼容插件会被拒绝。输入文件、builder 实现、生成器版本、环境版本、配方和来源一起进入签名。生成器应保持轻量；模拟器只能在环境实际启动时导入。

## 教师采集与质量

替换示例的 reference/noop 采集器，使用现有模型服务：

```toml
[[collector]]
id = "teacher-qwen"
harness = "json" # 也可用 tools、codex 或已安装的 native Harness
max_workers = 4
cpu_budget = 4
max_infra_retries = 1

[collector.model]
reference = "qwen-served"
base_url = "http://localhost:8000/v1"
revision = "your-reviewed-checkpoint-revision"
api_key_env = "WORLDLINE_API_KEY"

[collector.options]
temperature = 0.7
sampling_seed = 42
max_output_tokens = 2048
max_total_tokens = 32768
max_context_images = 4

[quality]
max_actions = 80
max_turns = 80
max_tool_error_fraction = 0.0
max_samples_per_task = 10
```

`collector.model` 使用现有 `ModelConfig`，支持 endpoint、vLLM、GGUF 和 command serving。`collector.options` 传给选定 Harness，详情见[模型评测](model-evaluation.md)；视觉任务须 `vision = true`。模型服务按采集器共享，预算、sampling、模型来源、Harness 与调用用量进入运行记录。

采集器 ID 不同可以在同一任务/seed 上比较教师；偏好配对还要求环境、有效预算、Harness 配置和初始 prompt 一致。模型名称不影响可比较性，改变其他配置可能使偏好集为空。endpoint 的 revision 由部署者填写并确保其真实性，不能靠模型别名证明权重未变。

`max_turns` 质量规则使用实际归档的 assistant 消息轮数，包含终止回答；actions 由运行器公开工具计数。SFT 默认只收成功轨迹，并排除结果明确记录了非法动作的轨迹。SFT 样本配额只计算符合准入条件的记录。RL 保留可信成功和失败，偏好只配可比较的正负例。test/evaluation/held-out、基础设施错误和被替代 attempts 被排除；validation 保持独立划分，不会进入 train。显式划分优先，工厂不重新随机划分已声明的来源。来源、初始化声明、工厂签名、环境/Harness/Worldline 版本继续进入导出样本的 provenance。

## 恢复与发布

`plan` 和 `--dry-run` 只返回计划；`build` 原子发布完整任务包，状态为 `static-pass`。失败包保留在 `.tasks.failed-*`，不会冒充已构建任务。`run` 依次持久化 building、collecting、distilling、completed/incomplete/failed 状态。`completed` 表示流程完成；`training_samples_available` 和 `samples` 说明是否真的有成功 SFT 样本。`not-provisioned` 的数量为 null。

同一工厂只能由一个 runner 持有。`--resume` 要求配方、来源、输入、生成器、环境、模型与 Harness 身份一致；完成的采集器不再发模型请求或启动环境。恢复前校验任务包、全部采集证据、报告和数据包哈希。修改产物或丢失完成结果要先恢复原文件，不能借恢复免费重跑。

中断发生在采集器 checkpoint 之前时，底层 durable batch 恢复已有结果和剩余预算。Agent 正常失败不重试；仅运行器判断可恢复的基础设施故障允许最多一次新环境重试，所有 attempts 留存。尚有 incomplete collector 时只保存报告，不发布训练包；已耗尽的基础设施预算要保留原批次，修复后用新的输出目录和实验身份开始新批次。

最终数据包用已有原子 distillation publisher 发布，包含逐文件哈希和拒收统计。可以继续交付训练，或者直接评测生成任务：

```bash
worldline training-handoff datasets/rua-factory-v1/dataset/splits/sft/train.jsonl \
  --framework llama-factory --output-dir datasets/rua-lf --model MODEL --template qwen
worldline run --model MODEL --base-url URL --harness json \
  --catalog datasets/rua-factory-v1/tasks/catalog.json
```

## 验证范围

Worldline 的数据工厂使用独立契约和实现，通过显式插件接入任务来源和执行环境。来源数据与运行产物由部署者单独提供。EFE 保持独立可选适配，固定版本保持不变。

回归测试覆盖轻量安装、真实 MuJoCo、源/场景泄漏检查、模板资产固定、质量规则、多教师模型服务的 SFT/偏好/RL 生产、held-out 排除和中断/完成恢复。测试模型服务验证协议与用量，不代表真实模型能力。正式 benchmark、复杂 demo 恢复、GPU 模拟器和真实模型/训练作业仍需对应插件、来源证据和资源验收。

## LIBERO 初态来源

[LIBERO 示例配方](../../examples/data-factory/libero/recipe.toml)从 Spatial
初态生成标准 `rua.libero` native tasks。示例的 [来源](../../examples/data-factory/libero/sources.json)
绑定 [审核清单](../../examples/data-factory/libero/inventory.json)。清单覆盖 Spatial、Object、Goal、LIBERO-10 和 LIBERO-90 的任务与初态，并显式分配 train、validation 和 evaluation。示例生成其中两个 train 和一个 test；教师 collector 的
`splits = ["train"]` 在领取前排除 test。可为其余初态补充对应 source 和 task 声明，
或把有独立来源的验证初态登记为 validation。模型 seed 写在任务配方，模拟器 seed
来自清单。不同模型 seed 可以复用同一初态，split group 继续绑定该初态的内容哈希。

建包时验证 suite、task/init 索引、初态身份、内容哈希重叠、来源的 split/group 和
任务定义摘要。worker 启动时核对 LIBERO checkout revision、MuJoCo/robosuite 版本、
EGL 配置、Worldline pose controller 和 scene adapter 摘要、BDDL 与官方初态资产摘要，
以及选定状态的内容哈希。
新 attempt 从该物理初态和固定开爪稳定步骤重建。回合中保留同一个场景。
生成器、规划、构建和状态读取可用核心 Python 环境执行。

```bash
# 在独立模拟器环境对固定的划分重做只读资产清点。
"$WORLDLINE_LIBERO_PYTHON" -m examples.integrations.libero.source_inventory \
  examples/data-factory/libero/split.json "$WORK/reviewed-inventory.json"

# 生成覆盖全部已声明 LIBERO 初态的 recipe 和 source manifest。
"$WORLDLINE_LIBERO_PYTHON" -m examples.integrations.libero.source_inventory \
  examples/data-factory/libero/split.json "$WORK/libero-all-suite/inventory.json" \
  --write-full-recipe "$WORK/libero-all-suite/recipe.toml"

worldline factory run examples/data-factory/libero/recipe.toml --dry-run
worldline factory build examples/data-factory/libero/recipe.toml
```

实际采集前，设置 `WORLDLINE_LIBERO_PYTHON` 指向包含 LIBERO 和 MuJoCo/robosuite
依赖的独立解释器，配置 `LIBERO_CONFIG_PATH`、`PYTHONPATH` 和 EGL 变量。这些为 worker
部署设置。EGL 和软件渲染标记须与所用清单的 `backend.renderer` 一致。
[GRPO 示例](../../examples/integrations/libero/grpo.example.json)列出了渲染和模型服务参数。
GRPO 示例使用独立 vLLM 进程加载 Qwen 教师，并配置相应的 reasoning parser、thinking 和 generation defaults。
在复制的配方中填入教师 endpoint 和 `model.safetensors` 的 SHA-256。
保持清单及 recipe 的相对路径，或者填写绝对路径。生成后的 catalog 可相对任务根移动。

```bash
worldline factory run "$RECIPE"
worldline factory status "$FACTORY"
worldline batch-stop teacher --runs-dir "$FACTORY/executions/teacher"
worldline factory run "$RECIPE" --resume
```

`counts` 记录生成的初态实例，collector 状态列出领取范围、排除数和 attempts。
报告分别汇总成功、可信失败、基础设施故障及已替代 attempts 的消耗。
`coverage.json` 可按来源核查，`samples` 给出最终训练准入数。
工厂复用同一份批次状态，已评分的 0 和 1 均跳过重采。
可重试基础设施故障保留原 attempt，失败及替代记录退出 SFT 准入。
合格轨迹可通过通用 handoff 导出。SmolVLM2 已使用工厂导出的成功轨迹完成可恢复视觉 SFT。
训练和闭环评测结果见 [最终模型验收](acceptance.md#libero-视觉闭环)。
