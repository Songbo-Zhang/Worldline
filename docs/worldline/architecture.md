# 架构与模块分工

Worldline 的公共边界是版本化来源与 Task、JSON 观测/动作、环境生命周期、独立 RunResult 和持久化轨迹。数据工厂生成任务并编排采集，领域解释动作与物理目标，运行时管理生命周期和预算，数据层转换轨迹，独立训练器更新权重。

```mermaid
flowchart LR
    S[来源 · 证据 · 配方] --> G[TaskGenerator]
    G --> T[版本化 Task / Catalog]
    T --> R[Session / Batch]
    M[模型服务] --> A[Agent / Harness]
    A --> P[公开 Sandbox 工具]
    R --> P
    P --> E[独立环境进程]
    R --> Q[可信 verifier 通道]
    Q --> E
    R --> D[Trace / Result / Media Store]
    D --> F[质量 · 来源覆盖 · 蒸馏 · 划分]
    F --> H[训练数据交付]
    H --> L[外部 Trainer]
    L --> M
```

## 目录与责任

| 模块 | 职责 |
| --- | --- |
| `contracts.py`、`tasks.py`、`plugins.py`、`errors.py` | 跨领域任务、环境、Agent、Sandbox、verifier 与错误契约 |
| `data_factory/` | 来源清单、配方展开、生成器插件、原子任务包、多采集器编排和恢复 |
| `catalog.py` | 原生与外部任务的通用索引读取、身份/种子/划分校验 |
| `domains/rua/data.py` | RUA 的四类来源规则与自建物理任务生成 |
| `domains/rua/`、`domains/cua/` | 环境、动作语义和独立可信判分；开发参考策略单独实现 |
| `runtime/` | 环境 worker、session、预算、批次、持久化恢复、资源与供应 |
| `agents/`、`harnesses/` | 模型请求、上下文、交互循环和独立 Harness 插件 |
| `adapters/rua/model.py` | canonical RUA observation/action 与可注册 VLM model adapter |
| `models/`、`evaluation.py` | 模型身份、owned serving、协议预检与模型评测编排 |
| `adapters/` | EFE/Harbor、RUA socket、BrowserGym、OSWorld、ATIF 等外部协议 |
| `datasets.py`、`distill.py`、`data_index.py` | 轨迹准入、质量过滤、配对、分组划分、流式转换与去重 |
| `learning/formats/`、`learning/handoff.py` | 公共消息、LLaMA-Factory/verl 格式、独立 trainer loader-check |
| `learning/` | 独立训练作业、外部在线 rollout 会话与 trainer bridge |
| `trace.py`、`run.py`、`results.py`、`report.py` | 轨迹、运行、可信结果、比较与成本 |
| `storage.py`、`media.py` | 原子发布、内容寻址媒体、哈希、去重与完整性 |
| `examples/data-factory/`、`examples/rua/`、`examples/cua/` | 可运行配方与原生集成任务 |
| `tests/` | 平台、适配器、真实模拟器和数据边界回归 |
| `third_party/embodied-first-exam/` | 可选 pinned EFE 上游，保留自己的布局、DIGEST 和协议 |

LIBERO model adapters provide VLM-specific mappings to and from the Worldline canonical RUA action. The native LIBERO environment uses the Worldline pose controller and records LIBERO and physics dependency revisions.
数据工厂从已审核的初态清单生成普通 native tasks。原生 Harness 和 GRPO sampler
复用相同的消息协议及场景逻辑。工厂发布的成功轨迹可通过通用训练 handoff 导出为带图像的对话。
LIBERO 的旧版 simulator Python 可独立于 Worldline 的 Python 运行。

核心导入不加载模拟器、浏览器、Harbor、serving 或 trainer。数据生成器和来源契约可在核心安装中工作；环境、模型和训练 extras 在相应执行阶段才使用。EFE 不参与 Worldline 原生数据生成或任务契约，外部系统通过显式 adapter 连接。

## 来源与任务生产

`SourceRecord` 固定来源类型、URI/revision、split/group、episode/scene 身份和可选文件证据。RUA 支持官方任务、官方 demo、网络 demo、自建来源，其他领域可使用自己的来源规则。`GenerationRequest` 把来源、参数、种子、初始化范围和实际预算交给版本化 `TaskGenerator`。

生成器通过 `worldline.task_generators` entry point 注册，环境仍通过 `worldline.environments` 注册。生成器构建任务，不启动模拟器或 trainer；环境实现不依赖数据工厂、Agent 或训练器。跨领域能力放在通用层，坐标系、夹爪、机器人关节和恢复语义留在领域或环境插件。

配方、来源、文件证据、生成器实现、环境、模型与 Harness 身份进入签名。任务在独立 staging 中构建，验证请求身份、来源、种子、划分和有效预算后才原子发布。静态通过与真实运行、来源审核、模型能力和训练样本数量分别记录。新官方/demo 来源仍需要明确适配和真实验收，不通过空任务或改写标签增加场景数量。

工厂复用 durable batch、模型评测和蒸馏，保存每个采集器的所有 attempts 与证据。完成恢复校验已归档文件，不新增模型请求；有未完成采集器时不发布训练包。实际采集范围按 source 汇总，held-out 成绩留在报告，训练导出继续排除 held-out。

## 环境、Harness 和可信判分

环境实现 `Environment.spec/reset/observe/step/verify/close`。所有公开数据能编码为有限数值的 JSON，图像使用明确 MIME/base64 或 Worldline 媒体引用。`spec.action_schema` 属于环境。`verify()` 仅在可信 worker 通道执行并返回 `RunResult`，不属于模型工具。

Harness 接收公开 spec、初始观测、deadline、turn budget、messages、usage 和 emit；Agent 通过 `Agent.run(task, sandbox)` 交互。模型只获得 observe、act、reset、finish，运行器不把 Agent 的返回值或自述成功当成 reward。环境/模型/Harness 的实际版本、任务/seed/预算及用量均进入运行记录。

环境在新进程运行。正常结束、初始化失败、动作超时和异常路径都回收进程组。模型/任务预算耗尽仍对已有最终状态判分；模型 API 错误、环境崩溃或缺少可信 verdict 记录为基础设施错误。Agent 正常失败不重试，仅可恢复且尚有预算的基础设施故障允许最多一次新环境重试，旧 attempts 和消耗不丢弃。

Python Agent 插件是可信代码；进程边界适用于模型通过公开工具的实验，不构成任意恶意代码的 OS 安全沙盒。不可信 shell/code benchmark 使用隔离容器与外部运行器。正式 EFE runs 遵守其独立 verifier、网络、资源和 DIGEST 协议；Worldline 原生 fixture 单独报告。

## 模型与执行生命周期

`ModelConfig` 固定模型来源、served name、协议、视觉能力和 serving 后端；`ResolvedModel` 提供推理地址与来源元数据。`HarnessPlugin` 声明 native/Harbor 路由和模型协议，`run_evaluation` 组合模型、Harness 与任务，不包含训练算法或领域动作。每个批次共享 owned serving，模型和环境独立持有生命周期。

原生 Codex 使用独立 scratch 容器与公开 HTTP MCP。`adapters/codex_responses.py` 转换 Chat/JSON、Chat tools 和 Responses，保存真实模型提示词与用量；适配器不执行环境动作。Codex 运行真实 CLI 的交互循环，只有公开 MCP dispatcher 接触环境。容器不挂载任务/runner/verifier，模型凭据留在运行器。Container guard 与 gateway 关闭路径回收容器及在途请求。正式 coding tasks 通过 `harbor:codex` 使用上游隔离协议。

`runtime/provisioning.py` 管理 owned/borrowed 环境，主机资源池与显式 GPU lease 控制 admission；Docker 负责硬资源限制。可选 coordinator 负责跨运行器 lease，不能确认的过期任务保留 orphaned。资源声明不能提供不存在的 GPU，渲染器能力以实际启动检查为准。

## 数据、训练与恢复

canonical messages 保存工具调用/结果与多模态数据。`worldline.messages/0.2` 以内容寻址引用保存图片，兼容 0.1；模型请求只恢复上下文预算内的图片，完整归档保留全部图片。蒸馏使用有字节预算的流式读取、磁盘去重和偏好配对，媒体按内容哈希校验与去重。

SFT 默认仅成功轨迹，preference 要求任务版本、seed、环境/Harness/预算和初始 prompt 相同，RL 保留可信成功/失败。基础设施错误、被替代 attempts、未声明 split 和 held-out 默认拒收。显式 train/validation/test 优先，`split_group` 将 demo 改写、场景变体、种子和恢复分支绑定；冲突直接失败。训练入口拒绝 held-out/validation 进入 train 并检查 task/group 跨文件重叠。

工厂来源、初始化范围和签名随数据样本 provenance 交付。包只在导出、划分、校验和逐文件哈希完成后原子发布，失败包保留独立 `.failed-*` 诊断。恢复签名包含完整配置，完成结果和证据缺失要先恢复原件，不能更换模型或预算后复用旧结果。

训练器在独立环境消费 JSONL/Parquet、媒体和训练配置。训练输入哈希、split、实际命令和退出状态进入训练 manifest。`NativeTrainingSession` 可供外部 sampler 驱动新动作并取可信 reward；历史 reward 不评判新动作。Checkpoint/fork 属于可选的可信 controller 能力，受任务/环境版本、restore/fork quota、原 deadline 和累计动作/计算预算约束，模型公开工具不增加这些管理能力。

新 checkpoint 的复评使用 `worldline run --model ... --tasks ...` 或 `--catalog ...` 的显式 test 范围。数据工厂、`experiment` 和训练交付不把外部训练或训练后复评视作已经完成。

使用入口见 [RUA 数据工厂](data-factory.md)、[模型评测](model-evaluation.md)、[环境供应](provisioning.md)、[训练交付](training-handoff.md) 和 [上游边界](upstreams.md)。历史工程记录保留在各 iteration/review 文档中。
