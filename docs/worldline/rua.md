# RUA 接入与运行

统一任务与数据生产见 [RUA 数据工厂](data-factory.md)：来源登记、原生生成器、多教师采集和训练数据发布不要求 EFE/Harbor。下文介绍已有环境和低层运行接口。

本版提供真实 MuJoCo 原生环境、现有 RUA socket 会话适配、RUA/EFE Harbor 任务目录索引、模型工具 Agent、评测/蒸馏数据闭环和独立 SFT 训练入口。MuJoCo 两连杆 reach 是小型集成 fixture，用来验证平台；它不是 LIBERO 或其他正式 benchmark 的替代。

## 安装

```bash
uv venv --python 3.12
uv pip install -e '.[rua,dev]'
source .venv/bin/activate
worldline plugins
```

核心安装不要求 Harbor、MuJoCo 或训练库。按用途选择 `harbor`、`rua`、`training`、`dev` extras。已有 EFE 功能需要 `uv pip install -e '.[harbor]'` 和 Docker/Compose；GPU benchmark 还需相应 GPU/renderer。

## CPU 上验证闭环

```bash
# 真实 MuJoCo 仿真：两个初始场景，每个独立进程
worldline rollout examples/rua/reach-train examples/rua/reach-test \
  --agent reference --max-workers 2

# 空操作应被可信 verifier 判为失败
worldline rollout examples/rua/reach-train --agent noop

worldline report runs/ -o reports/rua-smoke.json
worldline distill runs/ --output-dir datasets/rua-v1
worldline train examples/rua/sft.toml --dry-run
```

Run 包含 `task.json`、`run.json`、`trace.jsonl`、`worker.log`、`agent/trajectory.json`、`verifier/final.json` 和 `result.normalized.json`。参考策略的反馈来自实际 `mj_step`；verifier 检查最终末端距离与关节速度，空操作、曾到达后又离开都不能保留成功分。

train 和 test fixture 有不同目标、种子和分组。它们仅证明管线与 held-out 保护生效，不构成训练泛化实验。参考策略轨迹可用于检查 loader，不能作为教师模型性能证据。

## 接入开源或远程模型

准备支持 chat completions 和 function/tool calling 的模型服务：

```bash
export WORLDLINE_API_KEY='<your-key>'
worldline rollout examples/rua/reach-train \
  --agent openai-compatible --model '<served-model-name>' \
  --base-url http://localhost:8000/v1
```

API key 从环境变量读取，不写入配置、命令记录或轨迹。可用 `--api-key-env` 选择已有变量。暂时 API 错误在原上下文内受控 retry；永久认证/endpoint 错误阻止后续领取。0.5 的 I/O 子进程硬 deadline 覆盖 DNS/缓慢 body，支持上下文、输出 token、响应字节及共享 endpoint 限流。模型看到动作 Schema、单位、坐标系、初始观测及每次实际反馈，`finish` 只结束尝试。

MuJoCo 默认提供关节、末端和目标的公开状态，声明 `privileged_state = true`。需要 RGB 时复制任务到自己的原生实验目录，把 `render` 改为 true；无 GPU Linux 可安装 OSMesa 并设置：

```bash
MUJOCO_GL=osmesa worldline rollout path/to/rgb-task --agent reference
```

RGB 进入原生轨迹时保留为多模态消息，可用于支持图像的模型服务；当前两连杆示例同时保留状态，不能声称 image-only 评测。

## 接入现有 RUA/EFE 资产

对现有 checkout 或 task handoff 包做只读索引：

```bash
worldline rua-catalog /path/to/embodied-first-exam \
  --benchmark robotwin-2 --mode standard -o datasets/efe-robotwin-index.json

worldline rua-catalog /path/to/rua-training-handoff \
  --split train -o datasets/rua-training-index.json

worldline eval-catalog datasets/efe-robotwin-index.json \
  -a codex -m '<harbor-model>' --max-workers 1 --dry-run
```

索引读取现有 `task.toml`、指令、DIGEST，以及可选的 `portable-catalog.json` 中的 split、eligible_tasks 和 readiness；不复制环境、参考答案、执行配置或发布凭据。任务路径由发现结果保存，执行前重新检查 Task ID 和声明的 DIGEST。DIGEST 内容真实性继续由 EFE 的规范检查和执行层负责。

删去 `--dry-run` 会启动 Harbor；正式 EFE runs 继续使用原生 Codex/Claude Code、官方 gateway、egress 与资源规则。

现有 `rua-robot/1.0` 服务已由环境拥有者在允许的节点启动时，可以连接现有 socket；原生 manifest 设置：

```toml
schema_version = "worldline.task/0.1"

[task]
id = "rua/libero-session"
domain = "rua"
environment = "rua.socket"
split = "train"
seed = 0

[environment]
socket_path = "/path/to/trusted/agent-independent-simulator.sock"
image_root = "/path/to/trusted/simulator-artifacts"
source_revision = "pinned-simulator-and-task-revision"
session_manifest = "/path/to/fresh-session.json"

[evaluation]
timeout_sec = 1800
max_actions = 100
max_turns = 100
reset_budget = 0
```

`instruction.md` 与会话任务保持一致，descriptor 核验任务、种子、版本及 session_id；每次 rollout 独占并消费新会话。adapter 从可信图片根目录取图并校验 SHA256 与字节预算；动作是 `{"actions": [[...], ...]}`，核对向量边界并遵循源环境 limits/units。模型不能调用 `evaluate`，独立 worker 在结束后请求原生 success 判据。borrowed 服务不自动重启；源协议未提供 reset/快照时保持能力关闭。需要框架创建/回收时用 `rua.managed` 与命令 provider，见 [环境供应](provisioning.md)。

## 训练与训练后复评

```bash
uv pip install -e '.[training]'
worldline train examples/rua/sft.toml
```

示例模型是可替换的公开小模型；实际运行会下载模型并更新权重。先用 `--dry-run` 检查输入和 manifest。训练器在独立进程运行，保留工具消息，以 tokenizer 的 chat template 构造文本监督，只对 assistant tokens 计算 loss。训练轨迹中被截断后没有 assistant tokens、空数据和不兼容 chat template 会报错。

内置后端是文本 SFT。含图像的轨迹会明确报错，需使用支持对应 VLM processor 的独立 LF/verl 等训练器；不会把图片伪装成文字监督。偏好/RL JSONL 已可导出；0.5 提供外部 sampler/episode service/verl tool 生命周期桥，但不在环境中实现 DPO、PPO 或 GRPO 算法。

外部训练配置示例：

```toml
schema_version = "worldline.training/0.1"
[trainer]
backend = "command"
train_file = "data/train.jsonl"
validation_file = "data/validation.jsonl"
output_dir = "models/student"
command = ["python", "my_vlm_trainer.py", "--train", "{train_file}", "--output", "{output_dir}"]
```

路径相对于训练配置解析。训练 manifest 固化数据哈希、参数、命令和退出状态；非空模型输出目录会被拒绝以避免串用旧产物。训练结束后用模型服务加载 checkpoint，再通过相同 rollout 入口在 `split = "test"` 的任务上评测。test 结果用于报告，默认不流入 distill。

## 开发验证

```bash
python3 -m unittest discover -s tests -v
ruff check worldline tests
ruff format --check worldline tests
```

真实 MuJoCo 测试需要 `rua` extra；核心契约、目录适配、数据和训练计划测试只需要 Python 3.12。
GitHub Actions 配置保存在 [CI 模板](ci/worldline.yml)，安装 MuJoCo 后运行全部平台测试和 Ruff。
模板可复制到 `.github/workflows/worldline.yml` 注册自动 workflow。正式 GPU benchmark 和模型训练性能需在对应资源节点另行验收。

### LIBERO 定点对照

在独立 LIBERO Python 环境里运行以下入口。该环境须配置好官方初态和渲染器，
模型服务须支持双图 Chat Completions，并注册名为 `Qwen3.5-9B` 的模型。

```bash
PYTHONPATH=. python examples/integrations/libero/evaluate.py \
  --endpoint http://127.0.0.1:8000 --output runs/libero-feedback \
  --mode feedback --case libero_spatial 2 9 --turns 40
```

在相同任务、初态和推理配置下，用独立输出目录分别运行 `baseline`、`format`、
`feedback`。三组共享归一化七维 OSC 动作和四步执行预算。`format` 额外接受
JSON 代码块。`feedback` 还提供相机画面中的近似世界轴方向、动作尺度和上一条
动作的实测位移。模拟器独立给出结果。计划、逐轮轨迹和报告写到指定目录。
这些定点对照用于小样本验证，不能据此估计完整套件成功率。

`--mode pose` 接受命名 JSON 字段 `dx_cm`、`dy_cm`、`dz_cm`、
`rx_rad`、`ry_rad`、`rz_rad` 和 `gripper`。平移沿世界坐标轴，
旋转是世界坐标系下的轴角增量，夹爪接受 `hold`、`open` 或 `close`。
位姿模式默认要求模型服务支持 Chat Completions 的 JSON 对象输出约束。
执行器将增量转换为固定目标，再用 LIBERO 的 OSC 控制器闭环追踪。
原生默认每个目标最多执行 50 个控制步，并受每局总控制步预算限制。反馈记录实测位移、
目标误差、夹爪命令和关节位置，以及动作结束原因。每轮观测、动作回复和执行结果进入会话，
图像以内容哈希归档。默认发送当前双图，使用 `--context-images 4` 额外保留上一轮双图。
使用相同的 `--case` 和 `--turns` 对比 `feedback` 与 `pose` 可保持每局总控制步预算一致。


位姿模式的 `--action-format json-object` 使用服务端 JSON 对象约束，
`--action-format final-block` 从回复末尾解析单个完整的 JSON 代码块。两种格式
均可独立搭配 `--reasoning`。为兼容已有命令，省略 `--action-format` 时，
开启思考默认选末尾代码块，关闭思考默认选 JSON 对象。截断消耗一个模型轮次。
评测轨迹记录回复结束原因、请求消息数量及实际发送的图像引用。

状态用厘米报告末端位置和夹爪开度，用弧度报告轴角。反馈同时提供实际位姿、
逐轴有符号的平移与旋转残差，以及实测夹爪开度变化。开度变化本身无法确认抓取。
做思考配对实验时可固定 `--action-format final-block --output-tokens 1024`，
只在实验组添加 `--reasoning`。`--turns` 控制模型决策次数，
`--control-steps` 可独立指定每局物理控制步数，缺省仍为轮数的四倍。
四图实验要求推理服务允许每个请求携带四张图像。

```bash
PYTHONPATH=. python examples/integrations/libero/reference_pick.py
```

参考验收默认使用 Spatial 任务 2 的初态 9。它在独立脚本中读取模拟器物体位置，
通过同一个位姿执行器验证夹合、抬升、搬运、释放及 LIBERO 成功判定。

位姿评测可通过 `--context-tokens` 限制单次请求的输入和输出总量，通过
`--episode-tokens` 限制整局累计用量。这两个选项使用 vLLM 的 `/tokenize`
预检图文输入，并缩减本轮输出上限。累计预算还要求生成端返回实际 token 用量。
`--reasoning --thinking-tokens 256 --output-tokens 512` 限制推理部分，
给最终动作块预留输出空间。服务端需支持思考预算并配置 Qwen 推理解析器。
报告记录整局终止原因与首条有效动作的时间和用量，逐轮日志记录截断和解析错误。

使用 `--context-overflow trim --context-tokens 4096` 可按服务端 tokenizer 的实际计数
删除最早的完整交互，优先保留系统指令、当前观测和最近一轮动作及反馈。每次裁剪后
重新计数。保留内容仍超限时会缩减输出预算或按上下文预算终止。默认的 `stop` 模式
沿用原来的预算行为。裁剪仅影响请求，完整会话与图像保存在轨迹和媒体目录。

采集训练轨迹和运行评测都使用同一个位姿入口。用一份经过审核的 JSON 清单声明互不
重叠的 `train` 和 `evaluation` 数组，每项是 `[suite, task_index, initial_state_index]`。
训练采集必须指定 `--split train --split-manifest <manifest.json>`，评测可指定
`--split evaluation --split-manifest <manifest.json>` 来复用同一划分。
两种用途都写出标准 Worldline 轨迹与带可信结果的记录，可用
`python -m worldline export <run-dir> --format rl --output <data.jsonl>`
或 `--format sft` 导出。导出器会排除评测轨迹。新采集的回合如果含有解析失败或截断的动作，
即使最终完成任务，也会从 SFT 导出排除，完整轨迹仍可用于诊断。此入口负责采集，权重更新由独立训练器完成。

### TurboRUA 兼容复评

用 `evaluate.py --mode pose --turborua-controller /path/to/controller.py` 启用兼容执行。
控制器文件取自 TurboRUA 修订 `742b00148a5af9113363fac0a7cffbd7c36c4d7a`
的 `turborua/envs/libero/controller.py`，加载时校验 SHA-256。
模式接受七字段位姿动作，平移上限为每轴 60 cm，旋转上限为每轴 3.2 rad。
机械臂经 10 步张爪初始化，随后使用 TurboRUA 控制器执行。
LIBERO Spatial 的上游每局预算为 220 步，通过 `--control-steps 220` 指定。
复评可用 `--model` 选择服务中的基础模型或 adapter，用 `--pose-prompt` 加载训练时的系统提示词。
配对时为两个模型传入同一份 `--split-manifest` 和相同的预算。

### 原生位姿执行预算对照

原生位姿入口支持 `--target-steps`，省略时稳定模式使用 50 步，
`--legacy-pose` 使用旧版 24 步。用同一组初态和
`--control-steps 220` 对照单目标预算时，分别指定 `--target-steps 24`、
`--target-steps 50` 或 `--target-steps 100`。实际单目标上限为该值和
整局剩余步数中的较小值，到位或停滞仍可提前结束。运行计划会记录实际配置。

原生稳定跟踪是默认位姿模式，也可显式指定 `--stable-pose`。采集和评测使用相同参数。
该配置开局主动张爪，根据末端速度调整 OSC 增量，并检查夹爪内部命令和指间距
是否稳定。它默认每目标 50 步，可用 `--target-steps` 覆盖。逐轮反馈记录固定目标、
实际位姿、剩余误差和夹爪命令是否执行到位。该状态不等同于抓取成功。

加上 `--trace-control` 时，逐轮日志还会保存每个控制步的底层指令和实测状态，适合
对照回放。启用该选项不会改变策略看到的反馈。

对于使用 `--trace-control` 保存的原生位姿回合，可在同一 LIBERO 环境中运行
`PYTHONPATH=. python examples/integrations/libero/replay_control.py <episode-dir>`。
工具检查仿真版本、任务及初态哈希和控制步预算，重放底层指令，并报告首次位姿、
接触或任务判定分歧。接触对只写入诊断轨迹，不会发送给策略。它验证的是记录的执行过程，不会调用模型。
参考抓放可以用 `examples/integrations/libero/reference_pick.py --stable-pose` 检查。

原生稳定模式默认使用简化回执和受阻停稳。控制器分别跟踪平移和旋转误差。
连续 6 个控制步无有效进展，或连续 2 个低速步无有效进展时，控制器将跟踪目标
固定在当时的实测位姿，停稳后返回。制动计入单目标和整局预算，回执残差仍以
原请求目标为准。模型收到简化回执，逐轮日志保留完整反馈。

`--osc-full-inertia` 在开局稳定后启用 robosuite OSC 的完整任务空间惯量计算。

对以底座原点为位置基准、使用宽幅动作的 TurboRUA 数据训练版本，可通过
`--wide-base-origin --pose-prompt <checkpoint-prompt>` 使用对应的模型接口。
此前的 Spatial 评测使用以下预算，其余解码和上下文参数按评测计划固定。

```text
--mode pose --wide-base-origin --pose-prompt <checkpoint-prompt>
--target-steps 50 --control-steps 220 --turns 35
```

评测结果还会将执行配置写入比较键。更换底层惯量模式、预算、停止条件或仿真版本
时，即使任务和初态相同，偏好导出也只会配对执行配置一致的回合。

稳定跟踪会区分夹爪已到位、仍在运动和张开受阻。夹爪闭合在物体上时，
只要控制命令已经到位、指间距稳定，也可结束闭爪动作。夹爪张开途中受阻时，
位姿到位后，日志记录 `gripper_blocked`，模型收到 `stopped` 和实测夹爪开度。

跨任务的基础动作验收可运行
`PYTHONPATH=. python examples/integrations/libero/reference_motion.py`。
它在官方 Spatial 初态上检查平移、旋转、开合夹爪、下探受阻与后撤，
使用 CPU 仿真并逐场景输出判定和控制步。传 `--legacy-pose` 可在相同的开局
张爪条件下比较旧控制器。

`reference_pick.py --case TASK INIT --headless` 可跨初态生成本地参考动作。
`reference_batch.py --output <fixture-dir> --case TASK INIT` 可重复传入 `--case`，
经正式采集入口运行这些动作，逐局核对 verifier 和控制步重放，再确认只有成功回合
进入验收用 SFT 文件。该脚本启动的是本地参考策略服务，输出仅用于验收。

`evaluate.py --render-on-demand` 只在请求策略动作时渲染两幅图，底层控制步只更新
仿真与机器人状态。按需读取的是轮次边界的相机画面，和 robosuite 相机观测的
子步采样时刻不同。运行计划和执行配置标识会记录此选项。采集和复评若要对照视觉
策略，应使用同一种图像采样方式。控制指令重放无需相机渲染，可在无显示环境运行。

两个相机采样方式可用 `compare_render_modes.py <reference-episode> <candidate-episode>`
对照控制轨迹、相机图像哈希和采集耗时。

### 原生位姿执行器验收范围

采用本次默认配置之前，在 robosuite 1.4.0、MuJoCo 2.3.7 的 LIBERO Spatial 仿真中，用本地参考
策略做了 10 个任务、每任务 2 个官方初态的新旧配对验收。两套配置在相同的
12 个初态通过 verifier，稳定模式在这些成功配对中少用的控制步中位数为 14。
独立的批量导出验收覆盖 3 个任务、12 个初态，12 局均可逐步重放，11 局成功
并导出 11 条 SFT 记录。成功但包含非法动作的额外回合可重放，SFT 导出将其排除。
这些检查使用本地参考策略，验证执行器与采集链路。
