# AGENTS.md — Worldline

Worldline is an independent framework for generating tasks, evaluating stateful agents, and turning
verified trajectories into training data. The RUA (robot use agent) development path connects data
production, vision-language model post-training, and closed-loop inference and evaluation. CUA covers
computer use.

## Start here

- Read [README.md](README.md), [the architecture](docs/worldline/architecture.md), and
  [CONTRIBUTING.md](CONTRIBUTING.md) before changing the platform. Use the
  [documentation index](docs/worldline/README.md) for subsystem guides.
- Cross-domain platform code belongs in `worldline/`. Put domain behavior in `worldline/domains/`,
  regression tests in `tests/`, and runnable recipes and fixtures in `examples/`.
- Follow the subsystem that owns the change. `data_factory/` owns source manifests and task generation,
  `runtime/` owns environment sessions and batch recovery, `agents/`, `harnesses/`, and `models/` own
  model interaction and serving, and `datasets.py`, `distill.py`, and `learning/` own data conversion
  and trainer handoff. These module paths are relative to `worldline/`.

## Platform and data boundaries

- Keep public contracts independent of Harbor and domain-specific action/observation schemas.
- Connect external systems through `worldline/adapters/` and the relevant plugin entry points.
- Keep environment/evaluation, trace transformation and model training separate. Tasks and sandboxes never depend on trainers.
- Keep optional backends lazy. Core imports must stay independent of simulators, browsers, Harbor,
  serving libraries, and trainers.
- Obtain final verdicts and rewards from the trusted verifier channel. Keep verifier access out of
  agent tools and preserve earlier attempts and usage on retry. Never retry an agent failure as infrastructure.
- Record source revision and evidence when applicable, task/environment/model/Harness versions, seeds,
  effective budgets, data splits and groups, and trusted verdicts. Keep held-out traces out of training.

## Validation and handoff

Run these checks from the repository root with a Python version supported by `pyproject.toml` (3.12+):

```bash
python3 -m unittest discover -s tests -v
ruff check worldline tests
ruff format --check worldline tests
```

- Check the normal CLI or plugin entry point when changing its behavior. Report what ran, what was
  skipped, and any backend dependencies needed for the remaining validation.
- Use [the acceptance guide](docs/worldline/acceptance.md) for real models, formal benchmarks,
  desktop VMs, and training jobs. Report fixture results and actual deployment results with their scope.
- Update the owning guide and affected examples when changing public commands, contracts, data formats,
  or operational procedures. Keep durable rules and links here. Record progress and outstanding work
  in the task or review where the work is tracked.
- Use the repository's configured human commit identity. Do not add AI/bot authors or AI `Co-authored-by` trailers.
- Do not publish deployment addresses, private workflow details or personal machine paths. Use localhost
  or reserved example domains in examples. Keep runs, datasets, model weights and credentials out of Git.

## RUA status and next milestone

### Validation so far

- **Native LIBERO execution and data collection.** Evaluation and collection share the Worldline
  pose controller, with compact feedback, settling after stalls, and a default 50 control steps
  per target. A scripted LIBERO Spatial grasp-and-place fixture passed the verifier, replayed all
  94 control steps, and exported one SFT example. The pinned inventory covers 6,500 initial states
  across all five LIBERO suites. A full-suite factory dry-run planned all 6,500 tasks. Collecting
  teacher trajectories at scale and fine-tuning a VLM directly on Worldline traces are still open.
  See [RUA usage and integration](docs/worldline/rua.md).
- **Distributed visual SFT.** Qwen3.5-4B completed one epoch (822 updates) on the 3,288 released
  TurboRUA trajectories with original images, reasoning, and actions, using two GPUs with ZeRO-2,
  sequence parallelism, and CPU offload. The full epoch-1 checkpoint was exported and reloaded for
  evaluation. SFT was deliberately stopped during epoch 2 at global update 977. Epoch 1 is the
  available model export and does not include optimizer state.
- **Closed-loop evaluation.** Epoch 1 scored 0/100 on the fixed LIBERO Spatial split with the earlier
  Worldline model-facing prompt and action format. The model requested zero arm motion on 3,497 of
  3,500 turns. Re-evaluation on the same initial states restored meaningful first-step motion and
  task successes using TurboRUA's prompts, observations, thinking, action format, and controller.
  Those settings changed together. The available paired report contains one scored initial state,
  with reward 1 for both epoch 1 and the updated checkpoint. The planned 100-case re-evaluation is
  not complete. The split tests familiar tasks on held-out initial states. Local checks found no
  matching official training demonstration initial states, but the released trajectories do not
  carry per-episode initial-state IDs.
- **Second VLM adapter smoke.** SmolVLM2-2.2B-Instruct loaded from a local checkpoint and completed
  three rounds of dual-camera inference through `base-pose-json`. All three canonical no-op actions
  reached the Worldline controller, and the trusted verifier returned reward 0. This verifies the
  inference handoff only. SmolVLM2 has not completed SFT through the external trainer contract.

### Next milestone

Build a reusable visual SFT path for LIBERO while preserving the trainer boundary:

1. Complete a real resumable visual SFT job through the external trainer contract using Worldline-generated Data Factory traces. Verify tokenizer, processor, chat template, image inputs, assistant masks, exported checkpoint identity, and held-out paired evaluation. SmolVLM2 currently has inference-path evidence only.
2. Extend the source inventory, native task generation and evaluation manifests across all official LIBERO suites. Preserve explicit initial-state split groups and keep evaluation states out of training.
3. Keep the checkpoint-specific Qwen compatibility mapping isolated from the canonical model adapter contract. Validate additional model families as full training integrations, not only inference adapters.

No increase in collected training episodes is required to build these interfaces. GRPO remains the verified online RL path. PPO can use the same protocol, source manifests, rollout evidence and paired evaluation once a PPO trainer is selected.

## Embodied First Exam (EFE)

EFE is a pinned external Git submodule at `third_party/embodied-first-exam/`, not Worldline source.
Preserve its internal layout and task DIGESTs. For work inside that checkout, read its own
`AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `docs/protocol/README.md` and `docs/protocol/running.md`.
The eight invariants in EFE protocol Appendix H bind all EFE tasks and official runs.
Task-only upstream contribution rules apply inside EFE, not to Worldline platform changes.

Fix adapter defects in Worldline. A deliberate upstream update must use a reviewed commit and update
the pin and [provenance documentation](docs/worldline/upstreams.md) together.
