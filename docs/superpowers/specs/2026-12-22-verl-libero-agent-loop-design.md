# verl LIBERO AgentLoop Design

## Objective

Move the Worldline LIBERO online GRPO path from its custom rollout and optimizer runner to verl's agent-loop and trainer orchestration while keeping LIBERO episode state and trusted rewards in Worldline.

## Current boundary

Worldline already provides `EpisodeRegistry`, `EpisodeClient`, and a `WorldlineEnvironmentTool` implementation for verl's `BaseTool`. The current LIBERO GRPO entry point still launches `grpo_rollout.py` workers, samples through separate vLLM endpoints, records prompt/response token IDs and log probabilities, then invokes `grpo_update.py` for a custom GRPO optimizer step. The existing tool adapter has lifecycle tests but is not used by this LIBERO runner.

## Proposed architecture

verl owns training data loading, rollout workers, model generation, token/log-probability bookkeeping, GRPO advantage/loss, optimizer updates, and trainer checkpointing. A Worldline LIBERO `AgentLoop` owns one rollout's dialogue and action cycle. It begins one Worldline episode, converts canonical observations through the selected RUA model adapter, asks verl's generation server for the next response, parses the canonical action, advances the same Worldline episode, and appends measured feedback until terminal state or budget exhaustion.

The episode service owns simulator process and scene lifetime, action execution, retry/idempotency records, and the trusted verifier. The agent loop never receives the verifier result during interaction. At episode finalization, trusted trainer-side reward integration obtains `valid` and reward from `finish`. Valid task failures keep reward zero. Infrastructure failures have no reward and must be removed from advantage computation. The exact verl reward hook and agent-loop API will be pinned to one tested verl revision during implementation.

The rollout dataset contains only declared LIBERO train initial states and source/split evidence. Evaluation initial states remain outside online rollout input. RUA adapter identity, task/initial-state identity, sampling settings, budgets, and episode IDs are carried into rollout metadata. The first migration target is GRPO. PPO and SFT are outside this change.

## Components

- `worldline/learning/`: episode-service client integration and trusted reward handling, with lazy verl imports.
- `examples/integrations/libero/`: verl configuration, train-only rollout data preparation, and a small real GRPO entry point.
- `tests/`: fake-service AgentLoop tests for lifecycle, canonical action conversion, token response masks, valid zero reward, and infrastructure exclusion.
- `docs/worldline/live-training.md`, `docs/worldline/acceptance.md`, and the LIBERO integration guide: supported commands, pinned dependency, recovery semantics, and measured acceptance results.

The existing custom LIBERO GRPO runner is removed after the verl path passes the same one-update recovery and trusted-reward checks. Shared LIBERO inventory, model adapter, scene adapter, and paired evaluation remain Worldline-owned.

## Failure and recovery behavior

Each rollout has a stable episode ID and each mutating environment request has an idempotency key. Ambiguous service outcomes invalidate that rollout and never become reward zero. A completed verifier result is reusable and remains immutable. verl resumes only from its own valid trainer checkpoint. The job manifest binds the verl revision, config, model revision, dataset/split hashes, action adapter, and exported checkpoint.

## Validation

1. Run adapter and episode-service contract tests without importing verl in Worldline core.
2. Run a real LIBERO agent-loop episode and verify every action, observation, and final verdict through Worldline.
3. Run one real GRPO optimizer update with multiple samples per declared training initial state. Verify exact generated token/log-probability alignment, a nonzero optimizer update, and trusted reward propagation.
4. Interrupt after a published trainer checkpoint, resume in a new process, and verify optimizer counters and policy lineage.
5. Compare throughput against the current runner on the same model, GPU allocation, train cases, sample count, and budgets. Report episodes/hour, update wall time, valid/invalid/unscorable counts, and accelerator utilization. Do not claim an efficiency gain without this comparison.
6. Re-run the frozen Spatial held-out comparison with the same protocol, budgets, seeds, controller and verifier. Keep held-out cases out of the verl dataset.

## Decision criteria

The migration is accepted when one complete verl GRPO step uses Worldline episodes and trusted rewards, resumes from a real verl checkpoint, and produces auditable metrics. Any throughput claim is reported separately from successful framework integration. If verl's pinned agent-loop API cannot preserve the selected RUA adapter's multimodal inputs and exact sampled-token contract, stop at a tested integration boundary rather than silently fall back to the old sampler.
