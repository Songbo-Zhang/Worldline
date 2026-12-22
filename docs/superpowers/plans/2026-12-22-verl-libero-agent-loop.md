# verl LIBERO AgentLoop Implementation Plan

> **For agentic workers:** Execute inline in task order. Each task ends with its focused tests before the next task.

**Goal:** Replace the custom Worldline LIBERO GRPO sampler and optimizer with verl's async multimodal AgentLoop and GRPO trainer while preserving Worldline episode ownership and trusted rewards.

**Architecture:** The verl AgentLoop generates assistant tokens through verl's token-in/token-out server, converts the response through the registered RUA adapter, and sends the canonical action to a persistent Worldline episode. A trusted reward hook finalizes the episode and excludes unscorable infrastructure outcomes. verl owns GRPO updates and trainer checkpoints. Worldline owns simulator lifetime, provenance, verifier, and durable service requests.

**Tech Stack:** Python 3.12+, Worldline episode service, pinned verl commit, verl AsyncLLMServer, vLLM or SGLang, LIBERO/MuJoCo.

---

## File responsibilities

- `worldline/learning/bridge.py` and `service.py` own stateful episodes, request idempotency, and trusted final outcomes.
- `worldline/learning/verl_tools.py` owns optional verl tool binding. New agent-loop glue must stay in a lazy optional integration module.
- `examples/integrations/libero/` owns the pinned verl recipe, source-bound train prompt dataset, and launch entry point.
- `tests/` owns dependency-free lifecycle, reward-filter, data-split, and rollout-contract tests.
- `docs/worldline/live-training.md`, `acceptance.md`, and `rua.md` describe the migrated entry point and validated scope.

## Implementation and verification

- [x] Reuse the Worldline `begin`, `advance` and `finish` calls. Add a public
  `observe` operation for canonical feedback, and report cumulative native steps
  to the trusted verifier.
- [x] Bind the train-only Parquet to the LIBERO inventory and split. Check the
  episode identity before sampling.
- [x] Wire the optional verl 0.10.0 AgentLoop, token/logprob preservation,
  masked environment feedback, and trusted terminal reward.
- [x] Load the configured trainer, verify the FSDP checkpoint layout in a
  fixture, and run a two-turn LIBERO service integration with real verl
  multimodal token processing and fixture generation.
- [ ] Verify a nonzero GRPO update with real policy samples, then restart from
  its published checkpoint and validate the optimizer and export.
- [ ] Evaluate the resulting checkpoint against the parent on the frozen
  Spatial held-out split. Remove legacy training scripts after validating the
  new training and independently runnable paired evaluation.
