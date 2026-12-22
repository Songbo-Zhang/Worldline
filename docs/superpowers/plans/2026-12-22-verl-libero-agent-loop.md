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

### Task 1: Extend the Worldline episode contract for canonical RUA actions

**Files:**
- Modify `worldline/learning/bridge.py` and `worldline/learning/service.py`
- Modify `tests/test_training_service.py`

- [ ] Add tests that begin a train-only LIBERO task, submit one canonical action using a stable request ID, verify replay returns the saved response without executing twice, and confirm `finish` returns the trusted verifier result.
- [ ] Add a test that a changed payload with the same request ID is rejected and an ambiguous prior request produces `valid=false` with `reward=null`.
- [ ] Run `python3 -m unittest tests.test_training_service -v` and confirm the new tests fail because the service has no canonical action operation.
- [ ] Add an explicit `act` service operation taking `episode_id`, a validated canonical action, and `request_id`. Route it through `NativeTrainingSession.advance` as an assistant action call while preserving the actual generated assistant text in the trace. Keep the verifier reachable only through trusted `finish`.
- [ ] Re-run `python3 -m unittest tests.test_training_service -v` and verify exactly-once action execution and trusted outcomes.

### Task 2: Build a source-bound verl prompt dataset and trusted reward filter

**Files:**
- Create `examples/integrations/libero/verl_data.py`
- Create `tests/test_libero_verl_data.py`
- Modify `examples/integrations/libero/grpo.example.json`

- [ ] Write tests using the committed LIBERO inventory and split manifest. Assert every produced prompt references a declared train initial state, no held-out case is emitted, every source hash matches the inventory, and invalid service outcomes are excluded while reward 0 is retained.
- [ ] Run `python3 -m unittest tests.test_libero_verl_data -v` and confirm the tests fail because the converter is absent.
- [ ] Implement a small JSONL converter with `data_source`, `prompt`, `extra_info` (`task_key`, `case`, `initial_state_sha256`, `source_revision`, `episode_seed`), and `agent_name`. Do not include a precomputed reward or held-out sample.
- [ ] Implement trusted outcome normalization that requires `valid is True` and a finite reward in `[0, 1]`; return no score for infrastructure failures instead of converting them to zero.
- [ ] Re-run `python3 -m unittest tests.test_libero_verl_data -v` and confirm the new contract passes.

### Task 3: Implement the lazy verl multimodal AgentLoop

**Files:**
- Create `worldline/learning/verl_agent_loop.py`
- Create `tests/test_verl_agent_loop.py`
- Modify `pyproject.toml` only if a named optional extra is needed for the tested pinned verl version

- [ ] Write tests with a small fake token-in/token-out server and a real local fake Worldline episode service. Assert two turns use one episode ID, image-bearing user messages reach the processor, the exact generated token IDs are returned without decode/re-encode, tool/observation response tokens receive a zero response mask, and canonical actions reach the service.
- [ ] Add tests that invalid actions terminate as valid task failures with verifier reward 0, while simulator/service errors produce `valid=false` and no reward.
- [ ] Run `python3 -m unittest tests.test_verl_agent_loop -v` and confirm the tests fail because no verl AgentLoop exists.
- [ ] Implement an `AgentLoopBase` subclass behind lazy imports. Build initial multimodal prompt tokens with the pinned verl continuous-token/processor API, call `LLMServerClient.generate` with token IDs, append generated IDs unchanged, decode only to parse the RUA action, and append canonical Worldline observation feedback using verl's response-mask convention.
- [ ] Ensure loop completion records `episode_id` and `valid` for trusted reward finalization, then close or abort every service episode on all exits.
- [ ] Pin the exact verl revision in the integration requirements/config. Run focused tests against the installed pinned verl classes and confirm no verl modules load from Worldline core imports.

### Task 4: Replace the custom GRPO sampler and update path

**Files:**
- Create a focused verl trainer/launch module under `examples/integrations/libero/`
- Modify `examples/integrations/libero/grpo.example.json`
- Remove `examples/integrations/libero/grpo_rollout.py`, `grpo_update.py`, and `grpo_run.py` after the replacement passes the same lifecycle and update checks
- Modify `tests/test_libero_grpo.py` to cover the new entry point and remove tests for deleted custom optimizer logic

- [ ] Add a failing test that loads the verl recipe, checks the pinned revision, routes train-only data to the custom AgentLoop, and rejects a split/config mismatch.
- [ ] Add an integration test with a tiny supported VLM or deterministic fixture that produces one verl GRPO update from multiple Worldline service episodes and verifies a changed trainable parameter.
- [ ] Run the focused test and verify it fails because the verl trainer entry point is missing.
- [ ] Implement the minimal verl GRPO config using its async rollout mode, custom AgentLoop, Worldline trusted reward hook, model adapter settings, and `num_return_sequences` needed for grouped rewards.
- [ ] Verify batch construction keeps unscorable samples out of advantage computation and that valid zero rewards remain in groups.
- [ ] Run focused tests and verify one update changes weights and the custom runner is no longer used by the LIBERO example entry point.

### Task 5: Add interruption recovery and remove the legacy custom optimizer

**Files:**
- Modify the verl launch module and job manifest code under `worldline/learning/`
- Add recovery cases to `tests/test_training_resume.py` and `tests/test_libero_grpo.py`

- [ ] Add a failing recovery test that interrupts after a verl checkpoint, resumes a new process, and checks optimizer/global-step counters and policy lineage.
- [ ] Run the focused recovery test and confirm no verl checkpoint recovery contract exists.
- [ ] Implement resumable launch metadata with hashes for verl revision, trainer config, base model, train dataset, split, and exported checkpoint. Resume only from verl's own complete checkpoint and do not replay episodes with ambiguous service requests.
- [ ] Verify the resumed process advances from the saved optimizer step and creates the next checkpoint.
- [ ] Remove the old GRPO optimizer implementation only after both fresh-update and recovery tests pass.

### Task 6: Verify real LIBERO rollout and document operation

**Files:**
- Modify `docs/worldline/live-training.md`, `docs/worldline/acceptance.md`, and `docs/worldline/rua.md`
- Modify or add the LIBERO verl example recipe

- [ ] Run the Worldline service with pinned LIBERO/MuJoCo dependencies and launch one real verl rollout on declared train initial states.
- [ ] Verify multi-turn dual-camera prompts, exact sampled response IDs/logprobs, action feedback, trusted verifier result, and distinct task-failure versus infrastructure handling.
- [ ] Run one real GRPO optimizer update, interrupt at a published checkpoint, resume in a new process, and verify exported weights reload.
- [ ] Run the frozen Spatial held-out paired evaluation using the same model adapter, protocol, controller, budgets, and verifier. Keep these cases out of the verl training dataset.
- [ ] Run `python3 -m unittest discover -s tests -v`, `ruff check worldline tests`, `ruff format --check worldline tests`, and `git diff --check`. Report exact pass/skip counts and the real-model/LIBERO validation scope.

## Self-review

- The plan covers custom AgentLoop, multimodal token fidelity, Worldline episode identity, trusted verifier reward, task-failure versus infrastructure distinction, train-only source manifests, GRPO update, resume, cleanup of the custom runner, real LIBERO validation, docs, and full repository checks.
- Throughput benchmarking against the old runner is excluded by the user's clarification.
- PPO, SFT migration, data collection expansion, and changes to held-out task definitions are outside scope.
