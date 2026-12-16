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

- **Data production.** The data factory generates versioned tasks and exports verified trajectories
  as SFT, preference, and RL data where the evidence supports each format. The LIBERO pose entry
  point shares its observation, action, feedback, budgets, and scoring between evaluation and training
  collection. A fixture verified export and held-out exclusion. Successful multi-turn LIBERO visual
  demonstrations still need to be collected for training.
- **Post-training.** An external Qwen3.5-9B smoke run verified single-GPU RGB LoRA SFT, weight updates,
  adapter reload, and visual reevaluation on the native MuJoCo reach fixture. The two-GPU DDP smoke
  run used text state. Training directly from Worldline-exported multi-turn LIBERO image trajectories,
  distributed visual SFT, and online RL updates remain to be validated.
- **Inference and evaluation.** Qwen3.5-9B has received two camera images and robot state, executed pose
  actions, and received feedback and independent LIBERO verdicts. A reference policy completed one
  official initial state through the same controller. Token-aware trimming extended live model
  rollouts. Sampled model runs still failed and the extended blocked run showed no recovery. The
  earlier 0/600 baseline used the previous direct-control protocol.
  [RUA usage and integration](docs/worldline/rua.md)

### Next milestone

Run a reproducible **LIBERO visual data → VLM SFT → held-out RUA reevaluation** experiment:

1. Collect a small set of verified successful trajectories from declared training initial states.
   Preserve both camera views, pose actions, and execution feedback for alignment, grasp, lift,
   transport, and release. Include recovery examples where available. Declare the held-out cases in
   advance and document whether the split tests unseen initial states or unseen tasks.
2. Use the existing `worldline train` external-trainer entry point to consume the exported trajectories.
   Verify image loading and preprocessing, assistant action supervision, weight updates, and adapter
   reload on a small real-data run before scaling to distributed visual SFT.
3. Compare the base model and the trained adapter on the same held-out cases with the same pose
   protocol, context policy, and budgets. Report verifier success alongside alignment, lift, and
   response to blocked actions where measurable. Use the base model evaluated under the current pose
   protocol as the paired comparison.

Advance this milestone through a reloaded adapter and a scored held-out comparison. Record the
observed result and use it to decide whether to expand demonstrations, collect more recovery data,
or evaluate online RL.

## Embodied First Exam (EFE)

EFE is a pinned external Git submodule at `third_party/embodied-first-exam/`, not Worldline source.
Preserve its internal layout and task DIGESTs. For work inside that checkout, read its own
`AGENTS.md`, `README.md`, `CONTRIBUTING.md`, `docs/protocol/README.md` and `docs/protocol/running.md`.
The eight invariants in EFE protocol Appendix H bind all EFE tasks and official runs.
Task-only upstream contribution rules apply inside EFE, not to Worldline platform changes.

Fix adapter defects in Worldline. A deliberate upstream update must use a reviewed commit and update
the pin and [provenance documentation](docs/worldline/upstreams.md) together.
