"""Run one synchronous, outcome-only GRPO update from verified LIBERO rollouts."""

import argparse
import json
import math
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from worldline.storage import file_sha256 as file_hash


def group_advantages(samples, minimum_valid):
    groups = defaultdict(dict)
    seen = set()
    for case, sample, reward in samples:
        case = tuple(case)
        if (case, sample) in seen:
            raise ValueError(f"duplicate rollout {case} sample {sample}")
        seen.add((case, sample))
        if reward is not None:
            if reward not in (0, 1):
                raise ValueError("GRPO requires binary verifier rewards")
            groups[case][sample] = reward
    result = {}
    for case, rewards in groups.items():
        if len(rewards) < minimum_valid or len(set(rewards.values())) == 1:
            continue
        mean = statistics.mean(rewards.values())
        scale = statistics.pstdev(rewards.values()) + 1e-6
        result.update({(case, sample): (reward - mean) / scale for sample, reward in rewards.items()})
    return result


def load_episodes(paths, policy_sha256):
    episodes = {}
    split = None
    for root in paths:
        plan = json.loads((root / "plan.json").read_text())
        if plan["split"] != "train" or plan["policy_sha256"] != policy_sha256:
            raise ValueError(f"rollouts must be train data from the source policy: {root}")
        if split is None:
            split = plan["split_manifest"]
        if split != plan["split_manifest"]:
            raise ValueError("rollout manifests disagree")
        train = {tuple(case) for case in split["train"]}
        held_out = {tuple(case) for case in split["evaluation"]}
        hashes = {tuple(case): value for case, value in plan["init_hashes"]}
        if train & held_out or {hashes[c] for c in train} & {hashes[c] for c in held_out}:
            raise ValueError("held-out initial states overlap rollout training data")
        for path in sorted(root.glob("*/*/sample-*/result.json")):
            if not path.parent.name.removeprefix("sample-").isdigit():
                continue
            row = json.loads(path.read_text())
            case, sample = tuple(row["case"]), row["sample"]
            if (
                case not in train
                or row["init_sha256"] != hashes[case]
                or row["policy_sha256"] != policy_sha256
                or row["split"] != "train"
            ):
                raise ValueError(f"rollout lineage mismatch: {path}")
            if row["valid"] is not True and row["reward"] is not None:
                raise ValueError(f"invalid rollout has a reward: {path}")
            if row["valid"] is True and row["reward"] not in (0, 1):
                raise ValueError(f"valid rollout has no binary verifier reward: {path}")
            if (case, sample) in episodes:
                raise ValueError(f"duplicate rollout: {path}")
            episodes[case, sample] = (path.parent, row["reward"])
    return episodes


def read_turns(directory):
    journal = directory / "turns.jsonl"
    turns = [json.loads(line) for line in journal.read_text().splitlines()]
    context = [json.loads((directory / "system.json").read_text())]
    for index, turn in enumerate(turns):
        context.append(turn["observation"])
        if index != turn["turn"] or len(context) != turn["request_message_count"]:
            raise ValueError("rollout prompt history is incomplete")
        response_ids, logprobs, mask = (turn[key] for key in ("response_ids", "old_logprobs", "response_mask"))
        if (
            not response_ids
            or len(response_ids) != len(logprobs)
            or mask != [1] * len(response_ids)
            or any(not -9999 < value <= 0 for value in logprobs)
        ):
            raise ValueError("invalid sampled response IDs, logprobs or mask")
        yield (*context,), turn
        context.append(turn["assistant"])


def prepare_prompt(processor, context, directory, expected):
    messages = []
    for message in context:
        content = message["content"]
        if isinstance(content, list):
            content = [
                {"type": "image", "path": str(directory / item["path"])} if item["type"] == "image" else item
                for item in content
            ]
        messages.append({**message, "content": content})
    batch = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_dict=True,
        return_tensors="pt",
    )
    actual = batch["input_ids"][0].tolist()
    if actual != expected:
        first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
        raise ValueError(f"trainer and sampler prompt IDs differ at {first} ({len(actual)} vs {len(expected)} tokens)")
    return batch


def grpo_loss(torch, new, old, advantage, clip):
    ratio = (new - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def optimizer_step(optimizer_state, expected):
    counters = {int(state["step"]) for state in optimizer_state["state"].values()}
    if counters != ({expected} if expected else set()):
        raise ValueError(f"optimizer counters {counters} disagree with global step {expected}")
    return expected


def train(args, episodes, advantages, processor):
    import torch
    import torch.nn.functional as functional
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from transformers import Qwen3_5ForConditionalGeneration

    class LowRankValue(nn.Module):
        def __init__(self, base, rank):
            super().__init__()
            self.base = base
            weight = base.weight
            self.down = nn.Parameter(torch.empty(rank, weight.shape[1], device=weight.device))
            self.up = nn.Parameter(torch.zeros(weight.shape[0], rank, device=weight.device))
            nn.init.normal_(self.down, std=0.02)
            self.scale = 2.0

        def forward(self, x):
            return functional.linear(x, self.merged_weight(), self.base.bias)

        def merged_weight(self):
            return (self.base.weight.float() + self.scale * (self.up @ self.down)).to(self.base.weight.dtype)

    torch.manual_seed(args.seed)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model or args.model,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval().requires_grad_(False)
    attention = model.model.language_model.layers[-1].self_attn
    projection = LowRankValue(attention.v_proj, args.rank)
    attention.v_proj = projection
    parameters = [projection.down, projection.up]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0)
    parent_step = 0
    if args.base_model:
        prior = json.loads((args.model / "grpo_update.json").read_text())
        parent_step = prior["global_step"]
        if (
            prior["export_sha256"] != args.policy_sha256
            or prior["base_sha256"] != args.base_sha256
            or prior["lora_rank"] != args.rank
            or prior["learning_rate"] != args.learning_rate
            or prior["clip"] != args.clip
            or file_hash(args.model / "training_state.pt") != prior["training_state_sha256"]
        ):
            raise ValueError("parent checkpoint or optimizer configuration mismatch")
        state = torch.load(args.model / "training_state.pt", map_location="cpu", weights_only=True)
        if state["step"] != parent_step:
            raise ValueError("optimizer state global step disagrees with published policy")
        optimizer_step(state["optimizer"], parent_step)
        with torch.no_grad():
            projection.down.copy_(state["down"])
            projection.up.copy_(state["up"])
        optimizer.load_state_dict(state["optimizer"])
    with torch.no_grad():
        parent_weight = projection.merged_weight().clone()
    if args.base_model:
        from safetensors import safe_open

        key = f"model.language_model.layers.{len(model.model.language_model.layers) - 1}.self_attn.v_proj.weight"
        with safe_open(args.model / "model.safetensors", framework="pt") as weights:
            if not torch.equal(parent_weight.cpu(), weights.get_tensor(key)):
                raise ValueError("restored adapter does not reproduce published policy")

    def loss_for_chunk(hidden, targets, old, advantage, weight):
        logits = model.lm_head(hidden).float()
        cross_entropy = functional.cross_entropy(logits, targets, reduction="none")
        new = -cross_entropy
        loss = grpo_loss(torch, new, old, advantage, args.clip).sum() * weight
        difference = (new.detach() - old).abs()
        return loss, difference.sum(), difference.max()

    losses, total_delta, max_delta, token_count = [], 0.0, 0.0, 0
    for key, advantage in sorted(advantages.items()):
        directory, reward = episodes[key]
        turns = list(read_turns(directory))
        episode_tokens = sum(len(turn["response_ids"]) for _, turn in turns)
        if not episode_tokens:
            raise ValueError(f"no sampled response tokens in {directory}")
        weight = 1 / (len(advantages) * episode_tokens)
        for context, turn in turns:
            batch = prepare_prompt(processor, context, directory, turn["prompt_ids"]).to("cuda:0")
            prompt_length = batch["input_ids"].shape[-1]
            targets = torch.tensor(turn["response_ids"], dtype=torch.long, device="cuda:0")
            old = torch.tensor(turn["old_logprobs"], dtype=torch.float32, device="cuda:0")
            batch["input_ids"] = torch.cat([batch["input_ids"], targets[None, :-1]], dim=-1)
            for field, pad in (("attention_mask", 1), ("mm_token_type_ids", 0)):
                batch[field] = functional.pad(batch[field], (0, len(targets) - 1), value=pad)
            hidden = model.model(**batch, use_cache=False).last_hidden_state[0, prompt_length - 1 :]
            if hidden.shape[0] != len(targets):
                raise RuntimeError("causal scoring positions do not match sampled tokens")
            chunks = [
                checkpoint(loss_for_chunk, h, t, o, advantage, weight, use_reentrant=False)
                for h, t, o in zip(hidden.split(128), targets.split(128), old.split(128))
            ]
            loss = sum(chunk[0] for chunk in chunks)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite GRPO loss")
            loss.backward()
            loss_value = loss.item()
            losses.append(loss_value)
            total_delta += sum(chunk[1].item() for chunk in chunks)
            max_delta = max(max_delta, *(chunk[2].item() for chunk in chunks))
            token_count += len(targets)
            print(
                json.dumps(
                    {
                        "case": key[0],
                        "sample": key[1],
                        "reward": reward,
                        "turn": turn["turn"],
                        "tokens": len(targets),
                        "loss": loss_value,
                    }
                ),
                flush=True,
            )
            del loss, chunks, hidden, batch

    mean_delta = total_delta / token_count
    if mean_delta > args.max_mean_logprob_error:
        raise RuntimeError(f"source-policy learner/sampler mean absolute logprob difference {mean_delta:.4f}")
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
    if grad_norm <= 0:
        raise RuntimeError("GRPO produced zero trainable gradient")
    optimizer.step()
    global_step = optimizer_step(optimizer.state_dict(), parent_step + 1)
    with torch.no_grad():
        base = projection.base
        merged = projection.merged_weight()
        changed = torch.count_nonzero(merged != parent_weight).item()
        delta_max = (merged.float() - parent_weight.float()).abs().max().item()
        if changed == 0:
            raise RuntimeError("optimizer did not change any exported BF16 weights")
        base.weight.copy_(merged)
        attention.v_proj = base

    report = {
        "optimizer_steps": 1,
        "model_adapter": json.loads((args.rollouts[0] / "plan.json").read_text()).get(
            "model_adapter", "qwen3-thinking"
        ),
        "global_step": global_step,
        "optimizer_step_before": parent_step,
        "optimizer_step_after": global_step,
        "base_sha256": args.base_sha256,
        "policy_sha256": args.policy_sha256,
        "learning_rate": args.learning_rate,
        "clip": args.clip,
        "kl_coefficient": 0,
        "lora_rank": args.rank,
        "lora_alpha": args.rank * 2,
        "gradient_norm": grad_norm,
        "loss": math.fsum(losses),
        "changed_exported_weights": changed,
        "max_weight_delta": delta_max,
        "mean_abs_old_logprob_error": mean_delta,
        "max_abs_old_logprob_error": max_delta,
        "response_tokens": token_count,
        "eligible_episodes": len(advantages),
        "device_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "groups": [
            {"case": case, "sample": sample, "advantage": advantage, "reward": episodes[case, sample][1]}
            for (case, sample), advantage in sorted(advantages.items())
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".grpo-export-", dir=args.output.parent) as temp:
        output = Path(temp) / "checkpoint"
        model.save_pretrained(output, max_shard_size="15GB")
        processor.save_pretrained(output)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "down": projection.down.detach().cpu(),
                "up": projection.up.detach().cpu(),
                "step": global_step,
            },
            Path(temp) / "training_state.pt",
        )
        report["export_sha256"] = file_hash(output / "model.safetensors")
        report["training_state_sha256"] = file_hash(Path(temp) / "training_state.pt")
        (output / "grpo_update.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (Path(temp) / "training_state.pt").rename(output / "training_state.pt")
        output.rename(args.output)
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, help="Original unmerged model when resuming a published step")
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-valid", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--max-mean-logprob-error", type=float, default=0.15)
    parser.add_argument("--preflight", action="store_true", help="Check prompt alignment without loading weights")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    if args.minimum_valid < 2 or args.rank < 1 or not 0 < args.clip < 1 or args.learning_rate <= 0:
        parser.error("invalid GRPO hyperparameters")
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if args.preflight:
        for context, turn in read_turns(args.rollouts[0]):
            prepare_prompt(processor, context, args.rollouts[0], turn["prompt_ids"])
            print(json.dumps({"turn": turn["turn"], "aligned_prompt_tokens": len(turn["prompt_ids"])}))
        return
    args.policy_sha256 = file_hash(args.model / "model.safetensors")
    args.base_sha256 = file_hash(args.base_model / "model.safetensors") if args.base_model else args.policy_sha256
    episodes = load_episodes(args.rollouts, args.policy_sha256)
    advantages = group_advantages(
        [(case, sample, value[1]) for (case, sample), value in episodes.items()], args.minimum_valid
    )
    if not advantages:
        raise RuntimeError("no valid same-initial-state group has mixed binary rewards")
    train(args, episodes, advantages, processor)


if __name__ == "__main__":
    main()
