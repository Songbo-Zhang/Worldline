"""Collect canonical-action LIBERO rollouts with exact vLLM sampling records."""

import argparse
import base64
import json
import multiprocessing
import signal
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from worldline.adapters.rua.model import RUAObservation, get_rua_agent_adapter
from worldline.adapters.rua.libero_session import LiberoScene, case_hash
from worldline.errors import InvalidAction
from worldline.run import write_json

sampled_tokens = get_rua_agent_adapter("qwen3-thinking").sampled_tokens


def public_messages(messages, directory):
    """Load exact PNG bytes only at the inference boundary."""
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,"
                        + base64.b64encode((directory / item["path"]).read_bytes()).decode("ascii")
                    },
                }
                if item["type"] == "image"
                else item
                for item in content
            ]
        yield {**message, "content": content}


def chat(endpoint, model, messages, directory, seed, budget, adapter, training):
    payload = {
        "model": model,
        "messages": list(public_messages(messages, directory)),
        **adapter.request_options(seed=seed, budget=budget, training=training),
    }
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=1800) as response:
        return json.load(response)


def validate_split(manifest):
    if set(manifest) != {"train", "evaluation"} or not all(manifest.values()):
        raise ValueError("split must declare nonempty train and evaluation cases")
    train, evaluation = ({tuple(case) for case in manifest[name]} for name in ("train", "evaluation"))
    if train & evaluation or len(train) != len(manifest["train"]) or len(evaluation) != len(manifest["evaluation"]):
        raise ValueError("duplicate or overlapping LIBERO cases")
    hashes = {case: case_hash(case) for case in sorted(train | evaluation)}
    if {hashes[case] for case in train} & {hashes[case] for case in evaluation}:
        raise ValueError("training and evaluation initial state hashes overlap")
    return hashes


def episode_path(root, case, sample):
    suite, task, initial = case
    return root / suite / f"task-{task:03d}-init-{initial:03d}" / f"sample-{sample}"


def recover_episode(args, case, state_hash, sample):
    path = episode_path(args.output, case, sample)
    for attempt in range(args.infra_retries + 1):
        if path.exists():
            saved = path / "result.json"
            if saved.exists():
                row = json.loads(saved.read_text())
                if (
                    tuple(row["case"]) != tuple(case)
                    or row["sample"] != sample
                    or row["init_sha256"] != state_hash
                    or row["policy_sha256"] != args.policy_sha256
                    or row["split"] != args.split
                    or row["seed"] != args.seed + sample
                ):
                    raise ValueError(f"existing episode has incompatible lineage: {path}")
                if row["valid"]:
                    return row
                prior = len(list(path.parent.glob(f"{path.name}.attempt-*")))
                forced = getattr(args, "retry_unscorable", False) and attempt == 0
                if prior >= args.infra_retries and not forced:
                    return row
            path.rename(path.with_name(f"{path.name}.attempt-{time.time_ns()}"))
        row = episode(args, case, state_hash, sample)
        if row["valid"] or attempt == args.infra_retries:
            return row
    raise AssertionError("unreachable")


def episode(args, case, state_hash, sample):
    directory = episode_path(args.output, case, sample)
    directory.mkdir(parents=True, exist_ok=False)
    seed = args.seed + sample
    row = {
        "case": case,
        "init_sha256": state_hash,
        "sample": sample,
        "seed": seed,
        "model": args.model,
        "policy_sha256": args.policy_sha256,
        "split": args.split,
        "valid": False,
        "reward": None,
    }
    scene, messages = None, []
    turns = 0
    generated = previous_prompt = 0
    started = time.monotonic()
    training = args.split == "train"
    adapter = get_rua_agent_adapter(args.model_adapter)
    if training and not adapter.supports_logprobs:
        raise ValueError(f"model adapter {adapter.name} cannot provide training log probabilities")
    row["model_adapter"] = adapter.name
    row["model_adapter_version"] = adapter.version
    row["action_contract"] = "worldline.rua.pose-action/1"
    row["execution"] = {
        "turns": args.turns,
        "turn_tokens": args.turn_tokens,
        "episode_tokens": args.episode_tokens,
        "context": args.context,
        "episode_timeout": args.episode_timeout,
    }

    def deadline(_signal, _frame):
        raise TimeoutError("LIBERO episode wall-clock budget exhausted")

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.episode_timeout)
    try:
        scene = LiberoScene(case)
        observation = RUAObservation.from_mapping(scene.observation())
        messages.append(adapter.system_message(scene.instruction, adapter.action_schema, scene.system_environment))
        write_json(directory / "system.json", messages[0])
        row["termination"] = "turn_budget"
        with (directory / "turns.jsonl").open("w", buffering=1) as journal:
            for turn in range(args.turns):
                budget = min(
                    args.turn_tokens,
                    args.episode_tokens - generated,
                    args.context - previous_prompt - adapter.context_reserve,
                )
                if budget < 1:
                    row["termination"] = "token_budget"
                    break
                image_paths = []
                for frame in observation.images:
                    filename = f"turn-{turn:03d}-{frame.name}.png"
                    (directory / filename).write_bytes(base64.b64decode(frame.data))
                    image_paths.append(filename)
                request_observation = adapter.observation_message(observation)
                image_index = 0
                archived_content = []
                for part in request_observation["content"]:
                    if part["type"] == "image_url":
                        archived_content.append({"type": "image", "path": image_paths[image_index]})
                        image_index += 1
                    else:
                        archived_content.append(part)
                if image_index != len(image_paths):
                    raise ValueError("model adapter changed the number of canonical camera frames")
                archived_observation = {**request_observation, "content": archived_content}
                messages.append(archived_observation)
                response = chat(args.endpoint, args.model, messages, directory, seed, budget, adapter, training)
                turns += 1
                choice = response["choices"][0]
                usage = response["usage"]
                generated += usage["completion_tokens"]
                previous_prompt = usage["prompt_tokens"] + usage["completion_tokens"]
                assistant = adapter.assistant_message(choice["message"])
                record = {
                    "turn": turn,
                    "request_message_count": len(messages),
                    "observation": messages[-1],
                    "assistant": assistant,
                    "usage": usage,
                    "max_tokens": budget,
                    "finish_reason": choice["finish_reason"],
                }
                if training:
                    prompt_ids, response_ids, logprobs = adapter.sampled_tokens(response)
                    record.update(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        old_logprobs=logprobs,
                        response_mask=[1] * len(response_ids),
                    )
                try:
                    action = adapter.parse_action(
                        assistant["content"],
                        finish_reason=choice["finish_reason"],
                        observation=observation,
                        action_schema=adapter.action_schema,
                    )
                except InvalidAction as error:
                    reason = "truncated" if choice["finish_reason"] == "length" else "invalid_action"
                    record[reason] = str(error)
                    journal.write(json.dumps(record, allow_nan=False) + "\n")
                    row["termination"] = reason
                    break
                messages.append(record["assistant"])
                previous_steps = scene.control_steps
                observation = RUAObservation.from_mapping(scene.step(action))
                record.update(
                    action=action,
                    native_steps_total=scene.control_steps,
                    motion_outcome=observation.feedback.get("reason") if observation.feedback else None,
                    feedback={
                        "state": observation.state,
                        "executed": scene.control_steps - previous_steps,
                        "done": observation.done,
                    },
                )
                journal.write(json.dumps(record, allow_nan=False) + "\n")
                if observation.done:
                    row["termination"] = (
                        observation.feedback.get("reason") if observation.feedback else "control_budget"
                    )
                    break
        row.update(
            valid=True, reward=int(scene.verify()), verifier="LIBERO check_success", turns=turns, tokens=generated
        )
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}", termination="infra_error")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        if scene is not None:
            try:
                scene.close()
            except Exception as error:
                row.update(
                    valid=False, reward=None, error=f"{type(error).__name__}: {error}", termination="infra_error"
                )
    row.update(
        native_steps=scene.control_steps if scene else 0,
        duration_sec=time.monotonic() - started,
        tokens=generated,
        turns=turns,
    )
    write_json(directory / "result.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-adapter", default="qwen3-thinking")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "evaluation"], required=True)
    parser.add_argument("--cases", type=Path, help="JSON array selecting cases from the declared split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--turns", type=int, default=40)
    parser.add_argument("--turn-tokens", type=int, default=64000)
    parser.add_argument("--episode-tokens", type=int, default=256000)
    parser.add_argument("--context", type=int, default=260096)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--episode-timeout", type=int, default=14400)
    parser.add_argument("--infra-retries", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-unscorable", action="store_true", help="Allow one fresh attempt for exhausted cases")
    args = parser.parse_args()
    if (
        min(
            args.samples,
            args.workers,
            args.turns,
            args.turn_tokens,
            args.episode_tokens,
            args.context,
            args.episode_timeout,
        )
        < 1
        or args.infra_retries < 0
    ):
        parser.error("worker, sample and budget values must be positive")
    manifest = json.loads(args.split_manifest.read_text())
    hashes = validate_split(manifest)
    available = {tuple(case) for case in manifest[args.split]}
    selected = [tuple(case) for case in json.loads(args.cases.read_text())] if args.cases else sorted(available)
    if not selected or set(selected) - available or len(set(selected)) != len(selected):
        parser.error("selected cases must be unique and belong to the requested split")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    plan = {
        **{k: v for k, v in vars(args).items() if k not in {"resume", "retry_unscorable"}},
        "output": args.output.name,
        "endpoint": None,
        "split_manifest": manifest,
        "cases": selected,
        "init_hashes": [[case, value] for case, value in hashes.items()],
    }
    plan_path = args.output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
        parser.error("rollout plan changed on resume")
    write_json(plan_path, plan)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(recover_episode, args, case, hashes[case], sample)
            for case in selected
            for sample in range(args.samples)
        ]
        rows = []
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_json(args.output / "summary.json", rows)
    if any(not row["valid"] for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
