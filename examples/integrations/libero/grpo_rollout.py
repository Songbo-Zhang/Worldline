"""Collect checkpoint-protocol LIBERO rollouts with exact vLLM sampling records."""

import argparse
import base64
import hashlib
import json
import math
import multiprocessing
import os
import signal
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from worldline.run import write_json


def sampled_tokens(reply):
    choice = reply["choices"][0]
    prompt_ids = reply["prompt_token_ids"]
    response_ids = choice["token_ids"]
    entries = choice["logprobs"]["content"]
    if (
        not prompt_ids
        or not response_ids
        or len(entries) != len(response_ids)
        or any(entry["token"] != f"token_id:{token}" for entry, token in zip(entries, response_ids))
    ):
        raise ValueError("sampled token IDs and logprobs are not aligned")
    logprobs = [entry["logprob"] for entry in entries]
    if not all(math.isfinite(value) and -9999 < value <= 0 for value in logprobs):
        raise ValueError("invalid sampling logprob")
    return prompt_ids, response_ids, logprobs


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


def chat(endpoint, model, messages, directory, seed, budget, training):
    payload = {
        "model": model,
        "messages": list(public_messages(messages, directory)),
        "temperature": 1.0,
        "top_p": 1.0 if training else 0.95,
        "seed": seed,
        "max_tokens": budget,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if training:
        payload.update(
            logprobs=True,
            top_logprobs=0,
            return_token_ids=True,
            return_tokens_as_token_ids=True,
            include_reasoning=True,
            top_k=0,
            min_p=0.0,
            repetition_penalty=1.0,
        )
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=1800) as response:
        return json.load(response)


def case_hash(case):
    import numpy as np

    suite, task, initial = case
    states = task_states(suite, task)
    if not 0 <= initial < len(states):
        raise ValueError(f"LIBERO initial state index is out of range: {case}")
    state = states[initial]
    return hashlib.sha256(np.asarray(state).tobytes()).hexdigest()


@lru_cache(maxsize=16)
def task_states(suite, task):
    from libero.libero import benchmark

    definition = benchmark.get_benchmark_dict()[suite]()
    if not 0 <= task < definition.n_tasks:
        raise ValueError(f"LIBERO task index is out of range: {(suite, task)}")
    return definition.get_task_init_states(task)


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
    from turborua.agent_loop.protocol import InvalidAction, JsonBlockProtocol
    from turborua.envs.libero import env as upstream

    class PersistentLibero(upstream.LiberoEnv):
        """Require the matching kept scene before upstream can take its replay path."""

        scene_id = None
        verdict = None

        def _bind_rendering(self):
            from libero.libero.envs import OffScreenRenderEnv

            return OffScreenRenderEnv

        def _open_scene(self, *options, **kwargs):
            if self.scene_id is not None:
                raise RuntimeError("episode attempted to open a second LIBERO scene")
            observation = super()._open_scene(*options, **kwargs)
            self.scene_id = id(self.scene)
            return observation

        def _take_kept(self, history):
            saved = super()._take_kept(history)
            if self.scene_id is not None and (saved is None or id(saved[0]) != self.scene_id):
                if saved is not None:
                    saved[0].close()
                raise RuntimeError("the original LIBERO scene is unavailable")
            return saved

        def _close_scene(self):
            try:
                if self.scene is not None:
                    self.verdict = bool(self.scene.check_success())
            finally:
                super()._close_scene()

    upstream.Milestones.progress = lambda self: None
    suite, task, initial = case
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
    history, messages = [], []
    turns = 0
    generated = previous_prompt = 0
    started = time.monotonic()
    training = args.split == "train"

    def deadline(_signal, _frame):
        raise TimeoutError("LIBERO episode wall-clock budget exhausted")

    previous_handler = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(args.episode_timeout)
    try:
        env = PersistentLibero(suite=suite, task_id=task, trial_id=initial)
        result = env.rollout(history, None)
        if not upstream.LiberoEnv._kept:
            raise RuntimeError("LIBERO scene retention is required")
        scene = next(iter(upstream.LiberoEnv._kept.values()))[2]
        if scene.check_success():
            raise RuntimeError("initial state already satisfies the task")
        template = (Path(upstream.__file__).parents[1] / "system_prompt.md").read_text()
        prompt = JsonBlockProtocol.system_prompt(template, env.environment_prompt(result), result["instruction"])
        messages.append({"role": "system", "content": prompt})
        write_json(directory / "system.json", messages[0])
        row["termination"] = "turn_budget"
        with (directory / "turns.jsonl").open("w", buffering=1) as journal:
            for turn in range(args.turns):
                budget = min(args.turn_tokens, args.episode_tokens - generated, args.context - previous_prompt - 2048)
                if budget < 1:
                    row["termination"] = "token_budget"
                    break
                reminder = "The current camera frames follow. End your response with one json block containing the next action."
                content = [{"type": "text", "text": JsonBlockProtocol.turn_text(result["state"], reminder)}]
                for name, image in zip(env.CAMERAS, result["images"]):
                    filename = f"turn-{turn:03d}-{name}.png"
                    image.save(directory / filename)
                    content.extend([{"type": "text", "text": f"[{name}]"}, {"type": "image", "path": filename}])
                messages.append({"role": "user", "content": content})
                response = chat(args.endpoint, args.model, messages, directory, seed, budget, training)
                turns += 1
                choice = response["choices"][0]
                usage = response["usage"]
                generated += usage["completion_tokens"]
                previous_prompt = usage["prompt_tokens"] + usage["completion_tokens"]
                message = choice["message"]
                reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
                answer = (message.get("content") or "").rsplit("</think>", 1)[-1]
                record = {
                    "turn": turn,
                    "request_message_count": len(messages),
                    "observation": messages[-1],
                    "assistant": {"role": "assistant", "reasoning_content": reasoning, "content": answer},
                    "usage": usage,
                    "max_tokens": budget,
                    "finish_reason": choice["finish_reason"],
                }
                if training:
                    prompt_ids, response_ids, logprobs = sampled_tokens(response)
                    record.update(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        old_logprobs=logprobs,
                        response_mask=[1] * len(response_ids),
                    )
                blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer)
                try:
                    if not blocks:
                        raise InvalidAction("missing fenced JSON")
                    action = json.loads(blocks[-1])
                    JsonBlockProtocol.check_action(action, env.SCHEMA)
                except (ValueError, OverflowError) as error:
                    record["invalid_action"] = str(error)
                    journal.write(json.dumps(record, allow_nan=False) + "\n")
                    row["termination"] = "invalid_action"
                    break
                messages.append(record["assistant"])
                result = env.rollout(history, action)
                history.extend(result["actions"])
                record.update(action=action, native_steps_total=len(history), motion_outcome=result["outcome"])
                journal.write(json.dumps(record, allow_nan=False) + "\n")
                if result["done"]:
                    row["termination"] = result["outcome"] or "control_budget"
                    break
        if upstream.LiberoEnv._kept:
            _, (_, _, kept_scene, _, _) = upstream.LiberoEnv._kept.popitem()
            try:
                env.verdict = bool(kept_scene.check_success())
            finally:
                kept_scene.close()
        if env.verdict is None:
            raise RuntimeError("LIBERO verifier did not return a verdict")
        row.update(valid=True, reward=int(env.verdict), verifier="LIBERO check_success", turns=turns, tokens=generated)
    except Exception as error:
        row.update(error=f"{type(error).__name__}: {error}", termination="infra_error")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        while upstream.LiberoEnv._kept:
            _, (_, _, scene, _, _) = upstream.LiberoEnv._kept.popitem()
            scene.close()
    row.update(native_steps=len(history), duration_sec=time.monotonic() - started)
    write_json(directory / "result.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    os.environ.update(TURBORUA_PROCESS_REWARD="0", TURBORUA_EFFICIENCY="0", LIBERO_KEPT_SCENES="1")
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
