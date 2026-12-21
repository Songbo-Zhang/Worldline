"""Run synchronous LIBERO GRPO with a durable checkpoint at every update."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from worldline.run import write_json

if __package__:
    from .grpo_update import file_hash, group_advantages, load_episodes
else:
    from grpo_update import file_hash, group_advantages, load_episodes


def backend_env(overrides):
    env = {**os.environ, **overrides}
    # The external LIBERO interpreter can import dependency-free Worldline storage
    # from the checkout without installing Worldline or changing its project Python.
    checkout = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (checkout, env.get("PYTHONPATH"))))
    return env


def published_step(path, step, parent):
    report = json.loads((path / "grpo_update.json").read_text())
    if report["global_step"] != step or report["policy_sha256"] != parent:
        raise ValueError(f"checkpoint lineage mismatch at step {step}")
    if not (path / "training_state.pt").is_file():
        raise ValueError(f"checkpoint has no optimizer state at step {step}")
    return report["export_sha256"]


@contextlib.contextmanager
def child(command, logfile, env):
    with logfile.open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "worldline.runtime.command_guard"],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            proc.stdin.write(json.dumps(command).encode() + b"\n")
            proc.stdin.flush()
            yield proc
        finally:
            proc.stdin.close()
            proc.wait(timeout=15)


def run_child(command, logfile, env, *, timeout=None, cancelled=None, progress=None):
    with child(command, logfile, env) as proc:
        started = time.monotonic()
        deadline = started + timeout if timeout is not None else float("inf")
        last_progress = started
        while True:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("child cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"child exceeded wall deadline: {logfile.name}")
            try:
                code = proc.wait(timeout=min(remaining, 2))
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if progress is not None and now - last_progress >= 10:
                    progress(now - started)
                    last_progress = now
            else:
                if progress is not None:
                    progress(time.monotonic() - started)
                return code


@contextlib.contextmanager
def serving(cfg, policy, logfile, context, gpu, *, cancelled=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    command = [
        cfg["vllm"],
        "serve",
        str(policy),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "policy",
        "--max-model-len",
        str(context),
        "--max-num-seqs",
        str(cfg["workers"]),
        "--gpu-memory-utilization",
        str(cfg.get("gpu_memory_utilization", 0.82)),
        "--limit-mm-per-prompt",
        json.dumps({"image": cfg["turns"] * 2, "video": 0}),
        "--enforce-eager",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":true}',
        "--generation-config",
        "vllm",
    ]
    env = {**os.environ, **cfg.get("serve_env", {}), "CUDA_VISIBLE_DEVICES": str(gpu)}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with child(command, logfile, env) as proc:
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("sampler startup cancelled")
            if proc.poll() is not None:
                raise RuntimeError(f"sampler server exited with status {proc.returncode}")
            try:
                with opener.open(endpoint + "/v1/models", timeout=3) as reply:
                    model = json.load(reply)["data"][0]
                if model["id"] != "policy" or Path(model["root"]).resolve() != policy:
                    raise RuntimeError("sampler loaded the wrong checkpoint")
                write_json(
                    logfile.with_suffix(".loaded.json"),
                    {
                        "served_model": model["id"],
                        "checkpoint": str(policy),
                        "ready": True,
                    },
                )
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(3)
        else:
            raise TimeoutError("sampler server failed readiness check")
        yield endpoint


def rollout_stats(episodes):
    groups = {}
    for (case, _), (directory, reward) in episodes.items():
        row = json.loads((directory / "result.json").read_text())
        group = groups.setdefault(case, {"rewards": [], "termination": Counter(), "tokens": 0})
        group["rewards"].append(reward)
        group["termination"][row["termination"]] += 1
        group["tokens"] += row.get("tokens", 0)
    return [{"case": case, **group} for case, group in sorted(groups.items())]


def collect_wave(cfg, step, wave, cases, policy, sha, directory, endpoint, *, cancelled=None):
    output = directory / f"wave-{wave:03d}"
    if (output / "summary.json").exists():
        return output
    selection = directory / f"cases-{wave:03d}.json"
    write_json(selection, cases)
    xdg = directory / "xdg"
    xdg.mkdir(mode=0o700, exist_ok=True)
    sim_env = backend_env({**cfg["sim_env"], "XDG_RUNTIME_DIR": str(xdg)})
    command = [
        cfg["sim_python"],
        str(Path(__file__).with_name("grpo_rollout.py")),
        "--model-adapter",
        cfg.get("model_adapter", "qwen3-thinking"),
        "--endpoint",
        endpoint,
        "--model",
        "policy",
        "--policy-sha256",
        sha,
        "--split-manifest",
        str(directory.parent.parent / "split.json"),
        "--split",
        "train",
        "--cases",
        str(selection),
        "--output",
        str(output),
        "--samples",
        str(cfg["samples"]),
        "--workers",
        str(cfg["workers"]),
        "--turns",
        str(cfg["turns"]),
        "--turn-tokens",
        str(cfg["turn_tokens"]),
        "--episode-tokens",
        str(cfg["episode_tokens"]),
        "--context",
        str(cfg["context"]),
        "--seed",
        str(cfg["seed"] + step * 10000 + wave * 100),
        "--episode-timeout",
        str(cfg.get("episode_timeout", 14400)),
        "--infra-retries",
        str(cfg.get("infra_retries", 1)),
        "--resume",
    ]
    code = run_child(
        command,
        directory / f"rollout-{wave:03d}.log",
        sim_env,
        timeout=cfg.get("wave_timeout", 43200),
        cancelled=cancelled,
    )
    if code not in (0, 2) or not (output / "summary.json").exists():
        raise RuntimeError(f"rollout wave {wave} exited with status {code}")
    return output


def collect(cfg, step, policy, sha, directory, manifest, status):
    gpus = cfg.get("rollout_gpus") or [cfg["rollout_gpu"]]
    wave_n = cfg["cases_per_wave"]
    waves = [manifest["train"][idx : idx + wave_n] for idx in range(0, len(manifest["train"]), wave_n)]

    def assess(count):
        ready = [directory / f"wave-{wave:03d}" for wave in range(count)]
        data = load_episodes(ready, sha)
        if len(data) != sum(len(w) for w in waves[:count]) * cfg["samples"]:
            raise RuntimeError("completed rollout waves have missing results")
        write_json(directory / "sampling.json", rollout_stats(data))
        advantages = group_advantages([(c, s, v[1]) for (c, s), v in data.items()], cfg["minimum_valid"])
        return ready if len({case for case, _ in advantages}) >= cfg.get("minimum_mixed_groups", 1) else None

    prefix = 0
    for wave in range(len(waves)):
        if not (directory / f"wave-{wave:03d}" / "summary.json").is_file():
            break
        prefix = wave + 1
        if ready := assess(prefix):
            return ready

    with contextlib.ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(gpus)))
        servers = {}
        cancelled = threading.Event()
        stack.callback(cancelled.set)

        def start(gpu):
            # Each worker owns its context; only the coordinator enters/exits the shared stack.
            server = serving(
                cfg, policy, directory / f"serving-gpu-{gpu}.log", cfg["context"], gpu, cancelled=cancelled
            )
            return server, server.__enter__()

        for first in range(prefix, len(waves), len(gpus)):
            end = min(first + len(gpus), len(waves))
            pending = [
                (wave, gpu)
                for wave, gpu in zip(range(first, end), gpus)
                if not (directory / f"wave-{wave:03d}" / "summary.json").is_file()
            ]
            status("rollout", waves=[{"wave": w, "cases": waves[w], "gpu": g} for w, g in pending], policy_sha256=sha)
            starting = {gpu: pool.submit(start, gpu) for _, gpu in pending if gpu not in servers}
            errors = []
            for gpu, future in starting.items():
                try:
                    server, endpoint = future.result()
                except Exception as error:
                    errors.append(error)
                else:
                    stack.callback(server.__exit__, None, None, None)
                    servers[gpu] = endpoint
            if errors:
                raise errors[0]
            jobs = [
                pool.submit(
                    collect_wave,
                    cfg,
                    step,
                    wave,
                    waves[wave],
                    policy,
                    sha,
                    directory,
                    servers[gpu],
                    cancelled=cancelled,
                )
                for wave, gpu in pending
            ]
            for job in jobs:
                job.result()
            if ready := assess(end):
                return ready
    raise RuntimeError(f"step {step} exhausted the declared train cases without enough mixed-reward groups")


def run(cfg, config_digest, root, stop_after):
    base = Path(cfg["base_model"]).resolve()
    initial = cfg["base_sha256"]
    if file_hash(base / "model.safetensors") != initial:
        raise ValueError("base checkpoint digest mismatch")
    manifest = cfg["split_manifest"]
    split_path = root / "split.json"
    if split_path.exists() and json.loads(split_path.read_text()) != manifest:
        raise ValueError("training split changed on resume")
    write_json(split_path, manifest)
    plan = root / "recipe.sha256"
    if plan.exists() and plan.read_text().strip() != config_digest:
        raise ValueError("recipe changed on resume")
    plan.write_text(config_digest + "\n")
    policy, sha, completed = base, initial, 0
    target = cfg["steps"]
    for step in range(1, target + 1):
        destination = root / f"step-{step:06d}"
        if not destination.exists():
            if any(path.name > destination.name for path in root.glob("step-[0-9]*") if path.is_dir()):
                raise ValueError("published checkpoints are not contiguous")
            break
        sha = published_step(destination, step, sha)
        policy, completed = destination, step
    if completed and file_hash(policy / "model.safetensors") != sha:
        raise ValueError("last published policy digest mismatch")
    following = completed + 1
    with (root / "events.jsonl").open("a", buffering=1) as journal:

        def status(phase, **extra):
            row = {
                "time": time.time(),
                "pid": os.getpid(),
                "phase": phase,
                "completed": completed,
                "target": target,
                "next_step": following,
                **extra,
            }
            write_json(root / "status.json", row)
            journal.write(json.dumps(row) + "\n")
            os.fsync(journal.fileno())

        status("resumed" if completed else "started", policy_sha256=sha)
        try:
            for step in range(following, target + 1):
                directory = root / "work" / f"step-{step:06d}"
                directory.mkdir(parents=True, exist_ok=True)
                following = step
                step_started = time.monotonic()
                rollouts = collect(cfg, step, policy, sha, directory, manifest, status)
                sampling_seconds = time.monotonic() - step_started
                destination = root / f"step-{step:06d}"
                write_json(
                    directory / "training-batch.json",
                    {
                        "step": step,
                        "policy_sha256": sha,
                        "waves": [path.name for path in rollouts],
                        "wave_summaries": {path.name: file_hash(path / "summary.json") for path in rollouts},
                        "collection_wall_seconds": sampling_seconds,
                    },
                )
                status("learner", policy_sha256=sha)
                learner_started = time.monotonic()
                command = [
                    cfg["learner_python"],
                    str(Path(__file__).with_name("grpo_update.py")),
                    "--model",
                    str(policy),
                    "--rollouts",
                    *map(str, rollouts),
                    "--output",
                    str(destination),
                    "--minimum-valid",
                    str(cfg["minimum_valid"]),
                    "--rank",
                    str(cfg["rank"]),
                    "--learning-rate",
                    str(cfg["learning_rate"]),
                    "--clip",
                    str(cfg["clip"]),
                ]
                if completed:
                    command.extend(["--base-model", str(base)])
                env = backend_env({**cfg["learner_env"], "CUDA_VISIBLE_DEVICES": str(cfg["learner_gpu"])})
                code = run_child(command, directory / "learner.log", env, timeout=cfg.get("learner_timeout", 14400))
                if code:
                    raise RuntimeError(f"learner exited with status {code}")
                sha = published_step(destination, step, sha)
                policy, completed, following = destination, step, step + 1
                status(
                    "published",
                    policy_sha256=sha,
                    collection_wall_seconds=sampling_seconds,
                    learner_wall_seconds=time.monotonic() - learner_started,
                )
                if step == stop_after:
                    status("checkpoint_exit", policy_sha256=sha)
                    return
            status("completed", policy_sha256=sha)
        except BaseException as error:
            status("failed", error=str(error), policy_sha256=sha)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop-after", type=int, help="Exit after publishing this global step")
    parser.add_argument(
        "--rollout-gpus", nargs="+", type=int, help="Local GPU indices for independent sampler replicas"
    )
    args = parser.parse_args()
    if args.rollout_gpus and (min(args.rollout_gpus) < 0 or len(set(args.rollout_gpus)) != len(args.rollout_gpus)):
        parser.error("--rollout-gpus requires unique nonnegative device indices")
    source = args.recipe.read_bytes()
    cfg = json.loads(source)
    if args.rollout_gpus:
        cfg["rollout_gpus"] = args.rollout_gpus
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def interrupt(signum, _frame):
            raise InterruptedError(f"runner received signal {signum}")

        signal.signal(signal.SIGTERM, interrupt)
        run(cfg, hashlib.sha256(source).hexdigest(), root, args.stop_after)


if __name__ == "__main__":
    main()
