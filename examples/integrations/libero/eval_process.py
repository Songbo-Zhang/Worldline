"""Process and policy-serving helpers for LIBERO evaluation recipes."""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from worldline.run import write_json


def backend_env(overrides):
    env = {**os.environ, **overrides}
    # The external LIBERO interpreter can import dependency-free Worldline storage
    # from the checkout without installing Worldline or changing its project Python.
    checkout = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (checkout, env.get("PYTHONPATH"))))
    return env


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
