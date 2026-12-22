"""Launch the pinned verl PPO/GRPO trainer for Worldline LIBERO."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from omegaconf import OmegaConf
from pyarrow import parquet

from worldline.run import write_json
from worldline.storage import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    if config.suffix not in {".yaml", ".yml"} or not config.is_file():
        parser.error("config must be an existing YAML file")
    document = OmegaConf.to_container(OmegaConf.load(config), resolve=False)
    rollout = document["actor_rollout_ref"]["rollout"]
    agent = rollout.setdefault("agent", {})
    agent_path = Path(__file__).with_name("verl-agent-loop.yaml").resolve()
    agent.update(default_agent_loop="worldline_libero", agent_loop_config_path=str(agent_path))
    if document["algorithm"]["adv_estimator"] != "grpo" or rollout["n"] < 2:
        parser.error("this recipe requires GRPO and at least two rollouts per prompt")
    if version("verl") != "0.10.0":
        parser.error("this integration requires verl 0.10.0")
    verl_module = importlib.util.find_spec("verl")
    if verl_module is None or verl_module.origin is None:
        parser.error("install the pinned verl environment first")
    package_config = Path(verl_module.origin).resolve().parent / "trainer/config"

    def overrides_for(value, prefix=""):
        arguments = []
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(child, dict):
                arguments.extend(overrides_for(child, name))
            else:
                arguments.append(f"++{name}={json.dumps(child, ensure_ascii=False)}")
        return arguments

    for section, key in (
        (document["data"], "train_files"),
        (document["data"], "val_files"),
        (document["trainer"], "default_local_dir"),
        (document["actor_rollout_ref"]["model"], "path"),
    ):
        section[key] = str((config.parent / Path(section[key]).expanduser()).resolve())
    command = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        "--config-path",
        str(package_config),
        "--config-name",
        "ppo_trainer",
    ]
    command.extend(overrides_for(document))
    output = Path(document["trainer"]["default_local_dir"])
    command.append(f"hydra.run.dir={json.dumps(str(output / 'hydra' / str(time.time_ns())))}")
    if args.dry_run:
        print(json.dumps(command, ensure_ascii=False, indent=2))
        return
    manifest_path = output / "worldline-verl-job.json"
    effective = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    config_hash = hashlib.sha256(effective).hexdigest()
    train_data = Path(document["data"]["train_files"]).expanduser().resolve()
    train_hash = file_sha256(train_data)
    dataset_metadata = parquet.read_schema(train_data).metadata or {}
    try:
        split_hash = dataset_metadata[b"worldline_split_sha256"].decode()
        inventory_hash = dataset_metadata[b"worldline_inventory_sha256"].decode()
    except KeyError:
        parser.error("generate the Worldline training Parquet with the verl_data command")
    model_path = Path(document["actor_rollout_ref"]["model"]["path"]).expanduser().resolve()
    model_weights = sorted(model_path.glob("*.safetensors"))
    if not model_weights:
        parser.error("model path must be a local HF checkpoint containing safetensors")
    adapter_name = os.environ.get("WORLDLINE_RUA_MODEL_ADAPTER", "qwen3-thinking")
    os.environ["WORLDLINE_RUA_MODEL_ADAPTER"] = adapter_name
    identity = {
        "schema_version": "worldline.verl_job/1",
        "world_size": document["trainer"]["n_gpus_per_node"] * document["trainer"].get("nnodes", 1),
        "verl_version": version("verl"),
        "config_sha256": config_hash,
        "train_data_sha256": train_hash,
        "split_sha256": split_hash,
        "inventory_sha256": inventory_hash,
        "model_path": str(model_path),
        "model_files": {
            path.name: file_sha256(path)
            for path in model_path.iterdir()
            if path.is_file() and path.suffix in {".safetensors", ".json", ".jinja"}
        },
        "model_revision": document["actor_rollout_ref"]["model"].get("revision"),
        "dataset": str(train_data),
        "model_adapter": adapter_name,
        "agent_loop_config_sha256": file_sha256(Path(agent["agent_loop_config_path"])),
        "rollout_environment": {
            name: os.environ.get(name)
            for name in (
                "WORLDLINE_EPISODE_ENDPOINT",
                "WORLDLINE_EPISODE_TURN_LIMIT",
                "WORLDLINE_TURN_TOKENS",
                "WORLDLINE_INFRA_RETRIES",
            )
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "worldline-verl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args.resume, manifest_path, identity, command)


def _checkpoint(output, world_size):
    tracker = output / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return None
    step = tracker.read_text().strip()
    if not step.isdecimal() or int(step) < 1:
        raise ValueError("invalid verl checkpoint step")
    checkpoint = output / f"global_step_{step}"
    files = [checkpoint / "data.pt"]
    files.extend(
        checkpoint / "actor" / f"{component}_world_size_{world_size}_rank_{rank}.pt"
        for component in ("model", "optim", "extra_state")
        for rank in range(world_size)
    )
    if any(not entry.is_file() or entry.stat().st_size == 0 for entry in files):
        raise ValueError(f"incomplete verl checkpoint {checkpoint}")
    files.extend(path for path in (checkpoint / "actor/huggingface").glob("*") if path.is_file())
    return {"step": int(step), "files": {str(path.relative_to(output)): file_sha256(path) for path in files}}


def _run(resume, manifest_path, identity, command):
    output = manifest_path.parent
    world_size = identity["world_size"]
    checkpoint = _checkpoint(output, world_size)
    if resume:
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError("resume requires the original verl configuration, model, and dataset")
        if checkpoint is None:
            raise ValueError("no complete verl checkpoint to resume")
        saved = manifest.get("checkpoint")
        if saved and (
            checkpoint["step"] < saved["step"] or (checkpoint["step"] == saved["step"] and saved != checkpoint)
        ):
            raise ValueError("verl checkpoint was modified or rolled back since the previous attempt")
        command.extend(
            [
                "++trainer.resume_mode=resume_path",
                f"++trainer.resume_from_path={json.dumps(str(output / f'global_step_{checkpoint["step"]}'))}",
            ]
        )
    else:
        if manifest_path.exists() or checkpoint is not None:
            raise ValueError("choose a fresh output directory for a new job")
        manifest = {**identity, "attempts": []}
        command.append("++trainer.resume_mode=disable")
    attempt = {
        "started_at_ns": time.time_ns(),
        "command": command,
        "from_step": checkpoint["step"] if checkpoint else 0,
    }
    manifest["attempts"].append(attempt)
    manifest["status"] = "running"
    write_json(manifest_path, manifest)
    code = 1
    try:
        process = subprocess.Popen(command, start_new_session=True)
        try:
            code = process.wait()
        except KeyboardInterrupt:
            code = 130
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        published = _checkpoint(output, world_size)
        if published is not None:
            manifest["checkpoint"] = published
        if code == 0 and (published is None or published["step"] <= attempt["from_step"]):
            raise RuntimeError("verl exited without publishing a new checkpoint")
    except Exception:
        code = 1
        raise
    finally:
        attempt.update(finished_at_ns=time.time_ns(), exit_code=code)
        manifest["status"] = "completed" if code == 0 else "interrupted" if code == 130 else "failed"
        write_json(manifest_path, manifest)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
