"""Validated, resumable jobs for external multimodal trainers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

from worldline.datasets import _jsonl, _record_split, validate_datasets
from worldline.run import write_json
from worldline.storage import file_sha256, verify_package


def _absolute(config: dict, base: Path) -> dict:
    result = dict(config)
    for name in ("train_file", "validation_file", "output_dir", "jobs_dir", "working_dir", "input_package"):
        if result.get(name):
            path = Path(result[name])
            result[name] = str((base / path).resolve()) if not path.is_absolute() else str(path.resolve())
    return result


def _input_inventory(config: dict) -> tuple[list[dict], dict]:
    train_file = Path(config["train_file"])
    files = [train_file]
    if config.get("validation_file"):
        files.append(Path(config["validation_file"]))
    package = None
    if config.get("input_package"):
        package_path = Path(config["input_package"])
        package = verify_package(package_path)
        files.extend(package_path / name for name in package["files"])
        files.append(package_path / "manifest.json")
    validation = validate_datasets(
        [train_file, *([Path(config["validation_file"])] if config.get("validation_file") else [])]
    )
    if not validation["valid"]:
        raise ValueError(f"training dataset validation failed: {validation['errors']}")
    if validation["records"][str(train_file)] == 0:
        raise ValueError("training dataset is empty")
    for _, row in _jsonl(train_file):
        if _record_split(row) in {"test", "evaluation", "held_out", "validation"}:
            raise ValueError("training input contains a held-out or validation record")
        if config["backend"] == "transformers-sft" and not row.get("messages"):
            raise ValueError("transformers-sft expects chat messages")
    unique = {str(path.resolve()): file_sha256(path) for path in files}
    return [{"path": name, "sha256": digest} for name, digest in sorted(unique.items())], {
        **validation,
        "package_manifest_sha256": file_sha256(Path(config["input_package"]) / "manifest.json") if package else None,
    }


def _files(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        raise ValueError(f"trainer did not create checkpoint directory: {directory}")
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("checkpoint output cannot contain symbolic links")
        if path.is_file():
            result[str(path.relative_to(directory))] = file_sha256(path)
    if not result:
        raise ValueError("trainer checkpoint directory is empty")
    return result


def _checkpoint_digest(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _format_command(value, config, checkpoint_dir):
    if not isinstance(value, list) or not value or not all(isinstance(part, str) for part in value):
        raise ValueError("trainer commands must be non-empty argv arrays")
    values = {**config, "checkpoint_dir": str(checkpoint_dir)}
    return [part.format_map(values) for part in value]


def _run_reload_check(config, checkpoint_dir, job_dir, manifest):
    command = config.get("reload_command")
    if not command:
        if config.get("require_reload_check", False):
            raise ValueError("trainer configuration requires reload_command")
        manifest["reload_check"] = {"tested": False}
        return
    output_path = job_dir / "reload-check.json"
    output_path.unlink(missing_ok=True)
    argv = _format_command(
        command,
        {**config, "reload_report": str(output_path)},
        checkpoint_dir,
    )
    with (job_dir / "reload-check.log").open("wb") as log:
        completed = subprocess.run(
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=config.get("reload_timeout_sec", 3600),
        )
    record = {"tested": True, "command": argv, "exit_code": completed.returncode}
    if completed.returncode != 0:
        manifest["reload_check"] = record
        raise ValueError(f"checkpoint reload check failed with exit code {completed.returncode}")
    if not output_path.is_file():
        raw = (job_dir / "reload-check.log").read_text(errors="replace").strip()
        try:
            result = json.loads(raw)
        except ValueError as error:
            manifest["reload_check"] = record
            raise ValueError("reload_command must write reload-check.json or print a JSON report") from error
    else:
        result = json.loads(output_path.read_text())
    if not isinstance(result, dict) or result.get("passed") is not True:
        manifest["reload_check"] = {**record, "result": result}
        raise ValueError("checkpoint reload report did not confirm passed=true")
    record.update(result=result, report_sha256=file_sha256(output_path) if output_path.is_file() else None)
    manifest["reload_check"] = record


def _transformers_resume_command(config, job_dir):
    from worldline.run import write_json

    output = Path(config["output_dir"])
    checkpoints = []
    if output.is_dir():
        for directory in output.glob("checkpoint-*"):
            suffix = directory.name.removeprefix("checkpoint-")
            if suffix.isdecimal() and (directory / "trainer_state.json").is_file():
                checkpoints.append((int(suffix), directory))
    resume_from_checkpoint = str(max(checkpoints)[1]) if checkpoints else None
    effective = job_dir / "config.json"
    config = {**config, "resume_from_checkpoint": resume_from_checkpoint}
    write_json(effective, config)
    return [sys.executable, "-m", "worldline.learning.transformers_sft", "--config", str(effective)], config


def train(config_path: Path, *, dry_run: bool = False, resume: Path | None = None) -> tuple[dict[str, Any], Path]:
    config_path = config_path.resolve()
    content = config_path.read_bytes()
    document = tomllib.loads(content.decode())
    if document.get("schema_version") != "worldline.training/0.1":
        raise ValueError("unsupported training schema")
    config = _absolute(dict(document["trainer"]), config_path.parent)
    if config.get("timeout_sec") is not None and (
        type(config["timeout_sec"]) not in {int, float} or not 0 < config["timeout_sec"] <= 7 * 24 * 3600
    ):
        raise ValueError("trainer timeout must be in (0,604800] seconds")
    if config.get("backend") not in {"command", "transformers-sft"}:
        raise ValueError("unknown trainer backend")
    inputs, validation = _input_inventory(config)
    output = Path(config["output_dir"])
    checkpoint_dir = Path(config.get("checkpoint_dir", output)).resolve()
    config_sha256 = hashlib.sha256(content).hexdigest()

    if resume is None:
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise ValueError("checkpoint directory must be empty for a new training job")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"train-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}"
        job_dir = Path(config.get("jobs_dir", output.parent / "training-jobs")) / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        manifest = None
        resume_count = 0
        reload_only = False
    else:
        selected = Path(resume).resolve()
        path = selected / "manifest.json" if selected.is_dir() else selected
        if not path.is_file():
            raise ValueError("resume requires a training job directory or manifest.json path")
        job_dir = path.parent
        manifest = json.loads(path.read_text())
        if manifest.get("config_sha256") != config_sha256 or manifest.get("config") != config:
            raise ValueError("training configuration changed; create a new job instead of resuming")
        if manifest.get("inputs") != inputs:
            raise ValueError("training input package changed; create a new job instead of resuming")
        if manifest.get("status") == "completed":
            checkpoint = manifest.get("checkpoint") or {}
            checkpoint_dir = Path(checkpoint.get("path", ""))
            if _files(checkpoint_dir) != checkpoint.get("files"):
                raise ValueError("completed checkpoint changed")
            return manifest, path
        if manifest.get("status") not in {"failed", "interrupted"}:
            raise ValueError(f"training job cannot resume from status {manifest.get('status')}")
        saved_checkpoint = manifest.get("checkpoint")
        checkpoint_for_resume = Path(saved_checkpoint["path"]) if saved_checkpoint else None
        checkpoint_files = _files(checkpoint_for_resume) if checkpoint_for_resume else None
        if saved_checkpoint and checkpoint_files != saved_checkpoint.get("files"):
            raise ValueError("saved checkpoint changed after the trainer job")
        reload_only = saved_checkpoint is not None
        if not reload_only and config["backend"] == "command" and not config.get("resume_command"):
            raise ValueError("command trainer must declare resume_command before a job can be resumed")
        resume_count = manifest.get("resume_count", 0) + 1

    lock_path = job_dir / "owner.lock"
    with lock_path.open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("training job is already owned by another runner") from error
        effective = job_dir / "config.json"
        write_json(effective, config)
        command_config = {**config, "config_path": str(effective), "train_file": config["train_file"]}
        if reload_only:
            command = []
        elif config["backend"] == "transformers-sft":
            if resume is not None:
                checkpoints = []
                if checkpoint_dir.is_dir():
                    for directory in checkpoint_dir.glob("checkpoint-*"):
                        suffix = directory.name.removeprefix("checkpoint-")
                        if suffix.isdecimal() and (directory / "trainer_state.json").is_file():
                            checkpoints.append((int(suffix), directory))
                if not checkpoints:
                    raise ValueError("no resumable Transformers checkpoint exists in the output directory")
                config["resume_from_checkpoint"] = str(max(checkpoints)[1])
                command_config = {**config, "config_path": str(effective), "train_file": config["train_file"]}
                write_json(effective, config)
            command = [sys.executable, "-m", "worldline.learning.transformers_sft", "--config", str(effective)]
        elif resume is not None and not reload_only:
            command = _format_command(config["resume_command"], command_config, checkpoint_dir)
        elif resume is None:
            command = _format_command(config["command"], command_config, checkpoint_dir)
        else:
            command = []
        path = job_dir / "manifest.json"
        if resume is None:
            manifest = {
                "schema_version": "worldline.training_run/0.2",
                "id": job_dir.name,
                "status": "planned" if dry_run else "running",
                "backend": config["backend"],
                "config_sha256": config_sha256,
                "config": config,
                "inputs": inputs,
                "validation": validation,
                "command": command,
                "resume_count": 0,
                "attempts": [],
                "checkpoint": None,
                "created_at_ns": time.time_ns(),
            }
        else:
            manifest.update(
                status="running",
                command=command,
                resume_count=resume_count,
                resumed_at_ns=time.time_ns(),
            )
        attempt = {"index": resume_count + 1, "started_at_ns": time.time_ns(), "command": command}
        manifest.setdefault("attempts", []).append(attempt)
        write_json(path, manifest)
        if dry_run:
            return manifest, path

        process = None
        try:
            if reload_only:
                checkpoint = manifest["checkpoint"]
                _run_reload_check(config, Path(checkpoint["path"]), job_dir, manifest)
                manifest["status"] = "completed"
                attempt.update(status="completed", checkpoint_sha256=checkpoint["sha256"], reload_only=True)
            else:
                with (job_dir / "trainer.log").open("ab") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        cwd=config.get("working_dir", config_path.parent),
                    )
                    code = process.wait(timeout=config.get("timeout_sec"))
                manifest["exit_code"] = code
                if code:
                    manifest.update(status="failed", error=f"trainer exited with code {code}")
                    attempt.update(status="failed", exit_code=code)
                else:
                    exported_dir = checkpoint_for_resume if reload_only else checkpoint_dir
                    files = _files(exported_dir)
                    checkpoint = {"path": str(exported_dir), "files": files, "sha256": _checkpoint_digest(files)}
                    manifest["checkpoint"] = checkpoint
                    _run_reload_check(config, exported_dir, job_dir, manifest)
                    manifest["status"] = "completed"
                    attempt.update(status="completed", exit_code=0, checkpoint_sha256=checkpoint["sha256"])
        except KeyboardInterrupt:
            manifest.update(status="interrupted", error="KeyboardInterrupt")
            attempt.update(status="interrupted")
            raise
        except Exception as error:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
            if isinstance(error, subprocess.TimeoutExpired):
                manifest["timeout_sec"] = config.get("timeout_sec")
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if process.poll() is None:
                    process.wait(timeout=2)
            manifest["finished_at_ns"] = time.time_ns()
            attempt["finished_at_ns"] = manifest["finished_at_ns"]
            write_json(path, manifest)
        return manifest, path
