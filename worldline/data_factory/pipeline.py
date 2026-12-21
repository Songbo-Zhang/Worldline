"""Atomic task packages, durable collectors and verified dataset publication."""

from __future__ import annotations

import fcntl
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

from worldline.data_factory.generators import task_generators, tree_hashes
from worldline.data_factory.recipe import load_recipe
from worldline.run import write_json
from worldline.storage import file_sha256, staged_directory, verify_package
from worldline.tasks import load_native_task


def _verify_files(root, files):
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != expected:
            raise ValueError(f"factory artifact missing or changed: {name}; restore it before resume")


def _build_tasks(recipe):
    destination = recipe.output_dir / "tasks"
    if (destination / "manifest.json").exists():
        manifest = verify_package(destination)
        if manifest.get("recipe_signature") != recipe.plan["signature"]:
            raise ValueError("task package belongs to a different recipe/source version; use a new output_dir")
        if {name: digest for name, digest in tree_hashes(destination).items() if name != "manifest.json"} != manifest[
            "files"
        ]:
            raise ValueError("task package file inventory changed")
        return manifest
    generators = task_generators()
    with staged_directory(destination) as stage:
        entries = []
        for generator_name, relative, request in recipe.requests:
            request = replace(request, provenance={**request.provenance, "recipe_signature": recipe.plan["signature"]})
            output = stage / relative
            generators[generator_name].build(request, output)
            definition = load_native_task(output)
            task = definition.task
            if (
                task.id != request.task_id
                or task.seed != request.seed
                or task.split != request.split
                or task.metadata["domain"] != recipe.config["domain"]
                or task.metadata.get("split_group") != request.source.split_group
                or task.metadata.get("source", {}).get("id") != request.source.id
                or task.metadata.get("data_factory", {}).get("recipe_signature") != recipe.plan["signature"]
            ):
                raise ValueError("generator did not preserve the requested task/source identity")
            for key in ("id", "kind", "uri", "revision", "split", "split_group"):
                if task.metadata["source"].get(key) != getattr(request.source, key):
                    raise ValueError("generator changed the source provenance")
            if task.metadata.get("initialization") != dict(request.initialization):
                raise ValueError("generator did not preserve the initialization contract")
            for name, value in request.budgets.items():
                if getattr(definition, name) != value:
                    raise ValueError("generator did not preserve effective budgets")
            entries.append(
                {
                    "id": task.id,
                    "path": relative,
                    "version": task.version,
                    "backend": "native",
                    "domain": recipe.config["domain"],
                    "environment": task.environment,
                    "environment_version": task.metadata["environment_version"],
                    "split": task.split,
                    "split_group": request.source.split_group,
                    "seed": task.seed,
                    "source": request.source.id,
                }
            )
        # Detect input edits during construction before publishing the package.
        if load_recipe(recipe.path).plan["signature"] != recipe.plan["signature"]:
            raise ValueError("recipe or source inputs changed during task generation")
        write_json(
            stage / "catalog.json",
            {
                "schema_version": "worldline.catalog/0.1",
                "domain": recipe.config["domain"],
                "root": ".",
                "tasks": entries,
                "count": len(entries),
                "errors": [],
            },
        )
        manifest = {
            "schema_version": "worldline.task_bundle/0.1",
            "recipe_signature": recipe.plan["signature"],
            "status": "static-pass",
            "tasks": entries,
            "counts": recipe.plan["counts"],
            "plan": recipe.plan,
            "files": tree_hashes(stage),
        }
        write_json(stage / "manifest.json", manifest)
    return manifest


def build_tasks(config_path):
    recipe = load_recipe(config_path)
    recipe.output_dir.mkdir(parents=True, exist_ok=True)
    with (recipe.output_dir / ".lock").open("a") as owner:
        _claim(owner)
        return _build_tasks(recipe)


def _claim(owner):
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError("data factory is already owned by another runner") from None


def _collect(recipe, collector, tasks):
    splits = collector.get("splits", ["train", "validation", "test"])
    tasks = [path for path in tasks if load_native_task(path).task.split in splits]
    runs = recipe.output_dir / "executions" / collector["id"]
    batch_id = collector["id"]
    options = {
        "max_workers": collector.get("max_workers", 1),
        "cpu_budget": collector.get("cpu_budget"),
        "gpu_devices": tuple(collector.get("gpu_devices", [])),
        "max_infra_retries": collector.get("max_infra_retries", 1),
    }
    if collector.get("agent", "model") == "model":
        from worldline.evaluation import run_evaluation
        from worldline.models.config import ModelConfig

        result = run_evaluation(
            ModelConfig(**collector["model"]),
            tasks=tasks,
            harness=collector.get("harness", "json"),
            runs_dir=runs,
            batch_id=batch_id,
            resume=(runs / "evaluations" / batch_id / "plan.json").exists(),
            agent_options=collector.get("options", {}),
            **options,
        )
        batch = json.loads((runs / "batches" / batch_id / "manifest.json").read_text())
        completed = result["status"] == "completed"
    else:
        from worldline.domains.rua.reference import ReachReferenceAgent
        from worldline.runtime.batch import evaluate_many_native

        if any(load_native_task(path).task.environment != "rua.mujoco-reach" for path in tasks):
            raise ValueError(
                "reference/noop factory collectors support only rua.mujoco-reach; configure a model Harness"
            )
        batch = evaluate_many_native(
            tasks,
            runs_dir=runs,
            batch_id=batch_id,
            resume=(runs / "batches" / batch_id / "state.sqlite").exists(),
            agent_factory=partial(ReachReferenceAgent, noop=collector["agent"] == "noop"),
            agent_name=collector["agent"],
            harness_version="rua-reference/0.1",
            agent_config={"policy": collector["agent"]},
            **options,
        )
        completed = all(row["status"] == "completed" for row in batch["runs"])
    inputs = set()
    for row in batch["runs"]:
        for attempt in row.get("attempts", []):
            if attempt.get("run_dir"):
                inputs.add(attempt["run_dir"])
        if row.get("run_dir"):
            inputs.add(row["run_dir"])
    # Keep exact attempts, including superseded infrastructure failures. Do not
    # discover unrelated runs from a workspace-wide directory.
    files = {}
    for value in sorted(inputs):
        directory = Path(value).resolve()
        if not directory.is_relative_to(recipe.output_dir):
            raise ValueError("collector attempt escaped its factory output")
        for name, digest in tree_hashes(directory).items():
            files[str((directory / name).relative_to(recipe.output_dir))] = digest
    return {
        "id": collector["id"],
        "status": "completed" if completed else "incomplete",
        "batch_statuses": batch["statuses"],
        "inputs": sorted(inputs),
        "selected_tasks": len(tasks),
        "excluded_tasks": len(recipe.requests) - len(tasks),
        "attempts": sum(len(row.get("attempts", [])) for row in batch["runs"]),
        "files": files,
    }


def run_factory(config_path, *, resume=False, dry_run=False):
    recipe = load_recipe(config_path)
    if dry_run:
        return {**recipe.plan, "status": "planned", "dry_run": True}
    if not recipe.config.get("collector"):
        raise ValueError("collection requires at least one collector; use factory build for tasks only")
    root = recipe.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as owner:
        _claim(owner)
        path = root / "factory.json"
        if path.exists():
            manifest = json.loads(path.read_text())
            if not resume or manifest.get("signature") != recipe.plan["signature"]:
                raise ValueError(
                    "factory exists; resume requires identical recipe, sources and implementation versions"
                )
        elif resume:
            raise ValueError("factory run not found; omit --resume")
        else:
            manifest = {
                "schema_version": "worldline.factory_result/0.1",
                "signature": recipe.plan["signature"],
                "recipe_id": recipe.config["id"],
                "counts": recipe.plan["counts"],
                "collectors": [],
                "worldline_version": recipe.plan["worldline_version"],
            }
        try:
            if (
                manifest.get("task_bundle_sha256")
                and file_sha256(root / "tasks/manifest.json") != manifest["task_bundle_sha256"]
            ):
                raise ValueError("task bundle manifest changed; restore it before resume")
            if manifest.get("report_sha256") and file_sha256(root / "report.json") != manifest["report_sha256"]:
                raise ValueError("factory report changed; restore it before resume")
            if manifest.get("coverage_sha256") and file_sha256(root / "coverage.json") != manifest["coverage_sha256"]:
                raise ValueError("factory coverage changed; restore it before resume")
            manifest.update(status="building", stage="tasks")
            write_json(path, manifest)
            bundle = _build_tasks(recipe)
            manifest["task_bundle_sha256"] = file_sha256(root / "tasks/manifest.json")
            tasks = [root / "tasks" / entry["path"] for entry in bundle["tasks"]]
            manifest.update(status="collecting", stage="collection")
            write_json(path, manifest)
            prior = {entry["id"]: entry for entry in manifest["collectors"]}
            for collector in recipe.config["collector"]:
                saved = prior.get(collector["id"])
                if saved:
                    _verify_files(root, saved["files"])
                    current = {
                        str((Path(value) / name).relative_to(root)): digest
                        for value in saved["inputs"]
                        for name, digest in tree_hashes(Path(value)).items()
                    }
                    if current != saved["files"]:
                        raise ValueError("collector evidence file inventory changed; restore it before resume")
                entry = saved if saved and saved["status"] == "completed" else _collect(recipe, collector, tasks)
                prior[entry["id"]] = entry
                manifest["collectors"] = list(prior.values())
                write_json(path, manifest)
            inputs = [Path(value) for entry in manifest["collectors"] for value in entry["inputs"]]
            from worldline.report import write_report

            if load_recipe(recipe.path).plan["signature"] != recipe.plan["signature"]:
                raise ValueError("recipe or source implementations changed during collection")
            _build_tasks(recipe)
            report = write_report(inputs, root / "report.json")
            manifest["summary"] = report["summary"]
            manifest["report_sha256"] = file_sha256(root / "report.json")
            coverage = _coverage(inputs)
            write_json(root / "coverage.json", coverage)
            manifest["coverage"] = coverage
            manifest["coverage_sha256"] = file_sha256(root / "coverage.json")
            if any(entry["status"] != "completed" for entry in manifest["collectors"]):
                manifest.update(status="incomplete", stage="collection")
                write_json(path, manifest)
                return manifest
            manifest.update(status="distilling", stage="dataset")
            write_json(path, manifest)
            from worldline.distill import build_distillation_bundle
            from worldline.learning.quality import QualityPolicy

            destination = root / "dataset"
            if (destination / "manifest.json").exists():
                data = verify_package(destination)
                if (
                    manifest.get("dataset_sha256")
                    and file_sha256(destination / "manifest.json") != manifest["dataset_sha256"]
                ):
                    raise ValueError("completed dataset manifest changed; restore it before resume")
            else:
                data = build_distillation_bundle(
                    inputs,
                    destination,
                    seed=recipe.config["id"],
                    quality_policy=QualityPolicy(**recipe.config.get("quality", {})),
                )
            manifest["dataset_sha256"] = file_sha256(destination / "manifest.json")
            manifest["samples"] = {name: view["export"]["records"] for name, view in data["datasets"].items()}
            manifest["training_samples_available"] = manifest["samples"]["sft"] > 0
            manifest.update(status="completed", stage="finished")
            manifest.pop("error", None)
            write_json(path, manifest)
            return manifest
        except BaseException as error:
            manifest.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=f"{type(error).__name__}: {error}",
                notes=getattr(error, "__notes__", []),
            )
            write_json(path, manifest)
            raise


def _coverage(inputs):
    groups = {}
    for directory in inputs:
        path = directory / "result.normalized.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if result.get("counted") is False:
            continue
        task = json.loads((directory / "task.json").read_text())
        source = task.get("metadata", {}).get("source", {})
        key = source.get("id", "unspecified")
        entry = groups.setdefault(
            key, {"kind": source.get("kind"), "split": task.get("split"), "success": 0, "failure": 0, "infra_error": 0}
        )
        if result.get("outcome") in {"success", "failure", "infra_error"}:
            entry[result["outcome"]] += 1
    return {"schema_version": "worldline.factory_coverage/0.1", "sources": groups}


def factory_status(output_dir):
    root = Path(output_dir).resolve()
    if (root / "factory.json").exists():
        return json.loads((root / "factory.json").read_text())
    if (root / "tasks/manifest.json").exists():
        bundle = verify_package(root / "tasks")
        return {"status": "static-pass", "counts": bundle["counts"], "samples": None}
    return {"status": "not-provisioned", "counts": None, "samples": None}
