"""Validate and expand source-bound recipes before any environment is started."""

from __future__ import annotations

import json
import inspect
import re
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from worldline import __version__
from worldline.data_factory.contracts import GenerationRequest, SourceRecord, fingerprint
from worldline.data_factory.generators import task_generators
from worldline.storage import file_sha256


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value) or ".." in value:
        raise ValueError(f"invalid factory identifier: {value}")
    return value


def _keys(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"unknown fields or invalid object in {label}")


def _sources(path):
    data = json.loads(path.read_text())
    _keys(data, ("schema_version", "sources"), "source inventory")
    if data.get("schema_version") != "worldline.sources/0.1" or not isinstance(data.get("sources"), list):
        raise ValueError("source inventory requires worldline.sources/0.1")
    sources, identities, groups, scenes, evidence = {}, set(), {}, {}, {}
    checked_evidence = set()
    for entry in data["sources"]:
        source = SourceRecord(**entry)
        if source.id in sources or source.identity in identities:
            raise ValueError("duplicate source identity; bind variants to the same source record")
        sources[source.id] = source
        identities.add(source.identity)
        if groups.setdefault(source.split_group, source.split) != source.split:
            raise ValueError("conflicting source splits in the same split_group")
        if source.scene_id and scenes.setdefault(source.scene_id, source.split_group) != source.split_group:
            raise ValueError("the same declared scene must share a split_group")
        for label, item in source.evidence.items():
            _keys(item, ("path", "sha256"), "source evidence")
            digest = item.get("sha256", "")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("source evidence requires a SHA256")
            evidence_path = (path.parent / item["path"]).resolve()
            evidence_identity = (str(evidence_path), digest)
            if evidence_identity not in checked_evidence:
                if file_sha256(evidence_path) != digest:
                    raise ValueError(f"source evidence changed: {source.id}/{label}")
                checked_evidence.add(evidence_identity)
            evidence[f"{source.id}/{label}"] = {"path": str(evidence_path), "sha256": digest}
    return sources, evidence


@dataclass(frozen=True)
class Recipe:
    path: Path
    config: dict
    sources: dict[str, SourceRecord]
    requests: tuple[tuple[str, str, GenerationRequest], ...]
    plan: dict

    @property
    def output_dir(self):
        return Path(self.plan["output_dir"])


def load_recipe(config_path) -> Recipe:
    path = Path(config_path).resolve()
    config = tomllib.loads(path.read_text())
    _keys(config, ("schema_version", "id", "domain", "sources", "output_dir", "task", "collector", "quality"), "recipe")
    if config.get("schema_version") != "worldline.data_factory/0.1":
        raise ValueError("unsupported data factory recipe")
    name = identifier(config["id"])
    domain = identifier(config["domain"])
    root = (path.parent / config["output_dir"]).resolve()
    sources_path = (path.parent / config["sources"]).resolve()
    sources, evidence = _sources(sources_path)
    generators = task_generators()
    requests, snapshots, groups, selected = [], [], {}, set()
    task_names = set()
    for task in config.get("task", []):
        _keys(
            task,
            ("id", "source", "generator", "split", "seeds", "parameters", "variant", "initialization", "evaluation"),
            "task",
        )
        task_name = identifier(task["id"])
        if task_name in task_names:
            raise ValueError("recipe requires unique task IDs")
        task_names.add(task_name)
        source = sources[task["source"]]
        selected.add(source.id)
        if domain == "rua":
            from worldline.domains.rua.data import validate_source

            validate_source(source)
        generator = generators[task["generator"]]
        if generator.domain not in {domain, "*"} or (
            generator.source_kinds and source.kind not in generator.source_kinds
        ):
            raise ValueError(f"generator {generator.name} cannot consume this domain/source kind")
        split = task.get("split", source.split)
        if split != source.split:
            raise ValueError("task split must match its source split; held-out sources cannot be relabeled")
        if groups.setdefault(source.split_group, split) != split:
            raise ValueError("conflicting task splits in the same source group")
        initialization = task.get("initialization", {})
        _keys(initialization, ("mode", "description"), "initialization")
        if initialization.get("mode") not in {"seed-reset", "physical-snapshot", "episode-replay", "reconstruction"}:
            raise ValueError("declare the actual initialization mode")
        if not isinstance(initialization.get("description"), str) or not initialization["description"].strip():
            raise ValueError("describe initialization and its recovery limitations")
        if generator.name == "rua.reach" and initialization["mode"] != "seed-reset":
            raise ValueError("rua.reach requires seed-reset initialization")
        budgets = {
            "timeout_sec": 120,
            "max_actions": 80,
            "max_turns": 80,
            "reset_budget": 0,
            "restore_budget": 0,
            "fork_budget": 0,
        }
        _keys(task.get("evaluation", {}), budgets, "evaluation budgets")
        budgets.update(task.get("evaluation", {}))
        for key, value in budgets.items():
            if type(value) is not int or value < (0 if key.endswith("budget") else 1):
                raise ValueError(f"invalid effective budget: {key}")
        seeds = task.get("seeds", [0])
        if not isinstance(seeds, list) or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("seeds must be a non-empty list of non-negative integers")
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate seeds in a task family")
        variants = task.get("variant", [{"id": "default"}])
        variant_names = set()
        for variant in variants:
            _keys(variant, ("id", "parameters"), "task variant")
            variant_name = identifier(variant["id"])
            if variant_name in variant_names:
                raise ValueError("duplicate task variant ID")
            variant_names.add(variant_name)
            parameters = {**task.get("parameters", {}), **variant.get("parameters", {})}
            inputs = dict(generator.inputs(parameters, path.parent))
            for key, function in (("builder_code_sha256", generator.build), ("inputs_code_sha256", generator.inputs)):
                try:
                    code = inspect.getsourcefile(function)
                except TypeError:
                    code = inspect.getsourcefile(type(function))
                if code:
                    inputs[key] = file_sha256(Path(code))
            for seed in seeds:
                task_id = f"{domain}/{name}/{task_name}/{variant_name}/seed-{seed}"
                relative = f"{task_name}/{variant_name}/seed-{seed}"
                request = GenerationRequest(
                    task_id,
                    seed,
                    split,
                    source,
                    parameters,
                    initialization,
                    budgets,
                    path.parent,
                    {
                        "recipe_id": name,
                        "generator": generator.name,
                        "generator_version": generator.version,
                        "variant": variant_name,
                    },
                )
                requests.append((generator.name, relative, request))
                snapshots.append(
                    {
                        "id": task_id,
                        "path": relative,
                        "source": source.id,
                        "generator": generator.name,
                        "generator_version": generator.version,
                        "inputs": inputs,
                        "parameters": parameters,
                        "split": split,
                        "split_group": source.split_group,
                        "seed": seed,
                        "initialization": initialization,
                        "effective_budgets": budgets,
                    }
                )
    if not requests:
        raise ValueError("factory recipe must generate at least one task")
    collectors = config.get("collector", [])
    collector_names = set()
    for collector in collectors:
        _keys(
            collector,
            (
                "id",
                "agent",
                "model",
                "harness",
                "options",
                "max_workers",
                "cpu_budget",
                "gpu_devices",
                "max_infra_retries",
                "splits",
            ),
            "collector",
        )
        collector_name = identifier(collector["id"])
        if collector_name in collector_names:
            raise ValueError("duplicate collector ID")
        collector_names.add(collector_name)
        splits = collector.get("splits", ["train", "validation", "test"])
        if (
            not isinstance(splits, list)
            or not splits
            or any(value not in {"train", "validation", "test"} for value in splits)
            or len(set(splits)) != len(splits)
            or not any(request.split in splits for _, _, request in requests)
        ):
            raise ValueError("collector splits must select at least one generated task")
        agent = collector.get("agent", "model")
        if agent not in {"model", "reference", "noop"}:
            raise ValueError("collector agent must be model, reference or noop")
        if agent != "model" and any(key in collector for key in ("model", "harness", "options")):
            raise ValueError("reference/noop collectors do not accept model or Harness settings")
        for key in ("max_workers", "cpu_budget"):
            if key in collector and (type(collector[key]) is not int or collector[key] < 1):
                raise ValueError(f"collector {key} must be a positive integer")
        if collector.get("max_infra_retries", 1) not in {0, 1}:
            raise ValueError("at most one fresh-environment infrastructure retry is supported")
        options = collector.get("options", {})
        if not isinstance(options, dict) or set(options) & {"model", "base_url", "api_key_env", "model_revision"}:
            raise ValueError("collector options cannot override the selected model or credentials configuration")
        devices = collector.get("gpu_devices", [])
        if (
            not isinstance(devices, list)
            or any(not isinstance(value, str) or not value for value in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError("gpu_devices must be a list of unique device identifiers")
        if agent == "model":
            from worldline.harnesses import get_harness
            from worldline.models.config import ModelConfig

            model = ModelConfig(**collector["model"])
            harness = get_harness(collector.get("harness", "json"))
            if harness.backend != "native" or model.protocol not in harness.protocols:
                raise ValueError("factory collectors require a compatible native Harness")
    from worldline.learning.quality import QualityPolicy

    quality = QualityPolicy(**config.get("quality", {})).configuration()
    selected_sources = [sources[key] for key in sorted(selected)]
    plan = {
        "schema_version": "worldline.factory_plan/0.1",
        "worldline_version": __version__,
        "recipe_id": name,
        "domain": domain,
        "output_dir": str(root),
        "recipe_sha256": file_sha256(path),
        "sources_sha256": file_sha256(sources_path),
        "factory_code": {file.name: file_sha256(file) for file in Path(__file__).parent.glob("*.py")},
        "sources": [asdict(source) for source in selected_sources],
        "evidence": evidence,
        "tasks": snapshots,
        "collectors": collectors,
        "quality": quality,
        "counts": {
            "task_instances": len(requests),
            "source_records": len(selected_sources),
            "source_kinds": dict(Counter(source.kind for source in selected_sources)),
            "independent_demos": len({source.identity for source in selected_sources if source.kind.endswith("demo")}),
            "declared_scenes": len({source.scene_id for source in selected_sources if source.scene_id}),
        },
    }
    # Pin the actual model weights and Harness implementations in addition to
    # the user's serving configuration. No API key is included.
    plan["collector_versions"] = {
        collector["id"]: {
            "model": ModelConfig(**collector["model"]).identity(),
            "harness": get_harness(collector.get("harness", "json")).version,
        }
        if collector.get("agent", "model") == "model"
        else {
            "harness": "rua-reference/0.1",
            "policy_sha256": file_sha256(Path(__file__).parents[1] / "domains/rua/reference.py"),
        }
        for collector in collectors
    }
    plan["signature"] = fingerprint(plan)
    return Recipe(path, config, sources, tuple(requests), plan)
