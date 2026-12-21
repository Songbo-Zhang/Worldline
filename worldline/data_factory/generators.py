"""Lazy generator discovery and the common native-template builder."""

from __future__ import annotations

import json
import math
import shutil
import tomllib
from dataclasses import asdict
from importlib.metadata import entry_points
from pathlib import Path

from worldline.data_factory.contracts import GenerationRequest, TaskGenerator
from worldline.storage import file_sha256
from worldline.tasks import load_native_task


def tree_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".tmp"}:
            continue
        if path.is_symlink():
            raise ValueError(f"task/evidence packages cannot contain symlinks: {path}")
        if path.is_file():
            result[str(path.relative_to(root))] = file_sha256(path)
    return result


def _toml_value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{json.dumps(key)} = {_toml_value(item)}" for key, item in value.items()) + " }"
    raise ValueError(f"native task parameters must be TOML-compatible: {type(value).__name__}")


def write_task(request: GenerationRequest, output: Path, config: dict, instruction: str):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("generated tasks require a complete instruction")
    config["schema_version"] = "worldline.task/0.1"
    config["task"] = {
        **config.get("task", {}),
        "id": request.task_id,
        "seed": request.seed,
        "split": request.split,
    }
    config["evaluation"] = {**config.get("evaluation", {}), **request.budgets}
    source = {key: value for key, value in asdict(request.source).items() if value is not None}
    # Evidence paths belong to the explicitly configured source inventory, not
    # the generated environment. Preserve hashes without introducing local paths.
    source["evidence"] = {name: {"sha256": value["sha256"]} for name, value in request.source.evidence.items()}
    metadata = dict(config.get("metadata", {}))
    metadata.pop("split", None)
    metadata.update(
        split_group=request.source.split_group,
        source=source,
        initialization=dict(request.initialization),
        data_factory=dict(request.provenance),
    )
    config["metadata"] = metadata
    output.mkdir(parents=True, exist_ok=True)
    (output / "worldline.toml").write_text(
        "\n".join(f"{json.dumps(key)} = {_toml_value(value)}" for key, value in config.items()) + "\n"
    )
    (output / "instruction.md").write_text(instruction)


def _template(parameters, base):
    if set(parameters) - {"template", "environment", "instruction"}:
        raise ValueError("native-template accepts template, environment and instruction parameters")
    path = (base / parameters["template"]).resolve()
    definition = load_native_task(path)
    return path, definition


def _template_inputs(parameters, base):
    path, definition = _template(parameters, base)
    return {"environment_version": definition.task.metadata["environment_version"], **tree_hashes(path)}


def _build_template(request, output):
    path, definition = _template(request.parameters, request.base_dir)
    if definition.task.split in {"validation", "test"} and request.split != definition.task.split:
        raise ValueError("a held-out template cannot be relabeled for collection")
    # All template assets are copied; the factory separately pins their hashes.
    tree_hashes(path)
    shutil.copytree(path, output, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tmp"))
    config = tomllib.loads((path / "worldline.toml").read_text())
    config["environment"] = {**config.get("environment", {}), **request.parameters.get("environment", {})}
    write_task(request, output, config, request.parameters.get("instruction", definition.task.instruction))


def task_generators() -> dict[str, TaskGenerator]:
    from worldline.domains.rua.data import reach_generator

    from worldline.domains.rua.libero_data import generator as libero_generator

    native = TaskGenerator("native-template", "*", "native-template/0.1", _build_template, _template_inputs)
    registered = {plugin.name: plugin for plugin in (native, reach_generator(), libero_generator())}
    for entry in entry_points(group="worldline.task_generators"):
        plugin = entry.load()()
        if not isinstance(plugin, TaskGenerator) or plugin.name != entry.name:
            raise ValueError(f"invalid task generator entry point: {entry.name}")
        if plugin.name in registered:
            raise ValueError(f"duplicate task generator: {plugin.name}")
        registered[plugin.name] = plugin
    for plugin in registered.values():
        if (
            plugin.contract_version != "worldline.task_generator/0.1"
            or not plugin.version
            or not plugin.domain
            or not callable(plugin.build)
            or not callable(plugin.inputs)
        ):
            raise ValueError(f"incompatible task generator: {plugin.name}")
    return registered
